"""Enhanced exact simultaneous-move search for Goofspiel.

Integrates three techniques (inspired by "Improving Alpha-Beta Pruning Efficiency in Chess
Engines") into the existing SMAB / MTD-style / learned-ranker stack **without changing the exact
result**:

1. *Better transposition-table management*  (``smart_tt.SmartTT``): memory-bounded table with a
   value-aware replacement policy, player-swap symmetry, and reuse of earlier search information
   (best-cell hints, proven-dominated actions, generation-refreshed bounds across MTD iterations).
2. *Adaptive search effort*: cell priority = predicted strategic importance x remaining
   uncertainty (width of the cell's bound interval); cells of low importance are first probed with a
   narrow window around the predicted payoff (a shallow, cheap fail-high/fail-low test), important
   or still-uncertain cells get full-window searches.  Probes only ever tighten *valid* bounds; an
   unresolved cell is re-searched with its full window, so exactness is unaffected.
3. *Joint-action learned move ordering* (``joint_ranker.JointOrdering``): a model scores (own card,
   opponent card) pairs instead of ranking each player's cards independently.

Matrix-solving overhead is attacked as well: ``FastMatrixSolver`` (exact small-matrix simplex with a
HiGHS certificate fallback) and *lazy re-solving*: the lower-bound and upper-bound matrix games are
re-solved only if a cell on that side actually changed (dominance removal provably leaves both
values unchanged).
"""

from __future__ import annotations

import math
import time

import numpy as np

from algorithms.common import ActionOrdering, NaturalOrdering, SearchResult, SearchStats
from algorithms.joint_ranker import JointOrdering
from algorithms.learned_ranker import LearnedOrdering, RankerBundle
from algorithms.smab import INF, SMAB
from algorithms.smart_tt import NullTT, SmartTT
from algorithms.transposition_table import BoundType
from config import SEED, TOL
from goofspiel.fast_solver import FastMatrixSolver
from goofspiel.game import Goofspiel
from goofspiel.payoff_matrix import MatrixGameSolver
from goofspiel.state import GoofspielState


def tt_capacity_for(n: int, frac: float | None) -> int | None:
    """Capacity as a fraction of the C(2n, n) distinct states a plain table would hold."""
    if frac is None:
        return None
    return max(4, int(math.ceil(frac * math.comb(2 * n, n))))


class EnhancedSMAB(SMAB):
    def __init__(
        self,
        game: Goofspiel,
        joint: JointOrdering | None = None,
        ordering: ActionOrdering | None = None,
        tt_capacity: int | None = None,
        tt_policy: str = "smart",
        tt_symmetry: bool = True,
        reuse_hints: bool = True,
        reuse_dominance: bool = True,
        adaptive: bool = False,
        uncertainty_power: float = 0.0,
        probe_importance: float = 0.8,
        probe_frac: float = 0.5,
        probe_min: float = 0.75,
        fast_solver: bool = True,
        use_tt: bool = True,
        use_dominance: bool = True,
        mixed_dominance_interval: int = 3,
        depth: int | None = None,
        name: str = "enhanced",
        seed: int = SEED,
    ) -> None:
        self.joint = joint
        self.tt_capacity = tt_capacity
        self.tt_policy = tt_policy
        self.tt_symmetry = tt_symmetry
        self.reuse_hints = reuse_hints
        self.reuse_dominance = reuse_dominance
        self.adaptive = adaptive
        self.uncertainty_power = uncertainty_power
        self.probe_importance = probe_importance
        self.probe_frac = probe_frac
        self.probe_min = probe_min
        self.fast_solver = fast_solver
        self.enh_use_tt = use_tt
        base_order = joint if joint is not None else (ordering if ordering is not None else NaturalOrdering())
        super().__init__(
            game, ordering=base_order, use_tt=True, depth=depth, use_dominance=use_dominance,
            mixed_dominance_interval=mixed_dominance_interval, name=name, seed=seed,
        )

    # ---- lifecycle ---------------------------------------------------------------------
    def start(self) -> None:
        self.tt = (
            SmartTT(self.hasher, self.tt_capacity, self.tt_policy, self.tt_symmetry) if self.enh_use_tt else NullTT()
        )
        self.solver = FastMatrixSolver() if self.fast_solver else MatrixGameSolver()
        self.stats = SearchStats()
        self.root_record = None
        self._t0 = time.perf_counter()
        self._ord_time0 = self.ordering.time
        self._ord_calls0 = self.ordering.calls
        if self.joint is not None:
            self.joint.prepare(self.game)

    def finish(self) -> None:
        super().finish()
        st = self.stats
        st.tt_replacements = self.tt.replacements
        st.tt_rejected = self.tt.rejected
        st.tt_mirror_hits = self.tt.mirror_hits
        st.tt_entries = len(self.tt)
        st.tt_stores = self.tt.stores
        st.solver_cache_hits = getattr(self.solver, "cache_hits", 0)
        st.solver_fallbacks = getattr(self.solver, "fallbacks", 0)

    # ---- priorities --------------------------------------------------------------------
    def _predict(self, state: GoofspielState):
        game = self.game
        if self.joint is not None:
            return self.joint.matrices(game, state.hand1, state.hand2)
        wr, wc = self.ordering.weights(game, state)
        return np.outer(wr, wc), None

    def _prune_dominated(self, lo, hi, active_r, active_c, mixed_ok: bool) -> bool:
        """Same logic as ``SMAB._prune_dominated`` with lighter indexing (no np.ix_)."""
        st = self.stats
        solver = self.solver
        changed = False
        cols = np.flatnonzero(active_c)
        for i in np.flatnonzero(active_r):
            others = np.flatnonzero(active_r)
            others = others[others != i]
            if len(others) == 0:
                break
            lo_o = lo[others][:, cols]
            if (lo_o >= hi[i, cols]).all(axis=1).any():
                active_r[i] = False
                st.dominated_rows += 1
                changed = True
            elif mixed_ok and len(others) >= 2 and solver.row_dominated(lo, hi, i, others, cols):
                active_r[i] = False
                st.dominated_rows += 1
                changed = True
        rows = np.flatnonzero(active_r)
        for j in np.flatnonzero(active_c):
            others = np.flatnonzero(active_c)
            others = others[others != j]
            if len(others) == 0:
                break
            hi_o = hi[rows][:, others]
            if (hi_o <= lo[rows, j][:, None]).all(axis=0).any():
                active_c[j] = False
                st.dominated_cols += 1
                changed = True
            elif mixed_ok and len(others) >= 2 and solver.col_dominated(lo, hi, j, others, rows):
                active_c[j] = False
                st.dominated_cols += 1
                changed = True
        return changed

    # ---- the search --------------------------------------------------------------------
    def _search(self, state: GoofspielState, alpha: float, beta: float, depth: int, record: bool = False) -> float:
        st = self.stats
        game = self.game
        st.visited_states += 1
        if game.is_terminal(state) or depth <= 0:
            st.leaf_nodes += 1
            return 0.0
        visited0 = st.visited_states
        h1, h2, rnd = state.hand1, state.hand2, state.round_index
        remaining = float(game.remaining_prize_sum(state))
        node_lo, node_hi = -remaining, remaining
        tt = self.tt
        hint = None
        dom_r = dom_c = 0
        st.tt_probes += 1
        pr = tt.probe(h1, h2, rnd, depth)
        if pr is not None:
            st.tt_hits += 1
            e_lo, e_hi, hint, dom_r, dom_c = pr
            if not record:
                node_lo = max(node_lo, e_lo)
                node_hi = min(node_hi, e_hi)
            # At the recorded root pass the matrix itself must certify the value: otherwise a TT
            # bound could end the loop while the cell matrices are still loose, and the strategies
            # read from them would not be certified optimal.
            if not record:
                if node_lo >= beta:
                    st.cutoff_tt += 1
                    return node_lo
                if node_hi <= alpha:
                    st.cutoff_tt += 1
                    return node_hi
                if node_hi - node_lo <= TOL:
                    st.cutoff_tt += 1
                    return node_lo
        rows = game.legal_actions(state, 1)
        cols = game.legal_actions(state, 2)
        m, n = len(rows), len(cols)
        prio, qhat = self._predict(state)
        st.expanded_nodes += 1
        st.entries_total += m * n
        lo = np.empty((m, n))
        hi = np.empty((m, n))
        deltas = np.empty((m, n))
        rcs = np.zeros((m, n))
        children = [[None] * n for _ in range(m)]
        child_depth = depth - 1
        evaluated = np.zeros((m, n), dtype=bool)
        for i, a in enumerate(rows):
            for j, b in enumerate(cols):
                delta = game.round_delta(state, a, b)
                child = game.step(state, a, b)
                children[i][j] = child
                deltas[i, j] = delta
                if game.is_terminal(child) or child_depth <= 0:
                    lo[i, j] = hi[i, j] = delta
                    evaluated[i, j] = True
                    st.entries_evaluated += 1
                else:
                    rc = float(game.remaining_prize_sum(child))
                    rcs[i, j] = rc
                    low, high = -rc, rc
                    st.tt_probes += 1
                    cp = tt.probe(child.hand1, child.hand2, child.round_index, child_depth)
                    if cp is not None:
                        st.tt_hits += 1
                        low = max(low, cp[0])
                        high = min(high, cp[1])
                    lo[i, j] = delta + low
                    hi[i, j] = delta + high
        active_r = np.ones(m, dtype=bool)
        active_c = np.ones(n, dtype=bool)
        if self.reuse_dominance and (dom_r or dom_c):
            for i, a in enumerate(rows):
                if (dom_r >> (a - 1)) & 1:
                    active_r[i] = False
            for j, b in enumerate(cols):
                if (dom_c >> (b - 1)) & 1:
                    active_c[j] = False
            if not active_r.any():
                active_r[:] = True
            if not active_c.any():
                active_c[:] = True
            st.dom_reused += int((~active_r).sum() + (~active_c).sum())
        hint_ij = None
        if self.reuse_hints and hint is not None:
            try:
                hint_ij = (rows.index(hint[0]), cols.index(hint[1]))
            except ValueError:
                hint_ij = None
        searched = np.zeros((m, n), dtype=np.int8)
        tie = np.arange(m * n, dtype=float).reshape(m, n) * 1e-12
        prio_n = prio / max(float(prio.max()), 1e-12)
        since_mixed = self.mixed_interval
        vlo = vhi = 0.0
        lo_dirty = hi_dirty = True
        last_cell = None
        result = 0.0
        kind = BoundType.EXACT
        solver = self.solver
        while True:
            ri = np.flatnonzero(active_r)
            ci = np.flatnonzero(active_c)
            sub_lo = lo[ri][:, ci]
            sub_hi = hi[ri][:, ci]
            pure_lo = float(sub_lo.min(axis=1).max())
            pure_hi = float(sub_hi.max(axis=0).min())
            elo = max(pure_lo, node_lo)
            ehi = min(pure_hi, node_hi)
            if elo >= beta:
                result, kind = elo, BoundType.LOWER
                st.cutoff_high += 1
                break
            if ehi <= alpha:
                result, kind = ehi, BoundType.UPPER
                st.cutoff_low += 1
                break
            if lo_dirty:
                vlo = solver.value(sub_lo)
                lo_dirty = False
            elo = max(vlo, node_lo)
            if elo >= beta:
                result, kind = elo, BoundType.LOWER
                st.cutoff_high += 1
                break
            if hi_dirty:
                vhi = solver.value(sub_hi)
                hi_dirty = False
            ehi = min(vhi, node_hi)
            if ehi <= alpha:
                result, kind = ehi, BoundType.UPPER
                st.cutoff_low += 1
                break
            if ehi - elo <= TOL:
                result, kind = 0.5 * (elo + ehi), BoundType.EXACT
                st.closed_exact += 1
                break
            if self.use_dominance and (len(ri) > 1 or len(ci) > 1):
                unresolved_active = ((hi - lo > TOL) & active_r[:, None] & active_c[None, :]).sum()
                total_active = len(ri) * len(ci)
                mixed_ok = since_mixed >= self.mixed_interval and unresolved_active <= 0.5 * total_active
                if self._prune_dominated(lo, hi, active_r, active_c, mixed_ok):
                    if mixed_ok:
                        since_mixed = 0
                    continue
                if mixed_ok:
                    since_mixed = 0
            unresolved = (hi - lo > TOL) & active_r[:, None] & active_c[None, :]
            if not unresolved.any():
                result, kind = 0.5 * (elo + ehi), BoundType.EXACT
                break
            if self.adaptive:
                width = np.maximum(hi - lo, 0.0) / (2.0 * remaining)
                score = prio_n * np.power(width + 1e-6, self.uncertainty_power) - tie
            else:
                score = prio - tie
            if hint_ij is not None and unresolved[hint_ij]:
                score = score.copy()
                score[hint_ij] += 1e9
                st.hint_used += 1
                hint_ij = None
            flat = int(np.argmax(np.where(unresolved, score, -INF)))
            i, j = divmod(flat, n)
            lo_c, hi_c = lo[i, j], hi[i, j]
            probing = False
            if searched[i, j] == 0:
                xb = lo_c + (beta - elo) if beta < INF else INF
                xa = hi_c - (ehi - alpha) if alpha > -INF else -INF
                a_w = max(lo_c, xa)
                b_w = min(hi_c, xb)
                if not a_w < b_w:
                    a_w, b_w = lo_c, hi_c
                if self.adaptive and qhat is not None and prio_n[i, j] < self.probe_importance:
                    marg = max(self.probe_min, self.probe_frac * rcs[i, j])
                    q = qhat[i, j]
                    pa, pb = max(a_w, q - marg), min(b_w, q + marg)
                    if not pa < pb:
                        if q <= a_w:
                            pa, pb = a_w, min(b_w, a_w + marg)
                        else:
                            pa, pb = max(a_w, b_w - marg), b_w
                    if pa < pb and (pa > a_w or pb < b_w):
                        a_w, b_w = pa, pb
                        probing = True
                        st.probe_searches += 1
            else:
                a_w, b_w = lo_c, hi_c
            delta = deltas[i, j]
            if not evaluated[i, j]:
                evaluated[i, j] = True
                st.entries_evaluated += 1
            ca, cb = a_w - delta, b_w - delta
            v = self._search(children[i][j], ca, cb, child_depth)
            searched[i, j] += 1
            since_mixed += 1
            last_cell = (i, j)
            cell = delta + v
            if v <= ca:
                new_hi = max(lo_c, min(hi_c, cell))
                if new_hi < hi[i, j]:
                    hi[i, j] = new_hi
                    hi_dirty = True
            elif v >= cb:
                new_lo = min(hi_c, max(lo_c, cell))
                if new_lo > lo[i, j]:
                    lo[i, j] = new_lo
                    lo_dirty = True
            else:
                cell = min(hi_c, max(lo_c, cell))
                if cell > lo[i, j]:
                    lo_dirty = True
                if cell < hi[i, j]:
                    hi_dirty = True
                lo[i, j] = hi[i, j] = cell
                if probing:
                    st.probe_resolved += 1
        work = st.visited_states - visited0 + 1
        best = (rows[last_cell[0]], cols[last_cell[1]]) if last_cell is not None else None
        mask_r = sum(1 << (rows[i] - 1) for i in range(m) if not active_r[i])
        mask_c = sum(1 << (cols[j] - 1) for j in range(n) if not active_c[j])
        tt.store(h1, h2, rnd, depth, result, kind, remaining, work, best, mask_r, mask_c)
        if record:
            cards_r = np.asarray(rows)[ri]
            cards_c = np.asarray(cols)[ci]
            self.root_record = (cards_r, cards_c, sub_lo.copy(), sub_hi.copy(), kind, result)
        return result


class EnhancedSearch:
    """MTD-style root driver around ``EnhancedSMAB`` (analogue of ``CombinedSearch``).

    The root is searched with repeated windowed passes (fail-soft bounds kept in the TT, new TT
    generation per pass), starting from the learned value guess, then once with a full window to
    recover exact root strategies.  All feature flags default to the full enhanced configuration so
    that ablations switch individual pieces off.
    """

    def __init__(
        self,
        game: Goofspiel,
        bundle: RankerBundle,
        name: str = "enhanced_full",
        smart_tt: bool = True,
        joint_order: bool = True,
        adaptive: bool = True,
        fast_solver: bool = True,
        tt_capacity_frac: float | None = 1.0,
        tt_policy: str = "smart",
        window: float = 1.0,
        use_value_guess: bool = True,
        marginal_learned_order: bool = False,
        ordering_factory=None,
        max_iterations: int = 2000,
        **engine_kwargs,
    ) -> None:
        self.game = game
        self.bundle = bundle
        self.name = name
        self.smart_tt = smart_tt
        self.joint_order = joint_order
        self.adaptive = adaptive
        self.fast_solver = fast_solver
        self.tt_capacity_frac = tt_capacity_frac
        self.tt_policy = tt_policy
        self.window = window
        self.use_value_guess = use_value_guess
        self.marginal_learned_order = marginal_learned_order
        self.ordering_factory = ordering_factory
        self.max_iterations = max_iterations
        self.engine_kwargs = engine_kwargs

    def _engine(self) -> EnhancedSMAB:
        joint = None
        ordering = None
        if self.joint_order and self.bundle.joint is not None:
            joint = JointOrdering(self.bundle.joint)
        elif self.ordering_factory is not None:
            ordering = self.ordering_factory()
        elif self.marginal_learned_order:
            ordering = LearnedOrdering(self.bundle)
        smart = self.smart_tt
        return EnhancedSMAB(
            self.game,
            joint=joint,
            ordering=ordering,
            tt_capacity=tt_capacity_for(self.game.n, self.tt_capacity_frac) if smart else None,
            tt_policy=self.tt_policy if smart else "lru",
            tt_symmetry=smart,
            reuse_hints=smart,
            reuse_dominance=smart,
            adaptive=self.adaptive and joint is not None,
            fast_solver=self.fast_solver,
            name=self.name,
            **self.engine_kwargs,
        )

    def solve(self) -> SearchResult:
        eng = self._engine()
        eng.start()
        game = self.game
        guess_time = 0.0
        guess = 0.0
        if self.use_value_guess:
            t0 = time.perf_counter()
            root = game.initial_state()
            guess = float(self.bundle.predict_value(game, root.hand1, root.hand2))
            guess_time = time.perf_counter() - t0
        remaining = float(game.remaining_prize_sum(game.initial_state()))
        lo, hi = -remaining, remaining
        g = min(max(guess, lo), hi)
        iterations = 0
        while hi - lo > TOL and iterations < self.max_iterations:
            beta = g + self.window if g - lo <= TOL else g
            alpha = beta - self.window
            eng.tt.new_generation()
            v = eng.search_root(alpha, beta)
            iterations += 1
            if v <= alpha:
                hi = min(hi, v)
            elif v >= beta:
                lo = max(lo, v)
            else:
                lo = hi = v
            if lo > hi:
                lo = hi = min(max(v, -remaining), remaining)
            g = v
        eng.tt.new_generation()
        value = eng.search_root(-INF, INF, record=True)
        eng.stats.mtd_iterations = iterations
        result = eng.result(value, self.name)
        result.stats.ranker_time += guess_time
        result.stats.total_time += guess_time
        result.extra["initial_guess"] = guess
        return result
