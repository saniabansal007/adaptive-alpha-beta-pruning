from __future__ import annotations

import time

import numpy as np

from algorithms.common import ActionOrdering, NaturalOrdering, SearchResult, SearchStats
from algorithms.transposition_table import BoundType, TranspositionTable, ZobristHasher
from config import SEED, TOL
from goofspiel.game import Goofspiel
from goofspiel.payoff_matrix import MatrixGameSolver
from goofspiel.state import GoofspielState

INF = float("inf")


class SMAB:
    def __init__(
        self,
        game: Goofspiel,
        ordering: ActionOrdering | None = None,
        use_tt: bool = True,
        depth: int | None = None,
        use_dominance: bool = True,
        top_k: int | None = None,
        mixed_dominance_interval: int = 3,
        name: str = "smab",
        seed: int = SEED,
    ) -> None:
        self.game = game
        self.ordering = ordering if ordering is not None else NaturalOrdering()
        self.use_tt = use_tt
        self.depth = game.n if depth is None else min(depth, game.n)
        self.use_dominance = use_dominance
        self.top_k = top_k
        self.mixed_interval = mixed_dominance_interval
        self.name = name
        self.exact = self.depth >= game.n and top_k is None
        self.hasher = ZobristHasher(game.n, seed)
        self.start()

    def start(self) -> None:
        self.tt = TranspositionTable()
        self.solver = MatrixGameSolver()
        self.stats = SearchStats()
        self.root_record = None
        self._t0 = time.perf_counter()
        self._ord_time0 = self.ordering.time
        self._ord_calls0 = self.ordering.calls

    def finish(self) -> None:
        st = self.stats
        st.total_time = time.perf_counter() - self._t0
        st.solver_calls = self.solver.solver_calls
        st.solver_lp_calls = self.solver.solver_lp_calls
        st.dominance_lp_calls = self.solver.dominance_lp_calls
        st.matrix_time = self.solver.matrix_time
        st.lp_time = self.solver.dominance_time
        st.ranker_time = self.ordering.time - self._ord_time0
        st.ranker_calls = self.ordering.calls - self._ord_calls0

    def search_root(self, alpha: float = -INF, beta: float = INF, record: bool = False) -> float:
        return self._search(self.game.initial_state(), alpha, beta, self.depth, record)

    def solve(self) -> SearchResult:
        self.start()
        value = self.search_root(record=True)
        return self.result(value)

    def result(self, value: float, name: str | None = None) -> SearchResult:
        self.finish()
        cards1 = cards2 = ()
        x = y = None
        rec = self.root_record
        if rec is not None and rec[4] == BoundType.EXACT:
            cards1, cards2, sub_lo, sub_hi = rec[0], rec[1], rec[2], rec[3]
            helper = MatrixGameSolver()
            x = helper.solve(sub_lo).row_strategy
            y = helper.solve(sub_hi).col_strategy
        return SearchResult(
            algorithm=name or self.name,
            n=self.game.n,
            depth=self.depth,
            exact=self.exact,
            exact_for_simultaneous=self.exact,
            value=value,
            stats=self.stats,
            root_cards1=tuple(int(c) for c in cards1),
            root_cards2=tuple(int(c) for c in cards2),
            root_strategy1=x,
            root_strategy2=y,
        )

    def _probe(self, key: int, check: tuple):
        self.stats.tt_probes += 1
        entry = self.tt.probe(key, check)
        if entry is not None:
            self.stats.tt_hits += 1
        return entry

    def _search(self, state: GoofspielState, alpha: float, beta: float, depth: int, record: bool = False) -> float:
        st = self.stats
        game = self.game
        st.visited_states += 1
        if game.is_terminal(state) or depth <= 0:
            st.leaf_nodes += 1
            return 0.0
        remaining = float(game.remaining_prize_sum(state))
        node_lo, node_hi = -remaining, remaining
        key = check = None
        if self.use_tt:
            key = self.hasher.key(state, depth)
            check = (state.hand1, state.hand2, state.round_index, depth)
            entry = self._probe(key, check)
            if entry is not None:
                node_lo = max(node_lo, entry.lower)
                node_hi = min(node_hi, entry.upper)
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
        wr, wc = self.ordering.weights(game, state)
        if self.top_k is not None:
            if len(rows) > self.top_k:
                idx = np.sort(np.argsort(-wr, kind="stable")[: self.top_k])
                rows = tuple(rows[i] for i in idx)
                wr = wr[idx]
            if len(cols) > self.top_k:
                idx = np.sort(np.argsort(-wc, kind="stable")[: self.top_k])
                cols = tuple(cols[i] for i in idx)
                wc = wc[idx]
        m, n = len(rows), len(cols)
        st.expanded_nodes += 1
        st.entries_total += m * n
        lo = np.empty((m, n))
        hi = np.empty((m, n))
        deltas = np.empty((m, n))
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
                    low, high = -rc, rc
                    if self.use_tt:
                        entry = self._probe(
                            self.hasher.key(child, child_depth),
                            (child.hand1, child.hand2, child.round_index, child_depth),
                        )
                        if entry is not None:
                            low = max(low, entry.lower)
                            high = min(high, entry.upper)
                    lo[i, j] = delta + low
                    hi[i, j] = delta + high
        active_r = np.ones(m, dtype=bool)
        active_c = np.ones(n, dtype=bool)
        searched = np.zeros((m, n), dtype=np.int8)
        priority = np.outer(wr, wc) - np.arange(m * n, dtype=float).reshape(m, n) * 1e-12
        since_mixed = self.mixed_interval
        result = 0.0
        kind = BoundType.EXACT
        while True:
            ri = np.flatnonzero(active_r)
            ci = np.flatnonzero(active_c)
            sub_lo = lo[np.ix_(ri, ci)]
            sub_hi = hi[np.ix_(ri, ci)]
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
            vlo = self.solver.value(sub_lo)
            vhi = self.solver.value(sub_hi)
            elo = max(vlo, node_lo)
            ehi = min(vhi, node_hi)
            if elo >= beta:
                result, kind = elo, BoundType.LOWER
                st.cutoff_high += 1
                break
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
            flat = int(np.argmax(np.where(unresolved, priority, -INF)))
            i, j = divmod(flat, n)
            lo_c, hi_c = lo[i, j], hi[i, j]
            if searched[i, j] == 0:
                xb = lo_c + (beta - elo) if beta < INF else INF
                xa = hi_c - (ehi - alpha) if alpha > -INF else -INF
                a_w = max(lo_c, xa)
                b_w = min(hi_c, xb)
                if not a_w < b_w:
                    a_w, b_w = lo_c, hi_c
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
            cell = delta + v
            if v <= ca:
                hi[i, j] = max(lo_c, min(hi_c, cell))
            elif v >= cb:
                lo[i, j] = min(hi_c, max(lo_c, cell))
            else:
                cell = min(hi_c, max(lo_c, cell))
                lo[i, j] = hi[i, j] = cell
        if self.use_tt and key is not None:
            self.tt.store(key, check, result, kind, remaining)
            st.tt_stores += 1
        if record:
            cards_r = np.asarray(rows)[ri]
            cards_c = np.asarray(cols)[ci]
            self.root_record = (cards_r, cards_c, sub_lo.copy(), sub_hi.copy(), kind, result)
        return result

    def _prune_dominated(self, lo, hi, active_r, active_c, mixed_ok: bool) -> bool:
        st = self.stats
        changed = False
        cols = np.flatnonzero(active_c)
        for i in np.flatnonzero(active_r):
            others = np.flatnonzero(active_r)
            others = others[others != i]
            if len(others) == 0:
                break
            if np.any(np.all(lo[np.ix_(others, cols)] >= hi[i, cols], axis=1)):
                active_r[i] = False
                st.dominated_rows += 1
                changed = True
            elif mixed_ok and len(others) >= 2 and self.solver.row_dominated(lo, hi, i, others, cols):
                active_r[i] = False
                st.dominated_rows += 1
                changed = True
        rows = np.flatnonzero(active_r)
        for j in np.flatnonzero(active_c):
            others = np.flatnonzero(active_c)
            others = others[others != j]
            if len(others) == 0:
                break
            if np.any(np.all(hi[np.ix_(rows, others)] <= lo[rows, j][:, None], axis=0)):
                active_c[j] = False
                st.dominated_cols += 1
                changed = True
            elif mixed_ok and len(others) >= 2 and self.solver.col_dominated(lo, hi, j, others, rows):
                active_c[j] = False
                st.dominated_cols += 1
                changed = True
        return changed
