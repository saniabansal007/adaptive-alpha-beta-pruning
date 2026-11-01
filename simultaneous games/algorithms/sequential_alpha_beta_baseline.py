from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from algorithms.common import ActionOrdering, SearchResult, SearchStats
from goofspiel.game import Goofspiel
from goofspiel.state import mask_to_cards

INF = 10**6
MODES = ("alphabeta", "negascout", "mtdf", "adaptive")


@dataclass
class DepthRecord:
    depth: int
    value: int
    nodes: int
    leaves: int
    tt_hits: int
    researches: int
    seconds: float


class SequentialSearch:
    def __init__(self, game: Goofspiel, mode: str = "alphabeta", ordering: ActionOrdering | None = None, aspiration: int = 1) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        self.game = game
        self.mode = mode
        self.ordering = ordering
        self.aspiration = aspiration
        self.use_tt = mode != "alphabeta"
        self.scout = mode == "negascout"
        self.tt: dict[tuple, list[int]] = {}
        self.best: dict[tuple, int] = {}
        self._reset_counters()

    def _reset_counters(self) -> None:
        self.nodes = 0
        self.leaves = 0
        self.tt_hits = 0
        self.researches = 0

    def _ordered(self, cards: tuple[int, ...], m1: int, m2: int, pending: int, maximizing: bool) -> list[int]:
        cards_list = list(cards)
        if self.ordering is not None:
            w1, w2 = self.ordering.weights_masks(self.game, m1, m2)
            w = w1 if maximizing else w2
            cards_list = [c for _, c in sorted(zip(-w, cards), key=lambda t: (t[0], t[1]))]
        if self.use_tt:
            bm = self.best.get((m1, m2, pending))
            if bm is not None and bm in cards_list:
                cards_list.remove(bm)
                cards_list.insert(0, bm)
        return cards_list

    def _search(self, m1: int, m2: int, pending: int, depth: int, alpha: int, beta: int) -> int:
        self.nodes += 1
        if m1 == 0 or depth == 0:
            self.leaves += 1
            return 0
        key = (m1, m2, pending, depth)
        if self.use_tt:
            entry = self.tt.get(key)
            if entry is not None:
                lo, hi = entry
                if lo >= beta:
                    self.tt_hits += 1
                    return lo
                if hi <= alpha:
                    self.tt_hits += 1
                    return hi
                if lo == hi:
                    self.tt_hits += 1
                    return lo
                alpha = max(alpha, lo)
                beta = min(beta, hi)
        alpha0, beta0 = alpha, beta
        game = self.game
        maximizing = pending == 0
        best_move = 0
        if maximizing:
            order = self._ordered(mask_to_cards(m1), m1, m2, 0, True)
            best = -INF
            a = alpha
            first = True
            for card in order:
                if first or not self.scout:
                    v = self._search(m1, m2, card, depth - 1, a, beta)
                else:
                    v = self._search(m1, m2, card, depth - 1, a, a + 1)
                    if a < v < beta:
                        self.researches += 1
                        v = self._search(m1, m2, card, depth - 1, v, beta)
                first = False
                if v > best:
                    best = v
                    best_move = card
                if best > a:
                    a = best
                if best >= beta:
                    break
        else:
            r = game.n - m1.bit_count()
            prize = game.prize_order[r]
            order = self._ordered(mask_to_cards(m2), m1, m2, pending, False)
            best = INF
            b = beta
            first = True
            bit1 = 1 << (pending - 1)
            for card in order:
                delta = prize if pending > card else (-prize if pending < card else 0)
                nm1, nm2 = m1 & ~bit1, m2 & ~(1 << (card - 1))
                if first or not self.scout:
                    v = delta + self._search(nm1, nm2, 0, depth - 1, alpha - delta, b - delta)
                else:
                    v = delta + self._search(nm1, nm2, 0, depth - 1, b - 1 - delta, b - delta)
                    if alpha < v < b:
                        self.researches += 1
                        v = delta + self._search(nm1, nm2, 0, depth - 1, alpha - delta, v - delta)
                first = False
                if v < best:
                    best = v
                    best_move = card
                if best < b:
                    b = best
                if best <= alpha:
                    break
        if self.use_tt:
            entry = self.tt.get(key)
            if entry is None:
                entry = [-INF, INF]
                self.tt[key] = entry
            if best <= alpha0:
                entry[1] = min(entry[1], best)
            elif best >= beta0:
                entry[0] = max(entry[0], best)
            else:
                entry[0] = entry[1] = best
            self.best[(m1, m2, pending)] = best_move
        return best

    def _root(self, m1: int, m2: int, depth: int, guess: int) -> int:
        if self.mode == "alphabeta":
            return self._search(m1, m2, 0, depth, -INF, INF)
        if self.mode == "mtdf":
            g, lo, hi = guess, -INF, INF
            iterations = 0
            while lo < hi:
                beta = g + 1 if g == lo else g
                g = self._search(m1, m2, 0, depth, beta - 1, beta)
                if g < beta:
                    hi = g
                else:
                    lo = g
                iterations += 1
            self.researches += max(0, iterations - 1)
            return g
        w = self.aspiration
        v = self._search(m1, m2, 0, depth, guess - w, guess + w)
        if v <= guess - w:
            self.researches += 1
            v = self._search(m1, m2, 0, depth, -INF, v + 1)
        elif v >= guess + w:
            self.researches += 1
            v = self._search(m1, m2, 0, depth, v - 1, INF)
        return v

    def iterative_deepening(self, m1: int, m2: int, max_depth: int) -> list[DepthRecord]:
        self.tt.clear()
        self.best.clear()
        records = []
        guess = 0
        limit = min(max_depth, 2 * m1.bit_count())
        for depth in range(1, limit + 1):
            self._reset_counters()
            start = time.perf_counter()
            value = self._root(m1, m2, depth, guess)
            seconds = time.perf_counter() - start
            guess = value
            records.append(DepthRecord(depth, value, self.nodes, self.leaves, self.tt_hits, self.researches, seconds))
        return records

    def solve_full(self) -> SearchResult:
        game = self.game
        root = game.initial_state()
        self.tt.clear()
        self.best.clear()
        self._reset_counters()
        start = time.perf_counter()
        value = self._search(root.hand1, root.hand2, 0, 2 * game.n, -INF, INF)
        elapsed = time.perf_counter() - start
        stats = SearchStats(
            visited_states=self.nodes,
            expanded_nodes=self.nodes - self.leaves,
            leaf_nodes=self.leaves,
            tt_hits=self.tt_hits,
            total_time=elapsed,
        )
        return SearchResult(
            algorithm="sequential_alpha_beta",
            n=game.n,
            depth=2 * game.n,
            exact=True,
            exact_for_simultaneous=False,
            value=float(value),
            stats=stats,
        )


def full_tree_leaves(remaining_rounds: int, depth: int) -> float:
    plies = []
    for k in range(remaining_rounds):
        plies.extend([remaining_rounds - k, remaining_rounds - k])
    return float(np.prod(plies[:depth], dtype=float))


def sample_position(game: Goofspiel, rounds: int, seed: int) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    state = game.initial_state()
    for _ in range(rounds):
        a = int(rng.choice(game.legal_actions(state, 1)))
        b = int(rng.choice(game.legal_actions(state, 2)))
        state = game.step(state, a, b)
    return state.hand1, state.hand2
