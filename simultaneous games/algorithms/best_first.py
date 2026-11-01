from __future__ import annotations

from algorithms.common import ActionOrdering, SearchResult
from algorithms.smab import INF, SMAB
from config import TOL
from goofspiel.game import Goofspiel


class MemoryEnhancedSMAB:
    def __init__(
        self,
        game: Goofspiel,
        ordering: ActionOrdering | None = None,
        initial_guess: float = 0.0,
        window: float = 1.0,
        use_dominance: bool = True,
        name: str = "best_first_mtd",
        max_iterations: int = 2000,
    ) -> None:
        self.game = game
        self.ordering = ordering
        self.initial_guess = initial_guess
        self.window = window
        self.name = name
        self.max_iterations = max_iterations
        self.engine = SMAB(game, ordering=ordering, use_tt=True, use_dominance=use_dominance, name=name)

    def solve(self) -> SearchResult:
        eng = self.engine
        eng.start()
        game = self.game
        remaining = float(game.remaining_prize_sum(game.initial_state()))
        lo, hi = -remaining, remaining
        g = min(max(self.initial_guess, lo), hi)
        iterations = 0
        while hi - lo > TOL and iterations < self.max_iterations:
            beta = g + self.window if g - lo <= TOL else g
            alpha = beta - self.window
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
        value = eng.search_root(-INF, INF, record=True)
        eng.stats.mtd_iterations = iterations
        return eng.result(value, self.name)
