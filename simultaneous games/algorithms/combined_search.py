from __future__ import annotations

import time

from algorithms.best_first import MemoryEnhancedSMAB
from algorithms.common import SearchResult
from algorithms.learned_ranker import LearnedOrdering, RankerBundle
from algorithms.smab import SMAB
from goofspiel.game import Goofspiel


class CombinedSearch:
    def __init__(self, game: Goofspiel, bundle: RankerBundle, use_value_guess: bool = True, name: str = "combined") -> None:
        self.game = game
        self.bundle = bundle
        self.use_value_guess = use_value_guess
        self.name = name

    def solve(self) -> SearchResult:
        ordering = LearnedOrdering(self.bundle)
        guess = 0.0
        guess_time = 0.0
        if self.use_value_guess:
            t0 = time.perf_counter()
            root = self.game.initial_state()
            guess = float(self.bundle.predict_value(self.game, root.hand1, root.hand2))
            guess_time = time.perf_counter() - t0
        search = MemoryEnhancedSMAB(self.game, ordering=ordering, initial_guess=guess, name=self.name)
        t_start = time.perf_counter()
        result = search.solve()
        result.stats.ranker_time += guess_time
        result.stats.total_time += guess_time
        result.extra["initial_guess"] = guess
        result.extra["wall_time"] = time.perf_counter() - t_start + guess_time
        return result


class ApproximateTopKSearch:
    def __init__(self, game: Goofspiel, bundle: RankerBundle, top_k: int = 3, name: str = "combined_approx_topk") -> None:
        self.game = game
        self.bundle = bundle
        self.top_k = top_k
        self.name = name

    def solve(self) -> SearchResult:
        ordering = LearnedOrdering(self.bundle)
        engine = SMAB(self.game, ordering=ordering, use_tt=True, top_k=self.top_k, name=self.name)
        result = engine.solve()
        result.exact = False
        result.exact_for_simultaneous = False
        return result
