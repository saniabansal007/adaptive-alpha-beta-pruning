from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from goofspiel.game import Goofspiel


@dataclass
class SearchStats:
    visited_states: int = 0
    expanded_nodes: int = 0
    entries_total: int = 0
    entries_evaluated: int = 0
    cutoff_high: int = 0
    cutoff_low: int = 0
    cutoff_tt: int = 0
    closed_exact: int = 0
    dominated_rows: int = 0
    dominated_cols: int = 0
    dominance_lp_calls: int = 0
    solver_calls: int = 0
    solver_lp_calls: int = 0
    tt_probes: int = 0
    tt_hits: int = 0
    tt_stores: int = 0
    ranker_calls: int = 0
    ranker_time: float = 0.0
    matrix_time: float = 0.0
    lp_time: float = 0.0
    total_time: float = 0.0
    mtd_iterations: int = 0
    leaf_nodes: int = 0
    peak_memory_kb: float = float("nan")
    # --- counters for the enhanced (smart-TT / joint-order / adaptive) search ---------------
    tt_replacements: int = 0     # valid entries evicted by the replacement policy
    tt_rejected: int = 0         # candidates not admitted (smart policy: lower value than victims)
    tt_mirror_hits: int = 0      # hits served through the player-swap symmetry
    tt_entries: int = 0          # entries resident at the end of the solve
    dom_reused: int = 0          # dominated actions restored from the TT instead of re-proved
    hint_used: int = 0           # TT best-cell hints that were still unresolved and got priority
    probe_searches: int = 0      # cell searches opened with an adaptive (narrow) probe window
    probe_resolved: int = 0      # probe searches that landed inside the window (exact cell value)
    solver_cache_hits: int = 0   # matrix values served from the solver memo
    solver_fallbacks: int = 0    # fast-solver certificate failures that fell back to HiGHS

    @property
    def lp_calls_total(self) -> int:
        return self.solver_lp_calls + self.dominance_lp_calls

    @property
    def overhead_time(self) -> float:
        return max(0.0, self.total_time - self.matrix_time - self.lp_time - self.ranker_time)

    @property
    def prune_pct(self) -> float:
        if self.entries_total == 0:
            return 0.0
        return 100.0 * (1.0 - self.entries_evaluated / self.entries_total)

    @property
    def tt_hit_rate(self) -> float:
        if self.tt_probes == 0:
            return 0.0
        return self.tt_hits / self.tt_probes

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["lp_calls_total"] = self.lp_calls_total
        data["overhead_time"] = self.overhead_time
        data["prune_pct"] = self.prune_pct
        data["tt_hit_rate"] = self.tt_hit_rate
        return data


@dataclass
class SearchResult:
    algorithm: str
    n: int
    depth: int
    exact: bool
    exact_for_simultaneous: bool
    value: float
    stats: SearchStats
    root_cards1: tuple[int, ...] = ()
    root_cards2: tuple[int, ...] = ()
    root_strategy1: np.ndarray | None = None
    root_strategy2: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ActionOrdering:
    name = "natural"

    def __init__(self) -> None:
        self.time = 0.0
        self.calls = 0

    def weights(self, game: Goofspiel, state) -> tuple[np.ndarray, np.ndarray]:
        return self.weights_masks(game, state.hand1, state.hand2)

    def weights_masks(self, game: Goofspiel, hand1: int, hand2: int) -> tuple[np.ndarray, np.ndarray]:
        from goofspiel.state import mask_to_cards

        c1 = mask_to_cards(hand1)
        c2 = mask_to_cards(hand2)
        r = game.n - len(c1)
        prize = game.prize_order[r] if r < game.n else 0
        return self._weights(c1, prize), self._weights(c2, prize)

    def _weights(self, cards: tuple[int, ...], prize: int) -> np.ndarray:
        return 1.0 / (1.0 + np.arange(len(cards), dtype=float))


class NaturalOrdering(ActionOrdering):
    name = "natural"


class ReverseOrdering(ActionOrdering):
    name = "reverse"

    def _weights(self, cards, prize):
        return 1.0 / (1.0 + np.arange(len(cards) - 1, -1, -1, dtype=float))


class HeuristicOrdering(ActionOrdering):
    name = "heuristic"

    def _weights(self, cards, prize):
        arr = np.asarray(cards, dtype=float)
        return 1.0 / (1.0 + np.abs(arr - prize)) + 1e-3 * arr


class RandomOrdering(ActionOrdering):
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def _weights(self, cards, prize):
        return self.rng.random(len(cards)) + 1e-3


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.start
