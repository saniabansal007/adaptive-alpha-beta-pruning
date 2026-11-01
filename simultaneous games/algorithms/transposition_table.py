from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from config import SEED
from goofspiel.state import GoofspielState


class BoundType(Enum):
    EXACT = "exact"
    LOWER = "lower"
    UPPER = "upper"


class ZobristHasher:
    def __init__(self, n: int, seed: int = SEED) -> None:
        rng = np.random.default_rng(seed)
        draws = [int(x) for x in rng.integers(1, 2**62, size=2 * n + (n + 1) + (n + 2), dtype=np.int64)]
        self.z1 = draws[:n]
        self.z2 = draws[n : 2 * n]
        self.zr = draws[2 * n : 3 * n + 1]
        self.zd = draws[3 * n + 1 :]
        size = 1 << n
        self.h1 = [0] * size
        self.h2 = [0] * size
        for mask in range(1, size):
            low = (mask & -mask).bit_length() - 1
            self.h1[mask] = self.h1[mask & (mask - 1)] ^ self.z1[low]
            self.h2[mask] = self.h2[mask & (mask - 1)] ^ self.z2[low]

    def key_masks(self, hand1: int, hand2: int, round_index: int, depth: int = 0) -> int:
        return self.h1[hand1] ^ self.h2[hand2] ^ self.zr[round_index] ^ self.zd[depth]

    def key(self, state: GoofspielState, depth: int = 0) -> int:
        return self.key_masks(state.hand1, state.hand2, state.round_index, depth)


@dataclass(slots=True)
class TTEntry:
    lower: float
    upper: float
    check: tuple


class TranspositionTable:
    def __init__(self) -> None:
        self._table: dict[int, TTEntry] = {}
        self.probes = 0
        self.hits = 0
        self.stores = 0
        self.collisions = 0

    def __len__(self) -> int:
        return len(self._table)

    def clear(self) -> None:
        self._table.clear()

    def probe(self, key: int, check: tuple) -> TTEntry | None:
        self.probes += 1
        entry = self._table.get(key)
        if entry is None:
            return None
        if entry.check != check:
            self.collisions += 1
            return None
        self.hits += 1
        return entry

    def store(self, key: int, check: tuple, value: float, bound: BoundType, remaining: float) -> None:
        self.stores += 1
        entry = self._table.get(key)
        if entry is None or entry.check != check:
            entry = TTEntry(-remaining, remaining, check)
            self._table[key] = entry
        if bound is BoundType.EXACT:
            entry.lower = max(entry.lower, value)
            entry.upper = min(entry.upper, value)
        elif bound is BoundType.LOWER:
            entry.lower = max(entry.lower, value)
        else:
            entry.upper = min(entry.upper, value)
        if entry.lower > entry.upper:
            mid = 0.5 * (entry.lower + entry.upper)
            entry.lower = entry.upper = mid
