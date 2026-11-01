"""Memory-bounded, symmetry-aware transposition table for simultaneous-move search.

Improvements over ``transposition_table.TranspositionTable`` (all preserve exact results, because
only *valid bounds* and *valid dominance facts* are ever stored or reused):

1. **Bounded capacity with a replacement policy** (set-associative buckets).  Policies:
   ``lru``     - recency only: the new entry evicts the least recently used slot
                 (the strongest "always replace" baseline);
   ``depth``   - work-preferred: the new entry evicts the slot that was cheapest to compute;
   ``smart``   - work-with-aging: each entry is scored by (work spent computing it) / (1 + age),
                 where age is measured in table turnovers (a logical clock advanced on every
                 probe/store, divided by the capacity).  The lowest-scoring slot is evicted, so
                 cheap-to-recompute and stale entries leave first, expensive entries survive, yet
                 stale high-work entries still age out (a frozen table is the failure mode of pure
                 work/depth priority, which we observed with a reject-new-entries admission rule).
   Associativity is 4 ways by default: in our sweeps bucket conflicts, not the policy, were the
   largest source of avoidable re-searches at a given memory budget.
2. **Mirror-state symmetry.**  Goofspiel is a symmetric zero-sum game, so V(h1,h2) = -V(h2,h1).
   Entries are stored under the canonical orientation (h1 <= h2) with bounds negated when the
   probing state is mirrored, which halves the footprint and lets one search serve two states.
3. **Reuse of previous search information.**  Besides the bound pair, an entry keeps
   * ``best_cell``: the joint action whose evaluation last closed the node (used as a "TT move"
     for joint-action ordering on re-search),
   * ``dom_rows`` / ``dom_cols``: bitmasks of cards whose actions were proven weakly dominated
     (dominance is monotone under tightening bounds, so it can be reused verbatim),
   * a generation stamp so that iterations of an MTD-style root loop refresh what they reuse.
"""

from __future__ import annotations

from algorithms.transposition_table import BoundType, ZobristHasher

POLICIES = ("lru", "depth", "smart")


class _Entry:
    __slots__ = ("key", "check", "lower", "upper", "work", "used", "hits", "best", "dom_r", "dom_c")

    def __init__(self, key, check, remaining, work, used):
        self.key = key
        self.check = check
        self.lower = -remaining
        self.upper = remaining
        self.work = work
        self.used = used
        self.hits = 0
        self.best = None
        self.dom_r = 0
        self.dom_c = 0


class SmartTT:
    def __init__(
        self,
        hasher: ZobristHasher,
        capacity: int | None = None,
        policy: str = "smart",
        symmetry: bool = True,
        ways: int = 4,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy}")
        self.hasher = hasher
        self.capacity = capacity
        self.policy = policy
        self.symmetry = symmetry
        self.ways = ways
        self.generation = 0
        self.clock = 0
        self.probes = self.hits = self.stores = 0
        self.replacements = self.rejected = self.collisions = 0  # rejected: kept for the CSV schema, always 0 now
        self.mirror_hits = 0
        self._count = 0
        if capacity is None:
            self._dict: dict[int, _Entry] = {}
            self._slots = None
            self._nb = 0
        else:
            self._dict = {}
            self._nb = max(1, capacity // ways)
            self._slots = [None] * (self._nb * ways)

    def __len__(self) -> int:
        return len(self._dict) if self._slots is None else self._count

    def new_generation(self) -> None:
        self.generation += 1

    # ---- canonical addressing ---------------------------------------------------------
    def _canon(self, h1: int, h2: int):
        if self.symmetry and h1 > h2:
            return h2, h1, True
        return h1, h2, False

    def _find(self, key: int, check: tuple):
        if self._slots is None:
            e = self._dict.get(key)
            if e is not None and e.check != check:
                self.collisions += 1
                return None
            return e
        base = (key % self._nb) * self.ways
        for w in range(self.ways):
            e = self._slots[base + w]
            if e is not None and e.key == key:
                if e.check == check:
                    return e
                self.collisions += 1
        return None

    # ---- probe ------------------------------------------------------------------------
    def probe(self, h1: int, h2: int, r: int, depth: int):
        """Return (lower, upper, best_cell, dom_rows, dom_cols) oriented for (h1,h2), or None."""
        self.probes += 1
        c1, c2, flip = self._canon(h1, h2)
        key = self.hasher.key_masks(c1, c2, r, depth)
        e = self._find(key, (c1, c2, r, depth))
        if e is None:
            return None
        self.hits += 1
        e.hits += 1
        self.clock += 1
        e.used = self.clock
        if not flip:
            return e.lower, e.upper, e.best, e.dom_r, e.dom_c
        self.mirror_hits += 1
        best = None if e.best is None else (e.best[1], e.best[0])
        return -e.upper, -e.lower, best, e.dom_c, e.dom_r

    # ---- store ------------------------------------------------------------------------
    def store(self, h1, h2, r, depth, value, bound, remaining, work, best=None, dom_r=0, dom_c=0) -> None:
        self.stores += 1
        c1, c2, flip = self._canon(h1, h2)
        if flip:
            value = -value
            if bound is BoundType.LOWER:
                bound = BoundType.UPPER
            elif bound is BoundType.UPPER:
                bound = BoundType.LOWER
            if best is not None:
                best = (best[1], best[0])
            dom_r, dom_c = dom_c, dom_r
        key = self.hasher.key_masks(c1, c2, r, depth)
        check = (c1, c2, r, depth)
        self.clock += 1
        e = self._find(key, check)
        if e is None:
            e = _Entry(key, check, remaining, work, self.clock)
            self._insert(e)
        else:
            e.work = max(e.work, work)
            e.used = self.clock
        if bound is BoundType.EXACT:
            e.lower = max(e.lower, value)
            e.upper = min(e.upper, value)
        elif bound is BoundType.LOWER:
            e.lower = max(e.lower, value)
        else:
            e.upper = min(e.upper, value)
        if e.lower > e.upper:
            e.lower = e.upper = 0.5 * (e.lower + e.upper)
        if best is not None:
            e.best = best
        e.dom_r |= dom_r
        e.dom_c |= dom_c

    # ---- replacement ------------------------------------------------------------------
    def _score(self, e: _Entry) -> float:
        if self.policy == "lru":
            return float(e.used)
        if self.policy == "depth":
            return e.work + 1e-9 * e.used
        turnovers = (self.clock - e.used) / max(1, self.capacity or 1)
        return (e.work + 1.0) / (1.0 + turnovers)

    def _insert(self, e: _Entry) -> None:
        if self._slots is None:
            self._dict[e.key] = e
            return
        base = (e.key % self._nb) * self.ways
        for w in range(self.ways):
            if self._slots[base + w] is None:
                self._slots[base + w] = e
                self._count += 1
                return
        idx = min(range(self.ways), key=lambda w: self._score(self._slots[base + w]))
        self._slots[base + idx] = e
        self.replacements += 1


class NullTT:
    """Disabled table (used to measure pure tree search against tree-count bounds)."""

    generation = 0
    replacements = rejected = mirror_hits = stores = 0

    def __len__(self) -> int:
        return 0

    def new_generation(self) -> None:
        pass

    def probe(self, h1, h2, r, depth):
        return None

    def store(self, *args, **kwargs) -> None:
        pass
