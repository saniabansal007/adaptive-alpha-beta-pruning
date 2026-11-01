from algorithms.smab import SMAB
from algorithms.transposition_table import BoundType, TranspositionTable, ZobristHasher
from goofspiel.game import Goofspiel
from goofspiel.state import GoofspielState


def test_identical_states_same_key():
    g = Goofspiel(4)
    h = ZobristHasher(4)
    a = g.step(g.step(g.initial_state(), 4, 1), 1, 4)
    b = g.step(g.step(g.initial_state(), 4, 1), 1, 4)
    assert h.key(a) == h.key(b)


def test_transposed_histories_share_key():
    g = Goofspiel(4)
    h = ZobristHasher(4)
    a = g.step(g.step(g.initial_state(), 1, 2), 3, 4)
    b = g.step(g.step(g.initial_state(), 1, 2), 3, 4)
    assert a.relative_key() == b.relative_key()
    assert h.key(a) == h.key(b)


def test_logically_distinct_states_have_distinct_keys():
    n = 5
    h = ZobristHasher(n)
    seen = {}
    for m1 in range(1 << n):
        for m2 in range(1 << n):
            if m1.bit_count() != m2.bit_count():
                continue
            key = h.key_masks(m1, m2, n - m1.bit_count())
            assert key not in seen
            seen[key] = (m1, m2)


def test_depth_changes_key():
    h = ZobristHasher(4)
    assert h.key_masks(15, 15, 0, 2) != h.key_masks(15, 15, 0, 3)


def test_score_difference_omitted_from_key():
    h = ZobristHasher(3)
    a = GoofspielState(3, 3, 3, 1, 3)
    b = GoofspielState(3, 3, 3, 1, -3)
    assert h.key(a) == h.key(b)
    assert a.full_key() != b.full_key()


def test_bound_types_merge_to_exact():
    tt = TranspositionTable()
    tt.store(1, ("c",), 2.0, BoundType.LOWER, 5.0)
    e = tt.probe(1, ("c",))
    assert e.lower == 2.0 and e.upper == 5.0
    tt.store(1, ("c",), 2.0, BoundType.UPPER, 5.0)
    e = tt.probe(1, ("c",))
    assert e.lower == e.upper == 2.0


def test_bounds_only_tighten():
    tt = TranspositionTable()
    tt.store(7, ("c",), 1.0, BoundType.LOWER, 5.0)
    tt.store(7, ("c",), -1.0, BoundType.LOWER, 5.0)
    assert tt.probe(7, ("c",)).lower == 1.0
    tt.store(7, ("c",), 4.0, BoundType.UPPER, 5.0)
    tt.store(7, ("c",), 4.5, BoundType.UPPER, 5.0)
    assert tt.probe(7, ("c",)).upper == 4.0


def test_collision_detected_by_check():
    tt = TranspositionTable()
    tt.store(9, ("a",), 1.0, BoundType.EXACT, 3.0)
    assert tt.probe(9, ("b",)) is None
    assert tt.collisions == 1


def test_safe_bound_reuse_values_stay_within_true_value():
    g = Goofspiel(4, (2, 4, 1, 3))
    engine = SMAB(g)
    value = engine.solve().value
    for entry in engine.tt._table.values():
        assert entry.lower <= entry.upper + 1e-9
    root_key = engine.hasher.key(g.initial_state(), g.n)
    root = engine.tt._table[root_key]
    assert root.lower - 1e-6 <= value <= root.upper + 1e-6


def test_cache_on_off_agree_for_smab():
    for order in [(3, 2, 1), (1, 3, 2), (2, 3, 1)]:
        g = Goofspiel(3, order)
        assert abs(SMAB(g, use_tt=True).solve().value - SMAB(g, use_tt=False).solve().value) < 1e-7
