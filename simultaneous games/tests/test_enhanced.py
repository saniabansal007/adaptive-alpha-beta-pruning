import numpy as np
import pytest

from algorithms.backward_induction import BackwardInduction
from algorithms.enhanced_search import EnhancedSearch, EnhancedSMAB
from algorithms.joint_ranker import JOINT_FEATURES, JointOrdering, joint_features, joint_features_batch
from algorithms.learned_ranker import check_feature_names, train_bundle
from algorithms.saffidine_bounds import best_case_leaves, best_case_visited, branching_for, full_tree_leaves
from algorithms.smart_tt import NullTT, SmartTT
from algorithms.transposition_table import BoundType, ZobristHasher
from goofspiel.fast_solver import FastMatrixSolver
from goofspiel.game import Goofspiel
from goofspiel.payoff_matrix import MatrixGameSolver

ORDERS = [(3, 2, 1), (2, 4, 1, 3), (4, 3, 2, 1), (3, 5, 1, 4, 2), (5, 4, 3, 2, 1)]


@pytest.fixture(scope="module")
def bundle():
    return train_bundle(((3, 3), (4, 5), (5, 3)), 2, log=lambda s: None)


def test_fast_solver_matches_highs():
    rng = np.random.default_rng(7)
    ref, fast = MatrixGameSolver(), FastMatrixSolver()
    for t in range(300):
        m, k = rng.integers(1, 7, size=2)
        A = rng.integers(-3, 4, (m, k)).astype(float) if t % 2 else rng.random((m, k)) * 6 - 3
        a, b = ref.solve(A), fast.solve(A)
        assert b.value == pytest.approx(a.value, abs=1e-8)
        assert (b.row_strategy @ A).min() >= a.value - 1e-7
        assert (A @ b.col_strategy).max() <= a.value + 1e-7


def test_fast_dominance_matches_lp():
    rng = np.random.default_rng(3)
    ref, fast = MatrixGameSolver(), FastMatrixSolver()
    for _ in range(40):
        lo = rng.random((5, 5))
        hi = lo + rng.random((5, 5)) * 0.4
        for i in range(5):
            others = np.array([r for r in range(5) if r != i])
            cols = np.arange(5)
            assert ref.row_dominated(lo, hi, i, others, cols) == fast.row_dominated(lo, hi, i, others, cols)
            assert ref.col_dominated(lo, hi, i, others, cols) == fast.col_dominated(lo, hi, i, others, cols)


def test_tt_symmetry_negates_bounds():
    h = ZobristHasher(4)
    tt = SmartTT(h)
    tt.store(0b0111, 0b1110, 1, 3, 1.5, BoundType.LOWER, 6.0, work=3, best=(1, 4), dom_r=0b1, dom_c=0b0)
    lo, hi, best, dr, dc = tt.probe(0b1110, 0b0111, 1, 3)  # mirrored state
    assert (lo, hi) == (-6.0, -1.5)
    assert best == (4, 1) and dr == 0 and dc == 0b1
    assert tt.mirror_hits == 1


@pytest.mark.parametrize("policy", ["lru", "depth", "smart"])
def test_bounded_tt_respects_capacity(policy):
    h = ZobristHasher(6)
    tt = SmartTT(h, capacity=16, policy=policy)
    for a in range(1, 64):
        for b in range(a, 64):
            if a.bit_count() == b.bit_count() and a.bit_count() == 3:
                tt.store(a, b, 3, 3, 0.0, BoundType.EXACT, 6.0, work=a + b)
    assert len(tt) <= 16
    assert tt.replacements > 0


def test_null_tt_is_inert():
    tt = NullTT()
    tt.store(1, 1, 0, 1, 0.0, BoundType.EXACT, 1.0, 1)
    assert tt.probe(1, 1, 0, 1) is None and len(tt) == 0


def _strategy_ok(g, bi, res, ref):
    x, y = np.zeros(g.n), np.zeros(g.n)
    for c, p in zip(res.root_cards1, res.root_strategy1):
        x[c - 1] = p
    for c, p in zip(res.root_cards2, res.root_strategy2):
        y[c - 1] = p
    M = bi.root_matrix
    return (x @ M).min() >= ref - 1e-6 and (M @ y).max() <= ref + 1e-6


CONFIGS = [
    dict(smart_tt=False, joint_order=False, adaptive=False),
    dict(smart_tt=True, joint_order=False, adaptive=False),
    dict(smart_tt=True, joint_order=True, adaptive=False),
    dict(smart_tt=True, joint_order=True, adaptive=True),
    dict(smart_tt=True, joint_order=True, adaptive=True, tt_capacity_frac=0.3),
    dict(smart_tt=True, joint_order=True, adaptive=True, tt_capacity_frac=0.3, tt_policy="lru"),
]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("cfg", range(len(CONFIGS)))
def test_enhanced_is_exact(order, cfg, bundle):
    g = Goofspiel(len(order), order)
    bi = BackwardInduction(g)
    ref = bi.solve().value
    res = EnhancedSearch(g, bundle, **CONFIGS[cfg]).solve()
    assert res.value == pytest.approx(ref, abs=1e-6)
    assert _strategy_ok(g, bi, res, ref)  # certified optimal root strategies, even with a tiny TT


def test_enhanced_exact_on_nonzero_value_subgame(bundle):
    # asymmetric hands -> non-trivial value; compare with exhaustive search from that state
    g = Goofspiel(4, (2, 4, 1, 3))
    s = g.step(g.initial_state(), 4, 1)
    ref = BackwardInduction(g)._value(s, g.n - s.round_index)
    for kw in (dict(), dict(adaptive=True), dict(use_tt=False)):
        eng = EnhancedSMAB(g, joint=JointOrdering(bundle.joint), **kw)
        eng.start()
        v = eng._search(s, -float("inf"), float("inf"), g.n - s.round_index)
        assert v == pytest.approx(ref, abs=1e-6)
    assert abs(ref) > 1e-6


def test_enhanced_reduces_work_vs_plain_smab(bundle):
    from algorithms.smab import SMAB

    g = Goofspiel(5)
    plain = SMAB(g).solve().stats
    enh = EnhancedSearch(g, bundle).solve().stats
    assert enh.visited_states < plain.visited_states
    assert enh.solver_calls < plain.solver_calls
    assert enh.tt_mirror_hits > 0


def test_joint_features_batch_matches_single_and_are_clean():
    g = Goofspiel(6, (5, 6, 3, 4, 2, 1))
    H1 = np.array([0b001111, 0b110011, 0b101011])
    H2 = np.array([0b111100, 0b001111, 0b110101])
    X = joint_features_batch(g, H1, H2)
    assert X.shape == (3 * 16, len(JOINT_FEATURES))
    for s in range(3):
        assert np.allclose(X[16 * s : 16 * (s + 1)], joint_features(g, int(H1[s]), int(H2[s])))
    check_feature_names(JOINT_FEATURES)


def test_joint_ordering_mirror_consistency(bundle):
    g = Goofspiel(4)
    jo = JointOrdering(bundle.joint)
    p, q = jo.matrices(g, 0b0111, 0b1110)
    p2, q2 = jo.matrices(g, 0b1110, 0b0111)
    assert np.allclose(p2, p.T) and np.allclose(q2, -q.T)


def test_saffidine_best_case_formulas():
    for b in (2, 3, 5):
        for d in (1, 2, 3, 4):
            assert best_case_leaves([b] * d) == 2 * b**d - 1
            assert full_tree_leaves([b] * d) == b ** (2 * d)
    # best case never exceeds the unpruned tree and grows with depth
    prev = 0
    for d in range(1, 6):
        v = best_case_visited(branching_for(6, d))
        assert v > prev
        prev = v
    assert best_case_visited([3]) == 1
