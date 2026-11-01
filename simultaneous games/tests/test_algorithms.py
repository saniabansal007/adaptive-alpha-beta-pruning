import numpy as np
import pytest

from algorithms.backward_induction import BackwardInduction
from algorithms.best_first import MemoryEnhancedSMAB
from algorithms.combined_search import ApproximateTopKSearch, CombinedSearch
from algorithms.common import HeuristicOrdering, NaturalOrdering, RandomOrdering, ReverseOrdering
from algorithms.learned_ranker import (
    ACTION_FEATURES,
    STATE_FEATURES,
    LearnedOrdering,
    action_features,
    assert_no_leakage,
    check_feature_names,
    make_split,
    state_features,
    train_bundle,
)
from algorithms.sequential_alpha_beta_baseline import SequentialSearch
from algorithms.smab import SMAB
from goofspiel.game import Goofspiel

ORDERS = [(2, 1), (3, 2, 1), (1, 3, 2), (2, 3, 1), (4, 3, 2, 1), (2, 4, 1, 3), (3, 1, 4, 2)]


@pytest.fixture(scope="module")
def bundle():
    return train_bundle(((3, 3), (4, 5)), 2, log=lambda s: None)


def game_for(order):
    return Goofspiel(len(order), order)


@pytest.mark.parametrize("order", ORDERS)
def test_smab_matches_exhaustive(order):
    g = game_for(order)
    ref = BackwardInduction(g).solve().value
    assert SMAB(g).solve().value == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("order", ORDERS)
def test_cache_on_off_exhaustive(order):
    g = game_for(order)
    assert BackwardInduction(g, use_cache=True).solve().value == pytest.approx(
        BackwardInduction(g, use_cache=False).solve().value, abs=1e-7
    )


@pytest.mark.parametrize("order", [(3, 2, 1), (2, 4, 1, 3), (3, 1, 4, 2)])
def test_ordering_independence(order):
    g = game_for(order)
    ref = BackwardInduction(g).solve().value
    for ordering in (NaturalOrdering(), ReverseOrdering(), HeuristicOrdering(), RandomOrdering(3), RandomOrdering(11)):
        assert SMAB(g, ordering=ordering).solve().value == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("order", ORDERS)
def test_mtd_style_matches_exhaustive(order):
    g = game_for(order)
    ref = BackwardInduction(g).solve().value
    assert MemoryEnhancedSMAB(g).solve().value == pytest.approx(ref, abs=1e-6)
    assert MemoryEnhancedSMAB(g, initial_guess=2.5).solve().value == pytest.approx(ref, abs=1e-6)


@pytest.mark.parametrize("order", [(3, 2, 1), (2, 3, 1), (4, 3, 2, 1), (2, 4, 1, 3)])
def test_learned_and_combined_exact(order, bundle):
    g = game_for(order)
    ref = BackwardInduction(g).solve().value
    assert SMAB(g, ordering=LearnedOrdering(bundle)).solve().value == pytest.approx(ref, abs=1e-6)
    assert CombinedSearch(g, bundle).solve().value == pytest.approx(ref, abs=1e-6)


def test_dominance_off_matches(order=(2, 4, 1, 3)):
    g = game_for(order)
    ref = BackwardInduction(g).solve().value
    assert SMAB(g, use_dominance=False).solve().value == pytest.approx(ref, abs=1e-6)


def test_root_strategy_is_optimal():
    g = game_for((4, 3, 2, 1))
    bi = BackwardInduction(g)
    ref = bi.solve()
    res = SMAB(g).solve()
    x = np.zeros(g.n)
    for c, p in zip(res.root_cards1, res.root_strategy1):
        x[c - 1] = p
    assert (x @ bi.root_matrix).min() >= ref.value - 1e-6


def test_depth_limited_is_flagged():
    g = Goofspiel(4)
    res = SMAB(g, depth=2).solve()
    assert not res.exact
    assert BackwardInduction(g, depth=2).solve().value == pytest.approx(res.value, abs=1e-6)


def test_approximate_is_flagged(bundle):
    res = ApproximateTopKSearch(Goofspiel(4), bundle, 2).solve()
    assert not res.exact and not res.exact_for_simultaneous


def test_sequential_is_flagged_non_equivalent():
    g = Goofspiel(3, (3, 1, 2))
    res = SequentialSearch(g, "alphabeta").solve_full()
    assert not res.exact_for_simultaneous


def test_sequential_engines_agree_on_value():
    g = Goofspiel(5, (3, 5, 1, 4, 2))
    s = g.initial_state()
    finals = set()
    for mode in ("alphabeta", "negascout", "mtdf", "adaptive"):
        recs = SequentialSearch(g, mode).iterative_deepening(s.hand1, s.hand2, 6)
        finals.add(recs[-1].value)
    assert len(finals) == 1


def test_sequential_differs_from_simultaneous_in_general():
    diffs = 0
    for order in [(3, 2, 1), (2, 3, 1), (1, 3, 2), (4, 3, 2, 1), (2, 4, 1, 3)]:
        g = game_for(order)
        simul = BackwardInduction(g).solve().value
        seq = SequentialSearch(g, "alphabeta").solve_full().value
        diffs += int(abs(simul - seq) > 1e-6)
    assert diffs > 0


def test_ranker_split_has_no_leakage():
    for n in (3, 4, 5, 6):
        split = make_split(n, 4, 2)
        assert not set(split.train) & set(split.test)
        assert tuple(range(n, 0, -1)) in split.test


def test_leakage_detector_raises():
    with pytest.raises(ValueError):
        assert_no_leakage([(1, 2, 3)], [(1, 2, 3)])


def test_feature_names_have_no_target_derived_columns():
    check_feature_names(ACTION_FEATURES)
    check_feature_names(STATE_FEATURES)
    with pytest.raises(ValueError):
        check_feature_names(["card", "equilibrium_strategy"])
    assert "score_diff" not in " ".join(ACTION_FEATURES + STATE_FEATURES)


def test_features_depend_only_on_current_public_state():
    g = Goofspiel(4)
    s = g.step(g.initial_state(), 4, 1)
    other = g.step(g.initial_state(), 4, 1)
    _, f1 = action_features(g, s.hand1, s.hand2, 1)
    _, f2 = action_features(g, other.hand1, other.hand2, 1)
    assert np.array_equal(f1, f2)
    assert np.array_equal(state_features(g, s.hand1, s.hand2), state_features(g, other.hand1, other.hand2))


def test_training_is_reproducible():
    a = train_bundle(((3, 3),), 2, log=lambda s: None)
    b = train_bundle(((3, 3),), 2, log=lambda s: None)
    g = Goofspiel(3)
    _, f = action_features(g, 7, 7, 1)
    assert np.allclose(a.predict_actions(f), b.predict_actions(f))
    assert a.train_instances == b.train_instances


def test_search_is_reproducible():
    g = game_for((2, 4, 1, 3))
    r1 = SMAB(g, ordering=RandomOrdering(5)).solve()
    r2 = SMAB(g, ordering=RandomOrdering(5)).solve()
    assert r1.value == r2.value
    assert r1.stats.visited_states == r2.stats.visited_states
    assert r1.stats.entries_evaluated == r2.stats.entries_evaluated


def test_smab_prunes_entries_compared_with_full_matrices():
    g = Goofspiel(5)
    st = SMAB(g).solve().stats
    assert st.entries_evaluated < st.entries_total
