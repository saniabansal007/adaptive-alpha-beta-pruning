import pytest

from goofspiel.game import Goofspiel
from goofspiel.state import cards_to_mask, mask_to_cards


def test_initial_state_and_prize_order():
    g = Goofspiel(4)
    s = g.initial_state()
    assert g.prize_order == (4, 3, 2, 1)
    assert s.hand_cards(1) == (1, 2, 3, 4)
    assert s.hand_cards(2) == (1, 2, 3, 4)
    assert s.round_index == 0 and s.score_diff == 0
    assert g.prize(s) == 4


def test_higher_card_wins_prize():
    g = Goofspiel(3)
    s = g.step(g.initial_state(), 3, 1)
    assert s.score_diff == 3
    s = g.step(s, 1, 3)
    assert s.score_diff == 3 - 2


def test_tie_discards_prize():
    g = Goofspiel(3)
    s = g.step(g.initial_state(), 2, 2)
    assert s.score_diff == 0
    assert s.hand_cards(1) == (1, 3) and s.hand_cards(2) == (1, 3)


def test_cards_removed_from_both_hands():
    g = Goofspiel(4)
    s = g.step(g.initial_state(), 4, 1)
    assert s.hand_cards(1) == (1, 2, 3)
    assert s.hand_cards(2) == (2, 3, 4)


def test_legal_actions_and_terminal():
    g = Goofspiel(2)
    s = g.initial_state()
    assert g.legal_actions(s, 1) == (1, 2)
    s = g.step(s, 1, 2)
    s = g.step(s, 2, 1)
    assert g.is_terminal(s)
    assert g.legal_actions(s, 1) == ()
    assert g.utility(s) == -1


def test_terminal_utility_is_total_prize_difference():
    g = Goofspiel(3)
    s = g.initial_state()
    s = g.step(s, 3, 2)
    s = g.step(s, 1, 3)
    s = g.step(s, 2, 1)
    assert g.utility(s) == 3 - 2 + 1


def test_utility_requires_terminal():
    g = Goofspiel(3)
    with pytest.raises(ValueError):
        g.utility(g.initial_state())


def test_illegal_card_rejected():
    g = Goofspiel(3)
    s = g.step(g.initial_state(), 1, 1)
    with pytest.raises(ValueError):
        g.step(s, 1, 2)
    with pytest.raises(ValueError):
        g.step(s, 2, 1)


def test_invalid_prize_order_rejected():
    with pytest.raises(ValueError):
        Goofspiel(3, (1, 1, 2))


def test_zero_sum_symmetry_of_deltas():
    g = Goofspiel(4)
    s = g.initial_state()
    for a in range(1, 5):
        for b in range(1, 5):
            assert g.round_delta(s, a, b) == -g.round_delta(s, b, a)


def test_mask_roundtrip():
    assert mask_to_cards(cards_to_mask([1, 3, 5])) == (1, 3, 5)


def test_remaining_prize_sum():
    g = Goofspiel(4, (2, 4, 1, 3))
    s = g.initial_state()
    assert g.remaining_prize_sum(s) == 10
    s = g.step(s, 1, 1)
    assert g.remaining_prize_sum(s) == 8
