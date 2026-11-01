from __future__ import annotations

from typing import Sequence

from goofspiel.state import GoofspielState, mask_to_cards


class Goofspiel:
    def __init__(self, n: int, prize_order: Sequence[int] | None = None) -> None:
        if not 1 <= n <= 12:
            raise ValueError("n must be between 1 and 12")
        order = tuple(range(n, 0, -1)) if prize_order is None else tuple(prize_order)
        if sorted(order) != list(range(1, n + 1)):
            raise ValueError("prize_order must be a permutation of 1..n")
        self.n = n
        self.prize_order = order
        self.full_mask = (1 << n) - 1
        self._suffix = [sum(order[r:]) for r in range(n + 1)]

    def initial_state(self) -> GoofspielState:
        return GoofspielState(self.n, self.full_mask, self.full_mask, 0, 0)

    def is_terminal(self, state: GoofspielState) -> bool:
        return state.round_index >= self.n

    def prize(self, state: GoofspielState) -> int:
        if self.is_terminal(state):
            raise ValueError("terminal state has no prize")
        return self.prize_order[state.round_index]

    def legal_actions(self, state: GoofspielState, player: int) -> tuple[int, ...]:
        if self.is_terminal(state):
            return ()
        return mask_to_cards(state.hand1 if player == 1 else state.hand2)

    def round_delta(self, state: GoofspielState, card1: int, card2: int) -> int:
        prize = self.prize_order[state.round_index]
        if card1 > card2:
            return prize
        if card1 < card2:
            return -prize
        return 0

    def step(self, state: GoofspielState, card1: int, card2: int) -> GoofspielState:
        if self.is_terminal(state):
            raise ValueError("cannot step from a terminal state")
        bit1 = 1 << (card1 - 1)
        bit2 = 1 << (card2 - 1)
        if not state.hand1 & bit1:
            raise ValueError(f"card {card1} not in player 1 hand")
        if not state.hand2 & bit2:
            raise ValueError(f"card {card2} not in player 2 hand")
        delta = self.round_delta(state, card1, card2)
        return GoofspielState(
            state.n,
            state.hand1 & ~bit1,
            state.hand2 & ~bit2,
            state.round_index + 1,
            state.score_diff + delta,
        )

    def utility(self, state: GoofspielState) -> int:
        if not self.is_terminal(state):
            raise ValueError("utility is defined only at terminal states")
        return state.score_diff

    def remaining_prize_sum(self, state: GoofspielState) -> int:
        return self._suffix[state.round_index]
