from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


def popcount(mask: int) -> int:
    return mask.bit_count()


def mask_to_cards(mask: int) -> tuple[int, ...]:
    cards = []
    card = 1
    while mask:
        if mask & 1:
            cards.append(card)
        mask >>= 1
        card += 1
    return tuple(cards)


def cards_to_mask(cards: Iterable[int]) -> int:
    mask = 0
    for card in cards:
        mask |= 1 << (card - 1)
    return mask


@dataclass(frozen=True, slots=True)
class GoofspielState:
    n: int
    hand1: int
    hand2: int
    round_index: int
    score_diff: int = 0

    @property
    def rounds_remaining(self) -> int:
        return self.n - self.round_index

    def hand_cards(self, player: int) -> tuple[int, ...]:
        return mask_to_cards(self.hand1 if player == 1 else self.hand2)

    def relative_key(self) -> tuple[int, int, int]:
        return (self.hand1, self.hand2, self.round_index)

    def full_key(self) -> tuple[int, int, int, int]:
        return (self.hand1, self.hand2, self.round_index, self.score_diff)
