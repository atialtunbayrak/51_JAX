"""Cards, suits, ranks, the 106-card deck and point values.

The deck is two 52-card decks plus 2 jokers, so every card exists twice and card collections
are multisets. Two identical cards form a pair (see meld.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Suit(IntEnum):
    """Suits in canonical order."""

    SPADES = 0    # Maca
    HEARTS = 1    # Kupa
    DIAMONDS = 2  # Karo
    CLUBS = 3     # Sinek

    @property
    def symbol(self) -> str:
        return {0: "♠", 1: "♥", 2: "♦", 3: "♣"}[int(self)]

    @property
    def is_red(self) -> bool:
        return self in (Suit.HEARTS, Suit.DIAMONDS)


class Rank(IntEnum):
    """Ranks. value() == A=1 .. K=13."""

    ACE = 1
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13


RANK_LABEL = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
}

NUM_KINDS = 53        # 52 ranked kinds + 1 joker kind
JOKER_INDEX = 52


@dataclass(frozen=True)
class Card:
    """One *kind* of card. Either a ranked (suit, rank) card, or a joker.

    Equality/hash are by kind, so identical cards compare equal - exactly what we
    want for multiset reasoning over the doubled deck.
    """

    suit: int | None = None
    rank: int | None = None
    joker: bool = False

    # ---- constructors -------------------------------------------------------
    @classmethod
    def ranked(cls, suit: int, rank: int) -> "Card":
        return cls(int(suit), int(rank), False)

    @classmethod
    def make_joker(cls) -> "Card":
        return cls(None, None, True)

    @classmethod
    def from_index(cls, index: int) -> "Card":
        """Inverse of `.index` - rebuild a card kind from its canonical index."""
        if index == JOKER_INDEX:
            return cls.make_joker()
        return cls.ranked(index // 13, index % 13 + 1)

    # ---- canonical index --------------------------------
    @property
    def index(self) -> int:
        if self.joker:
            return JOKER_INDEX
        return self.suit * 13 + (self.rank - 1)

    # ---- point values -------------------------------------------------------
    def value(self) -> int:
        """Rank value A=1 .. K=13. Jokers have no intrinsic rank value."""
        if self.joker:
            raise ValueError("joker has no rank value")
        return self.rank

    def penalty_value(self) -> int:
        """Value of a card *caught in hand* at scoring.

        Joker = 25, Ace = 11, J/Q/K = 10, else face value.
        """
        if self.joker:
            return 25
        if self.rank == 1:      # Ace
            return 11
        if self.rank >= 11:     # J, Q, K
            return 10
        return self.rank

    # ---- ordering / display -------------------------------------------------
    def __lt__(self, other: "Card") -> bool:
        return self.index < other.index

    @property
    def label(self) -> str:
        if self.joker:
            return "JK"
        return f"{Suit(self.suit).symbol}{RANK_LABEL[self.rank]}"

    def __str__(self) -> str:
        return self.label

    def __repr__(self) -> str:
        return f"Card({self.label})"

    # ---- serialization (for the web GUI) -----------------------------------
    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "joker": self.joker,
            "suit": self.suit,
            "rank": self.rank,
            "label": self.label,
            "symbol": "" if self.joker else Suit(self.suit).symbol,
            "rank_label": "JK" if self.joker else RANK_LABEL[self.rank],
            "red": False if self.joker else Suit(self.suit).is_red,
            "penalty": self.penalty_value(),
        }


def rank_point_value(rank: int) -> int:
    """Point value of a rank used inside a *set* and for high-Ace runs.

    Ace = 11, J/Q/K = 10, else face value. (Low-Ace runs count Ace as 1 - that
    is handled by the run-cell convention in meld.py, not here.)
    """
    if rank == 1:
        return 11
    if rank >= 11:
        return 10
    return rank


def build_full_deck() -> list[Card]:
    """The 106-card deck in fixed pre-shuffle order."""
    deck: list[Card] = []
    for _ in range(2):
        for suit in (Suit.SPADES, Suit.HEARTS, Suit.DIAMONDS, Suit.CLUBS):
            for rank in range(1, 14):
                deck.append(Card.ranked(int(suit), rank))
        deck.append(Card.make_joker())
    assert len(deck) == 106
    return deck
