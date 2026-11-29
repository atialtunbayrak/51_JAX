"""Melds, pairs, their point values, enumeration and lay-offs.

A run is stored over contiguous values `start .. start+len-1`, each in 1..14: value 1 is a low
ace (1 point), 14 a high ace (11 points), 11 to 13 are J/Q/K (10 points), 2 to 10 face value.
A run holds both aces only as the full A-2-...-K-A run; K-A-2 wrap-around is not allowed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

from .cards import Card, rank_point_value


# --------------------------------------------------------------------------- #
# value <-> rank helpers for runs
# --------------------------------------------------------------------------- #
def value_to_rank(value: int) -> int:
    """Map a run cell *value* (1..14) to a concrete card rank (1..13).

    value 1 and value 14 both denote an Ace (rank 1); 2..13 map to themselves.
    """
    if value == 14:
        return 1  # Ace high
    return value


def run_cell_points(value: int) -> int:
    """Points contributed by a single run cell value."""
    if value == 1:
        return 1          # Ace low
    if value == 14:
        return 11         # Ace high
    if value >= 11:       # 11,12,13 -> J,Q,K
        return 10
    return value          # 2..10 face value


# --------------------------------------------------------------------------- #
# Meld
# --------------------------------------------------------------------------- #
@dataclass
class Meld:
    """A complete meld on the table or staged in hand.

    `cards` is the exact multiset of *physical* cards this meld consumes
    (naturals + any jokers), used for hand accounting and the 106-card invariant.
    The structural fields drive value computation and lay-off legality.
    """

    kind: str                       # "run" or "set"
    cards: list[Card]               # physical cards consumed (naturals + jokers)

    # run fields
    suit: int | None = None
    start: int | None = None        # first cell value
    length: int | None = None       # number of cells
    joker_values: tuple[int, ...] = ()  # cell values filled by jokers

    # set fields
    rank: int | None = None
    suits: tuple[int, ...] = ()     # natural suits present
    num_jokers: int = 0

    # ---- derived ------------------------------------------------------------
    @property
    def end(self) -> int:
        return self.start + self.length - 1

    @property
    def size(self) -> int:
        return len(self.cards)

    def value(self) -> int:
        """Point value of the meld."""
        if self.kind == "run":
            return sum(run_cell_points(v) for v in range(self.start, self.end + 1))
        # set
        return (len(self.suits) + self.num_jokers) * rank_point_value(self.rank)

    # ---- display ------------------------------------------------------------
    def ordered(self) -> list:
        """Display order: a run left to right in increasing value, each joker in the cell it
        stands for (an ace after a king sits rightmost); a set in suit order, jokers last.
        Returns [(card, stands_for_label or None)]."""
        if self.kind != "run":
            return [(c, None) for c in sorted(self.cards)]
        jv = list(self.joker_values)
        out = []
        for v in range(self.start, self.end + 1):
            nat = Card.ranked(self.suit, 1 if v == 14 else v)
            if v in jv:
                jv.remove(v)
                out.append((Card.make_joker(), nat.label))
            else:
                out.append((nat, None))
        return out

    def describe(self) -> str:
        return " ".join(c.label if a is None else f"JK({a})" for c, a in self.ordered())

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "value": self.value(),
            "cards": [{**c.to_dict(), **({"as": a} if a else {})} for c, a in self.ordered()],
        }


# --------------------------------------------------------------------------- #
# Pair (cift) - double subgame
# --------------------------------------------------------------------------- #
@dataclass
class Pair:
    """Two identical cards, or one card + a joker substitute. Cannot be laid off."""

    card: Card              # the natural card defining the pair
    with_joker: bool = False

    @property
    def cards(self) -> list[Card]:
        if self.with_joker:
            return [self.card, Card.make_joker()]
        return [self.card, self.card]

    def to_dict(self) -> dict:
        return {"cards": [c.to_dict() for c in self.cards], "with_joker": self.with_joker}


# --------------------------------------------------------------------------- #
# Meld enumeration
# --------------------------------------------------------------------------- #
def enumerate_melds(available: Counter) -> list[Meld]:
    """Every complete valid meld (len >= 3) formable from `available` (a multiset).

    Jokers are only ever placed to fill *missing* naturals - never wasted on a
    card already present.
    """
    jokers = available.get(Card.make_joker(), 0)
    melds: list[Meld] = []

    # ---- runs ----
    for suit in range(4):
        for start in range(1, 13):              # start 1..12
            for length in range(3, 15):         # length 3..14 (the full A-2-..-K-A run is 14)
                end = start + length - 1
                if end > 14:
                    break
                window = list(range(start, end + 1))
                missing = [v for v in window
                           if available.get(Card.ranked(suit, value_to_rank(v)), 0) == 0]
                if start == 1 and end == 14 and 14 not in missing:
                    # cells 1 and 14 are the same card (the ace): the full A..A run needs
                    # both aces, or one ace + a joker on the high-ace cell
                    if available.get(Card.ranked(suit, 1), 0) < 2:
                        missing.append(14)
                if len(missing) <= 2 and jokers >= len(missing):
                    naturals = [Card.ranked(suit, value_to_rank(v))
                                for v in window if v not in missing]
                    cards = naturals + [Card.make_joker() for _ in missing]
                    melds.append(Meld(
                        kind="run", cards=cards, suit=suit, start=start,
                        length=length, joker_values=tuple(missing),
                    ))

    # ---- sets ----
    for rank in range(1, 14):
        suits_present = [s for s in range(4)
                         if available.get(Card.ranked(s, rank), 0) > 0]
        for s_count in range(1, len(suits_present) + 1):
            for combo in combinations(suits_present, s_count):
                for j in range(0, min(2, jokers) + 1):
                    if 3 <= s_count + j <= 4:
                        cards = [Card.ranked(s, rank) for s in combo]
                        cards += [Card.make_joker() for _ in range(j)]
                        melds.append(Meld(
                            kind="set", cards=cards, rank=rank,
                            suits=tuple(combo), num_jokers=j,
                        ))

    # strongest first (helps the GUI present useful melds near the top)
    melds.sort(key=lambda m: (-m.value(), -m.size))
    return melds


# --------------------------------------------------------------------------- #
# Lay-offs (isleme)
# --------------------------------------------------------------------------- #
def swap_joker(meld: Meld, card: Card) -> Meld | None:
    """The meld after natural `card` replaces one of its jokers (the joker goes to the player's
    hand), else None: a run's joker cell, or the one missing suit of a
    4-card set that holds a joker. (A 3-card set never gives its joker back.)"""
    if card.joker:
        return None
    if meld.kind == "run":
        if card.suit != meld.suit:
            return None
        vals = [v for v in meld.joker_values if value_to_rank(v) == card.rank]
        if not vals:
            return None
        v = max(vals)
        jv = tuple(x for x in meld.joker_values if x != v) if meld.joker_values.count(v) == 1 else \
            tuple(sorted(meld.joker_values))[:-1]
        nat = [c for c in meld.cards if not c.joker] + [card]
        return Meld(kind="run", cards=nat + [Card.make_joker()] * len(jv), suit=meld.suit,
                    start=meld.start, length=meld.length, joker_values=jv)
    if card.rank != meld.rank or card.suit in meld.suits:
        return None
    if len(meld.suits) + meld.num_jokers != 4 or meld.num_jokers < 1:
        return None
    suits = tuple(sorted(meld.suits + (card.suit,)))
    nj = meld.num_jokers - 1
    return Meld(kind="set", cards=[Card.ranked(s, meld.rank) for s in suits] + [Card.make_joker()] * nj,
                rank=meld.rank, suits=suits, num_jokers=nj)


def joker_layoffs(meld: Meld) -> list:
    """Where a joker may be laid off onto `meld`: [low end, high end] for a run, [triplet -> quad]
    for a 3-card set (None where impossible). Never onto a joker."""
    if meld.kind == "run":
        if len(meld.joker_values) >= 2:
            return [None, None]
        out = []
        for lo in (True, False):
            v = meld.start - 1 if lo else meld.end + 1
            if not 1 <= v <= 14:
                out.append(None)
                continue
            jv = tuple(sorted(meld.joker_values + (v,)))
            out.append(Meld(kind="run", cards=meld.cards + [Card.make_joker()], suit=meld.suit,
                            start=meld.start - 1 if lo else meld.start, length=meld.length + 1,
                            joker_values=jv))
        return out
    if len(meld.suits) + meld.num_jokers == 3 and meld.num_jokers < 2:
        return [Meld(kind="set", cards=meld.cards + [Card.make_joker()], rank=meld.rank,
                     suits=meld.suits, num_jokers=meld.num_jokers + 1)]
    return [None]


def layoff_onto(meld: Meld, card: Card) -> Meld | None:
    """Return a *new* extended meld if natural `card` legally lays off onto `meld`, else None.
    (Jokers: see `joker_layoffs`; swapping a joker out: see `swap_joker`.)
    """
    if card.joker:
        return None
    if meld.kind == "run":
        return _layoff_run(meld, card)
    return _layoff_set(meld, card)


def _layoff_run(meld: Meld, card: Card) -> Meld | None:
    if card.suit != meld.suit:
        return None

    # extend below (a run may reach both aces only as the full A-2-..-K-A run; K-A-2 can't
    # happen -- runs are contiguous over values 1..14)
    low = meld.start - 1
    if low >= 1:
        if card == Card.ranked(meld.suit, value_to_rank(low)):
            return Meld(
                kind="run", cards=meld.cards + [card], suit=meld.suit,
                start=low, length=meld.length + 1, joker_values=meld.joker_values,
            )

    # extend above
    high = meld.end + 1
    if high <= 14:
        if card == Card.ranked(meld.suit, value_to_rank(high)):
            return Meld(
                kind="run", cards=meld.cards + [card], suit=meld.suit,
                start=meld.start, length=meld.length + 1, joker_values=meld.joker_values,
            )

    return None


def _layoff_set(meld: Meld, card: Card) -> Meld | None:
    if card.rank != meld.rank:
        return None
    if card.suit in meld.suits:
        return None
    if len(meld.suits) + meld.num_jokers >= 4:   # a set is full at 4
        return None
    return Meld(
        kind="set", cards=meld.cards + [card], rank=meld.rank,
        suits=tuple(sorted(meld.suits + (card.suit,))), num_jokers=meld.num_jokers,
    )
