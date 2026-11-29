"""Exact hand decomposition for tur.

* `decompose(cards, double)`: cover the cards exactly with melds (normal) or pairs plus at most
  one 3 to 4 card meld (double); None if impossible.
* `tur_complete(hand, double)`: the hand is complete with the spare joker left over.
* `tur_waits(hand, double)`: after declaring, every natural card that would let the whole hand
  go down without the joker, which is then the last discard.
"""

from __future__ import annotations

from collections import Counter

from .cards import Card
from .meld import Meld, Pair, enumerate_melds

JOKER = Card.make_joker()


def _naturals(cards: Counter) -> list[Card]:
    return sorted(c for c, n in cards.items() if n > 0 and not c.joker)


def _sub(cards: Counter, used) -> Counter:
    out = Counter(cards)
    for c in used:
        out[c] -= 1
    return +out


def decompose(cards: Counter, double: bool, meld_budget: int | None = None) -> list | None:
    """Exact cover of `cards`. Returns a list of Meld / Pair objects, or None."""
    cards = +Counter(cards)
    if meld_budget is None:
        meld_budget = 1 if double else 99
    nat = _naturals(cards)
    if not nat:
        return [] if cards[JOKER] == 0 else None
    k = nat[0]
    if double:
        if cards[k] >= 2:
            rest = decompose(_sub(cards, [k, k]), double, meld_budget)
            if rest is not None:
                return [Pair(k)] + rest
        if cards[JOKER] >= 1:
            rest = decompose(_sub(cards, [k, JOKER]), double, meld_budget)
            if rest is not None:
                return [Pair(k, with_joker=True)] + rest
    if meld_budget > 0:
        for m in enumerate_melds(cards):
            if k not in m.cards or (double and m.size > 4):
                continue
            rest = decompose(_sub(cards, m.cards), double, meld_budget - 1)
            if rest is not None:
                return [m] + rest
    return None


def tur_complete(hand: Counter, double: bool) -> list | None:
    """Decomposition of the hand minus the spare joker (needs both jokers in hand)."""
    hand = +Counter(hand)
    if hand[JOKER] < 2:
        return None
    return decompose(_sub(hand, [JOKER]), double)


def tur_waits(hand: Counter, double: bool) -> set[Card]:
    """Naturals that free the joker of a declared tur hand (naturals + one joker)."""
    nat = Counter({c: n for c, n in Counter(hand).items() if not c.joker})
    waits = set()
    for i in range(52):
        c = Card.from_index(i)
        if nat[c] >= 2:
            continue
        if decompose(nat + Counter({c: 1}), double) is not None:
            waits.add(c)
    return waits
