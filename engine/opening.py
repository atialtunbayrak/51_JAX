"""One-shot opening search: an opening is a single action that lays a complete set of melds.

  * `normal_opening_options(hand, barrier, forced_card)`: disjoint melds that clear the barrier
    (or finish the hand) and leave at least one card; with `forced_card` (a taken discard)
    every option uses it.
  * `pairs_opening_options(hand, forced_card)`: a double's opening (>= 5 pairs, or >= 4 pairs
    plus one meld).

Both are bounded searches that return a strongest-first subset.
"""

from __future__ import annotations

from collections import Counter

from .cards import Card
from .meld import Meld, Pair, enumerate_melds

NODE_CAP = 40_000    # DFS node budget (keeps legal_actions fast on rich hands)
RESULT_CAP = 40      # distinct openings returned


def _fits(avail: Counter, cards: Counter) -> bool:
    return all(avail[k] >= v for k, v in cards.items())


def _take(avail: Counter, cards: Counter, sign: int) -> None:
    for k, v in cards.items():
        avail[k] += sign * v


def _meld_sig(m: Meld):
    return (m.kind, m.value(), tuple(sorted(c.index for c in m.cards)))


# --------------------------------------------------------------------------- #
# normal openings
# --------------------------------------------------------------------------- #
def normal_opening_options(hand: Counter, barrier: int,
                           forced_card: Card | None = None) -> list[list[Meld]]:
    melds = enumerate_melds(hand)
    melds.sort(key=lambda m: (-m.value(), -m.size))   # try strong melds first
    meld_cards = [Counter(m.cards) for m in melds]
    hand_size = sum(hand.values())

    results: list[tuple[list[Meld], int, int]] = []
    seen: set = set()
    nodes = [0]

    def record(chosen, points, cards):
        remaining = hand_size - cards
        if not chosen or remaining < 1:
            return
        if forced_card is not None and not any(forced_card in m.cards for m in chosen):
            return
        if not (points >= barrier or remaining == 1):
            return
        key = frozenset(Counter(_meld_sig(m) for m in chosen).items())
        if key not in seen:
            seen.add(key)
            results.append((list(chosen), points, cards))

    def dfs(i, avail, chosen, points, cards):
        nodes[0] += 1
        if nodes[0] > NODE_CAP or len(results) >= RESULT_CAP:
            return
        record(chosen, points, cards)
        if i >= len(melds):
            return
        c = meld_cards[i]
        if _fits(avail, c):                     # try "include" first -> strong options early
            _take(avail, c, -1)
            chosen.append(melds[i])
            dfs(i + 1, avail, chosen, points + melds[i].value(), cards + melds[i].size)
            chosen.pop()
            _take(avail, c, +1)
        dfs(i + 1, avail, chosen, points, cards)

    dfs(0, hand.copy(), [], 0, 0)
    results.sort(key=lambda r: (-r[1], -r[2]))
    return [r[0] for r in results]


# --------------------------------------------------------------------------- #
# pairs (double) openings
# --------------------------------------------------------------------------- #
def pairs_opening_options(hand: Counter,
                          forced_card: Card | None = None
                          ) -> list[tuple[list[Pair], Meld | None]]:
    joker = Card.make_joker()
    n_jokers = hand.get(joker, 0)

    # candidate pairs: two copies of a kind, or one copy + a joker substitute
    pair_items: list[tuple[Pair, Counter]] = []
    for k, cnt in hand.items():
        if k.joker:
            continue
        if cnt >= 2:
            pair_items.append((Pair(k, False), Counter([k, k])))
        if cnt >= 1 and n_jokers >= 1:
            pair_items.append((Pair(k, True), Counter([k, joker])))

    meld_items: list[tuple[Meld, Counter]] = [
        (m, Counter(m.cards)) for m in enumerate_melds(hand) if m.size in (3, 4)
    ]

    hand_size = sum(hand.values())
    results: list[tuple[list[Pair], Meld | None]] = []
    seen: set = set()
    nodes = [0]

    def forced_ok(pairs, meld):
        if forced_card is None:
            return True
        if any(forced_card in pr.cards for pr in pairs):
            return True
        return meld is not None and forced_card in meld.cards

    def record(pairs, meld, used):
        remaining = hand_size - used
        if remaining < 1:
            return
        n_pairs, n_meld = len(pairs), (1 if meld else 0)
        shape = (n_pairs >= 5 and n_meld == 0) or (n_pairs >= 4 and n_meld == 1)
        if not shape or not forced_ok(pairs, meld):
            return
        key = (frozenset(Counter((p.card.index, p.with_joker) for p in pairs).items()),
               _meld_sig(meld) if meld else None)
        if key not in seen:
            seen.add(key)
            results.append((list(pairs), meld))

    def dfs_pairs(i, avail, pairs, used):
        nodes[0] += 1
        if nodes[0] > NODE_CAP or len(results) >= RESULT_CAP:
            return
        record(pairs, None, used)
        _dfs_meld(avail, pairs, used)           # try closing with one 3-4 meld
        if i >= len(pair_items):
            return
        pr, cards = pair_items[i]
        if _fits(avail, cards):
            _take(avail, cards, -1)
            pairs.append(pr)
            dfs_pairs(i + 1, avail, pairs, used + 2)
            pairs.pop()
            _take(avail, cards, +1)
        dfs_pairs(i + 1, avail, pairs, used)

    def _dfs_meld(avail, pairs, used):
        if len(pairs) < 4:
            return
        for m, cards in meld_items:
            if _fits(avail, cards):
                record(pairs, m, used + m.size)

    dfs_pairs(0, hand.copy(), [], 0)
    results.sort(key=lambda r: (-(len(r[0]) * 2 + (r[1].size if r[1] else 0))))
    return results
