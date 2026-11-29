"""Game state (plain mutable dataclasses) and the public view of it.

Nothing here knows the rules (game.py does); keeping the state plain makes it easy to clone and
to send to the web GUI.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field

from .cards import Card
from .meld import Meld, Pair
from .rng import SplitMix64


# --------------------------------------------------------------------------- #
# multiset helpers (hands are multisets over the doubled deck)
# --------------------------------------------------------------------------- #
def hand_remove(hand: list[Card], card: Card) -> None:
    """Remove one copy of `card` from a hand list (raises if absent)."""
    hand.remove(card)


def hand_remove_many(hand: list[Card], cards: list[Card]) -> None:
    for c in cards:
        hand.remove(c)


def hand_contains_all(hand: list[Card], cards: list[Card]) -> bool:
    need = Counter(cards)
    have = Counter(hand)
    return all(have.get(c, 0) >= n for c, n in need.items())


def as_counter(cards: list[Card]) -> Counter:
    return Counter(cards)


# --------------------------------------------------------------------------- #
# PlayerState
# --------------------------------------------------------------------------- #
@dataclass
class PlayerState:
    hand: list[Card] = field(default_factory=list)
    opened: bool = False
    is_double: bool = False
    melds: list[Meld] = field(default_factory=list)
    pairs: list[Pair] = field(default_factory=list)
    known: Counter = field(default_factory=Counter)  # publicly-known hand cards
    score: int = 0

    def sort_hand(self) -> None:
        self.hand.sort()

    def hand_penalty(self) -> int:
        return sum(c.penalty_value() for c in self.hand)

    def known_list(self) -> list[Card]:
        out: list[Card] = []
        for card, n in self.known.items():
            out.extend([card] * n)
        return out


# --------------------------------------------------------------------------- #
# GameState
# --------------------------------------------------------------------------- #
@dataclass
class GameState:
    # configuration
    num_players: int = 4
    dealer: int = 0
    hand_number: int = 0
    seed: int = 0

    players: list[PlayerState] = field(default_factory=list)

    # shared zones
    stock: list[Card] = field(default_factory=list)      # draw from the END; [0] = gosterge/bottom
    discard: list[Card] = field(default_factory=list)
    discard_by: list[int] = field(default_factory=list)  # seat that discarded each card

    gosterge: Card | None = None
    gosterge_available: bool = True
    gosterge_joker: int | None = None                     # the gosterge came up a joker and went to this seat
    gosterge_revealed: set = field(default_factory=set)   # seats that revealed they hold the indicator
    drew_stock_ever: set = field(default_factory=set)     # seats that drew from the stock this hand
    starter: int = 0
    starter_public_card: Card | None = None

    # flow
    to_act: int = 0
    phase: str = "table"          # "draw" | "table"
    double_declared: bool = False
    barrier: int = 51

    # tur (x8) mechanic
    tur_declared: bool = False
    tur_player: int | None = None
    tur_waits: set = field(default_factory=set)            # naturals that free the tur joker

    # in-turn working state
    opened_this_turn: bool = False
    took_discard: bool = False
    taken_card: Card | None = None
    placed_this_turn: bool = False
    laid_off_this_turn: bool = False     # a double lays off once per turn (swaps / jokers count); no elden then
    fresh_melds: set = field(default_factory=set)   # (seat, meld index) laid this turn: no lay-offs onto them
    fresh_pairs: set = field(default_factory=set)   # (seat, pair index) laid this turn
    gosterge_swapped_by: int | None = None          # who swapped the gösterge (its slot now holds stock[0])
    drew_stock_this_turn: bool = False
    received_card: Card | None = None   # the card drawn / taken this turn (a frozen tur hand throws it back)

    # objection / discard contest
    contest_stage: int = 0        # 0 none | 1 discarder decides | 2 taker decides
    contest_taker: int | None = None
    contest_discarder: int | None = None
    last_discarder: int | None = None
    # a discard that may not be taken while it sits on top (the tur joker)
    locked_discard_index: int | None = None

    # termination
    over: bool = False
    finisher: int | None = None
    finish_type: str | None = None   # "normal" | "elden" | "elden_joker" | "tur"

    # bookkeeping
    rng: SplitMix64 | None = None
    log: list[str] = field(default_factory=list)
    action_history: list[dict] = field(default_factory=list)
    # real deals always conserve 106 cards; hand-constructed unit-test states
    # may use a subset, so the check can be disabled.
    enforce_invariant: bool = True

    # ---- derived helpers ----------------------------------------------------
    @property
    def top_discard(self) -> Card | None:
        return self.discard[-1] if self.discard else None

    @property
    def top_discard_locked(self) -> bool:
        """True when the current top discard may not be taken (the tur joker)."""
        return (self.locked_discard_index is not None
                and self.locked_discard_index == len(self.discard) - 1)

    def actor(self) -> int:
        """Whose decision the engine currently awaits (handles the contest)."""
        if self.contest_stage == 1:
            return self.contest_discarder
        if self.contest_stage == 2:
            return self.contest_taker
        return self.to_act

    def available_cards(self, seat: int) -> list[Card]:
        """Hand cards available to a seat (kept for API symmetry; no staging)."""
        return list(self.players[seat].hand)

    def all_table_melds(self) -> list[tuple[int, int, Meld]]:
        """(player, meld_index, meld) over every meld on the table."""
        out = []
        for pi, p in enumerate(self.players):
            for mi, m in enumerate(p.melds):
                out.append((pi, mi, m))
        return out

    def total_cards(self) -> int:
        """The 106-card conservation invariant."""
        total = len(self.stock) + len(self.discard)
        for p in self.players:
            total += len(p.hand)
            for m in p.melds:
                total += len(m.cards)
            for pr in p.pairs:
                total += 2
        return total

    def check_invariant(self) -> None:
        if not self.enforce_invariant:
            return
        assert self.total_cards() == 106, (
            f"card conservation broken: {self.total_cards()} != 106"
        )

    def clone(self) -> "GameState":
        return copy.deepcopy(self)

    # ---- serialization for the web GUI --------------------------------------
    def to_dict(self, reveal_all: bool = True) -> dict:
        return {
            "num_players": self.num_players,
            "dealer": self.dealer,
            "hand_number": self.hand_number,
            "to_act": self.to_act,
            "actor": self.actor(),
            "phase": self.phase,
            "barrier": self.barrier,
            "double_declared": self.double_declared,
            "tur_declared": self.tur_declared,
            "tur_waits": sorted(c.index for c in self.tur_waits),
            "tur_player": self.tur_player,
            "stock_size": len(self.stock),
            "gosterge": self.gosterge.to_dict() if self.gosterge else None,
            "gosterge_available": self.gosterge_available,
            "gosterge_joker": self.gosterge_joker,
            "gosterge_swapped_by": self.gosterge_swapped_by,
            "gosterge_slot": (self.stock[0].to_dict() if self.stock and self.gosterge_swapped_by is not None
                              else None),
            "gosterge_revealed": sorted(self.gosterge_revealed),
            "starter": self.starter,
            "starter_public_card": (
                self.starter_public_card.to_dict() if self.starter_public_card else None
            ),
            "discard_top": self.top_discard.to_dict() if self.top_discard else None,
            "discard_top_locked": self.top_discard_locked,
            "discard_size": len(self.discard),
            "discard": [c.to_dict() for c in self.discard],
            "discard_by": list(self.discard_by),
            "contest_stage": self.contest_stage,
            "contest_taker": self.contest_taker,
            "contest_discarder": self.contest_discarder,
            "last_discarder": self.last_discarder,
            "took_discard": self.took_discard,
            "taken_card": self.taken_card.to_dict() if self.taken_card else None,
            "received_card": self.received_card.to_dict() if self.received_card else None,
            "over": self.over,
            "finisher": self.finisher,
            "finish_type": self.finish_type,
            "players": [
                {
                    "seat": i,
                    "opened": p.opened,
                    "is_double": p.is_double,
                    "score": p.score,
                    "hand_size": len(p.hand),
                    "hand_penalty": p.hand_penalty(),
                    # all-hands-visible debug GUI: reveal everyone's hand
                    "hand": [c.to_dict() for c in sorted(p.hand)] if reveal_all else None,
                    "known": [c.to_dict() for c in sorted(p.known_list())],
                    "melds": [m.to_dict() for m in p.melds],
                    "pairs": [pr.to_dict() for pr in p.pairs],
                }
                for i, p in enumerate(self.players)
            ],
            "log": list(self.log),
        }
