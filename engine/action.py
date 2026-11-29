"""The atomic actions of the plain-Python engine.

A turn is a short sequence of small actions. The engine lists the legal ones, an agent or the
GUI picks one, it is applied and the list is regenerated until the turn ends. Each action is a
frozen dataclass with `kind` (a stable id), `label()` and `to_dict()`; `action_from_dict()`
rebuilds one from JSON.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cards import Card


@dataclass(frozen=True)
class Action:
    kind: str = "action"

    def label(self) -> str:
        return self.kind

    def to_dict(self) -> dict:
        return {"kind": self.kind}


# --------------------------------------------------------------------------- #
# Draw phase
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DrawStock(Action):
    kind: str = "draw_stock"

    def label(self) -> str:
        return "Draw from stock"


@dataclass(frozen=True)
class TakeDiscard(Action):
    kind: str = "take_discard"

    def label(self) -> str:
        return "Take top discard"


# --------------------------------------------------------------------------- #
# Double / tur declarations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DeclareDouble(Action):
    kind: str = "declare_double"

    def label(self) -> str:
        return "Declare double (cift)"


@dataclass(frozen=True)
class DeclareTur(Action):
    """Closed-hand tur: discard the first joker, baraj -> max(101, current)."""

    give_up: Card = None      # which joker to discard now
    kind: str = "declare_tur"

    def label(self) -> str:
        return "Declare TUR (discard 1st joker)"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "give_up": self.give_up.index}


# --------------------------------------------------------------------------- #
# Gosterge swap (double only, before drawing the closed card)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TurFinish(Action):
    """Tur: the drawn / taken card freed the joker -- lay the whole hand down (melds or pairs)
    so only the joker is left, then discard it for the x8 finish."""
    kind: str = "tur_finish"

    def label(self) -> str:
        return "Tur: lay everything down (the joker goes last)"


@dataclass(frozen=True)
class RevealGosterge(Action):
    """Show (before drawing) that you hold a duplicate of the indicator - a prerequisite
    for the swap. Optional; available any time this turn before you draw from the stock."""
    kind: str = "reveal_gosterge"

    def label(self) -> str:
        return "Reveal gosterge (show duplicate)"


@dataclass(frozen=True)
class GostergeSwap(Action):
    give_up: Card = None
    kind: str = "gosterge_swap"

    def label(self) -> str:
        return f"Swap gosterge (give up {self.give_up.label})"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "give_up": self.give_up.index}


# --------------------------------------------------------------------------- #
# Table phase - one-shot openings & incremental lays
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OpenWith(Action):
    """Lay a complete, pre-computed normal opening in one shot."""

    option_index: int = -1    # index into normal_opening_options(...)
    kind: str = "open_with"

    def label(self) -> str:
        return "Open with"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "option_index": self.option_index}


@dataclass(frozen=True)
class OpenPairsWith(Action):
    """Lay a complete pairs opening in one shot (double route)."""

    option_index: int = -1    # index into pairs_opening_options(...)
    kind: str = "open_pairs_with"

    def label(self) -> str:
        return "Open pairs with"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "option_index": self.option_index}


@dataclass(frozen=True)
class LayMeld(Action):
    """An already-opened normal player lays one more complete meld (one shot)."""

    meld_index: int = -1      # index into enumerate_melds(hand)
    kind: str = "lay_meld"

    def label(self) -> str:
        return "Lay a meld"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "meld_index": self.meld_index}


@dataclass(frozen=True)
class LayPair(Action):
    """An already-opened double player lays one more pair."""

    card: Card = None
    kind: str = "lay_pair"

    def label(self) -> str:
        return f"Lay pair of {self.card.label}"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "card": self.card.index}


@dataclass(frozen=True)
class LayOff(Action):
    """Lay off `card` onto `target_player`'s meld `target_meld` (a natural that a joker stands for
    swaps it out), or onto their joker pair `target_pair` (swap); a joker picks a run `end`
    (0 = low, 1 = high) or the triplet (0)."""
    card: Card = None
    target_player: int = -1
    target_meld: int = -1
    target_pair: int = -1
    end: int = -1
    kind: str = "lay_off"

    def label(self) -> str:
        return f"Lay off {self.card.label}"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "card": self.card.index,
            "target_player": self.target_player,
            "target_meld": self.target_meld,
            "target_pair": self.target_pair,
            "end": self.end,
        }


@dataclass(frozen=True)
class Discard(Action):
    card: Card = None
    kind: str = "discard"

    def label(self) -> str:
        return f"Discard {self.card.label}"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "card": self.card.index}


# --------------------------------------------------------------------------- #
# Objection (discard contest)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Allow(Action):
    kind: str = "allow"

    def label(self) -> str:
        return "Allow the pickup"


@dataclass(frozen=True)
class BlockWithDouble(Action):
    kind: str = "block_with_double"

    def label(self) -> str:
        return "Object: declare double"


@dataclass(frozen=True)
class CounterDeclareDouble(Action):
    kind: str = "counter_declare_double"

    def label(self) -> str:
        return "Counter: declare double & take it"


@dataclass(frozen=True)
class DeclineAndDrawStock(Action):
    kind: str = "decline_and_draw_stock"

    def label(self) -> str:
        return "Give up the card, draw stock"


# --------------------------------------------------------------------------- #
# Deserialization (GUI POST -> Action)
# --------------------------------------------------------------------------- #
def _card(d: dict, key: str) -> Card:
    return Card.from_index(int(d[key]))


def action_from_dict(d: dict) -> Action:
    kind = d["kind"]
    if kind == "draw_stock":
        return DrawStock()
    if kind == "take_discard":
        return TakeDiscard()
    if kind == "declare_double":
        return DeclareDouble()
    if kind == "declare_tur":
        return DeclareTur(give_up=_card(d, "give_up"))
    if kind == "reveal_gosterge":
        return RevealGosterge()
    if kind == "tur_finish":
        return TurFinish()
    if kind == "gosterge_swap":
        return GostergeSwap(give_up=_card(d, "give_up"))
    if kind == "open_with":
        return OpenWith(option_index=int(d["option_index"]))
    if kind == "open_pairs_with":
        return OpenPairsWith(option_index=int(d["option_index"]))
    if kind == "lay_meld":
        return LayMeld(meld_index=int(d["meld_index"]))
    if kind == "lay_pair":
        return LayPair(card=_card(d, "card"))
    if kind == "lay_off":
        return LayOff(card=_card(d, "card"),
                      target_player=int(d["target_player"]),
                      target_meld=int(d.get("target_meld", -1)),
                      target_pair=int(d.get("target_pair", -1)),
                      end=int(d.get("end", -1)))
    if kind == "discard":
        return Discard(card=_card(d, "card"))
    if kind == "allow":
        return Allow()
    if kind == "block_with_double":
        return BlockWithDouble()
    if kind == "counter_declare_double":
        return CounterDeclareDouble()
    if kind == "decline_and_draw_stock":
        return DeclineAndDrawStock()
    raise ValueError(f"unknown action kind: {kind!r}")
