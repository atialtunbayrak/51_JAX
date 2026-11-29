"""Scenario tests for the rule paths random self-play almost never reaches:
openings & the baraj ratchet, lay-offs, the four finish tiers
(normal / elden / elden+joker / tur), the objection contest, the gosterge swap,
and the double pairs opening.

States are hand-constructed (a subset of the deck), so `enforce_invariant` is
turned off -- these are unit tests of the rules, not full deals.

Run:  python -m engine.tests.test_rules
"""

from __future__ import annotations

from collections import Counter

from ..action import (
    Allow, BlockWithDouble, CounterDeclareDouble, DeclareDouble, DeclareTur,
    DeclineAndDrawStock, Discard, DrawStock, GostergeSwap, OpenPairsWith,
    OpenWith, TakeDiscard, TurFinish, RevealGosterge, LayOff,
)
from ..cards import Card
from ..game import GameEngine as E
from ..meld import Meld, Pair, enumerate_melds
from ..opening import normal_opening_options, pairs_opening_options
from ..state import GameState, PlayerState


# --- shorthands ------------------------------------------------------------ #
def C(suit, rank):
    return Card.ranked(suit, rank)


JK = Card.make_joker()
S, H, D, Cl = 0, 1, 2, 3        # suits


def run(suit, lo, hi):
    return [C(suit, r) for r in range(lo, hi + 1)]


def mkstate(hands, *, to_act=0, phase="table", stock=None, discard=None,
            discard_by=None, barrier=51, gosterge=None, **flags) -> GameState:
    players = []
    for h in hands:
        p = PlayerState(hand=sorted(h))
        players.append(p)
    st = GameState(
        num_players=len(hands), players=players, to_act=to_act, phase=phase,
        stock=list(stock or []), discard=list(discard or []),
        discard_by=list(discard_by or []), barrier=barrier,
        gosterge=gosterge or C(S, 1), gosterge_available=flags.pop("gosterge_available", True),
        enforce_invariant=False,
        last_discarder=(discard_by[-1] if discard_by else None),
    )
    for k, v in flags.items():
        setattr(st, k, v)
        if k in ("opened", "is_double"):
            pass
    return st


def set_player(st, seat, **attrs):
    for k, v in attrs.items():
        setattr(st.players[seat], k, v)


def _sig(cards):
    return sorted(c.index for c in cards)


def open_with_for(st, *meld_card_sets):
    """The OpenWith action whose opening lays exactly these melds."""
    hand = Counter(st.players[st.to_act].hand)
    opts = normal_opening_options(hand, st.barrier, None)
    target = sorted(_sig(cs) for cs in meld_card_sets)
    for i, melds in enumerate(opts):
        if sorted(_sig(m.cards) for m in melds) == target:
            return OpenWith(option_index=i)
    raise AssertionError("no opening option matches "
                         + str([[Card.from_index(x).label for x in s] for s in target]))


def open_pairs_for(st, pair_cards, meld_cards=None):
    """The OpenPairsWith action with these natural pairs (+ optional meld)."""
    hand = Counter(st.players[st.to_act].hand)
    opts = pairs_opening_options(hand, None)
    want_pairs = sorted(c.index for c in pair_cards)
    for i, (pairs, meld) in enumerate(opts):
        if sorted(p.card.index for p in pairs) != want_pairs:
            continue
        if (meld is None) != (meld_cards is None):
            continue
        if meld_cards is None or _sig(meld.cards) == _sig(meld_cards):
            return OpenPairsWith(option_index=i)
    raise AssertionError("no pairs opening matches")


def check(name, cond):
    if not cond:
        raise AssertionError(f"FAILED: {name}")
    print(f"  ok: {name}")


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #
def test_meld_values():
    print("test_meld_values")
    melds = enumerate_melds(Counter(run(S, 5, 7) + [C(S, 1), C(H, 1), C(D, 1)]))
    check("run 5-6-7 spades = 18", any(m.kind == "run" and m.value() == 18 for m in melds))
    check("set of three aces = 33", any(m.kind == "set" and m.value() == 33 for m in melds))

    low = enumerate_melds(Counter([C(S, 1), C(S, 2), C(S, 3)]))
    check("A-2-3 run = 6", any(m.kind == "run" and m.value() == 6 for m in low))
    high = enumerate_melds(Counter([C(S, 12), C(S, 13), C(S, 1)]))
    check("Q-K-A run = 31", any(m.kind == "run" and m.value() == 31 for m in high))
    wrap = enumerate_melds(Counter([C(S, 13), C(S, 1), C(S, 2)]))
    check("no K-A-2 wrap run", not any(m.kind == "run" for m in wrap))

    jrun = enumerate_melds(Counter([C(S, 5), JK, C(S, 7)]))
    check("joker fills 5-_-7 as 18", any(m.kind == "run" and m.value() == 18 for m in jrun))


def test_open_ratchet_and_layoff():
    print("test_open_ratchet_and_layoff")
    # P0 closed; a 51-point run plus two spare cards (so it does not finish).
    st = mkstate([run(S, 10, 13) + [C(S, 1), C(H, 2), C(H, 3)], [C(Cl, 9)]],
                 to_act=0, phase="table")
    E.apply(st, open_with_for(st, run(S, 10, 13) + [C(S, 1)]))   # 10-J-Q-K-A = 51
    check("P0 opened", st.players[0].opened)
    check("baraj ratcheted to 52", st.barrier == 52)
    check("meld on table worth 51", st.players[0].melds[0].value() == 51)

    # lay-off: P0 lays H? no -- give P0 a spade 9 to extend the run lower.
    st2 = mkstate([[C(S, 9), C(H, 2)], []], to_act=0, phase="table")
    set_player(st2, 0, opened=True,
               melds=[enumerate_melds(Counter(run(S, 10, 13) + [C(S, 1)]))[0]])
    # rebuild the 10-J-Q-K-A meld explicitly
    st2.players[0].melds = [m for m in enumerate_melds(Counter(run(S, 10, 13) + [C(S, 1)]))
                            if m.value() == 51][:1]
    legal = E.legal_actions(st2)
    lay = [a for a in legal if a.kind == "lay_off" and a.card == C(S, 9)]
    check("S9 can lay off onto 10-J-Q-K-A", len(lay) == 1)
    E.apply(st2, lay[0])
    check("run extended to 9-10-J-Q-K-A", st2.players[0].melds[0].value() == 51 + 9)
    check("S9 left P0 hand", C(S, 9) not in st2.players[0].hand)


def test_normal_finish_scoring():
    print("test_normal_finish_scoring")
    # 3 players. P0 opened earlier, holds one card; discards it -> normal finish.
    st = mkstate([[C(H, 2)], [C(S, 13), JK], [C(Cl, 5)]], to_act=0, phase="table")
    set_player(st, 0, opened=True, melds=enumerate_melds(Counter(run(S, 5, 7)))[:1])
    set_player(st, 1, opened=True)            # base = 10 + 25 = 35
    set_player(st, 2, opened=False)           # base = 100
    st.opened_this_turn = False               # opened on a previous turn
    E.apply(st, Discard(card=C(H, 2)))
    check("finish type normal", st.finish_type == "normal")
    check("finisher P0 scores 0", st.players[0].score == 0)
    check("opened loser pays hand sum 35", st.players[1].score == 35)
    check("closed loser pays flat 100", st.players[2].score == 100)


def test_elden_tiers():
    print("test_elden_tiers")
    # elden x2: open the whole hand in one turn, discard a plain last card.
    st = mkstate([run(S, 5, 7) + run(H, 5, 7) + [C(D, 2)], [C(Cl, 4)]],
                 to_act=0, phase="table")
    E.apply(st, open_with_for(st, run(S, 5, 7), run(H, 5, 7)))
    check("opened this turn (elden setup)", st.opened_this_turn)
    E.apply(st, Discard(card=C(D, 2)))
    check("finish type elden", st.finish_type == "elden")
    check("closed loser pays 100 x2 = 200", st.players[1].score == 200)

    # elden + 1 joker x4: same, but the last discarded card is a joker.
    st = mkstate([run(S, 5, 7) + run(H, 5, 7) + [JK], [C(Cl, 4)]],
                 to_act=0, phase="table")
    E.apply(st, open_with_for(st, run(S, 5, 7), run(H, 5, 7)))
    E.apply(st, Discard(card=JK))
    check("finish type elden_joker", st.finish_type == "elden_joker")
    check("closed loser pays 100 x4 = 400", st.players[1].score == 400)


def test_tur_end_to_end():
    print("test_tur_end_to_end")
    # 2 players. P0 (starter) holds both jokers and a near-complete hand.
    p0 = run(S, 2, 7) + run(H, 2, 7) + [JK, JK, C(S, 8)]   # 15 cards
    st = mkstate([p0, [C(Cl, 5), C(Cl, 6)]], to_act=0, phase="table",
                 stock=[C(D, 2), C(S, 9), C(D, 13)], gosterge=C(D, 2))
    st.starter, st.dealer = 0, 1

    E.apply(st, DeclareTur(give_up=JK))         # discard joker #1, baraj -> 101
    check("tur declared by P0", st.tur_declared and st.tur_player == 0)
    check("baraj jumped to 101", st.barrier == 101)
    check("now P1's draw", st.to_act == 1 and st.phase == "draw")
    check("tur joker on top is locked", st.top_discard_locked)
    check("P1 cannot take the tur joker",
          not any(a.kind == "take_discard" for a in E.legal_actions(st)))

    E.apply(st, DrawStock())                    # P1 draws D-K
    E.apply(st, Discard(card=C(D, 13)))         # P1 discards it
    check("back to P0 draw", st.to_act == 0 and st.phase == "draw")

    check("S9 is one of P0's waits", C(S, 9) in st.tur_waits)
    E.apply(st, DrawStock())                    # P0 draws S9 -> frees the joker
    legal = E.legal_actions(st)
    check("frozen hand: the tur finish is the only move", [a.kind for a in legal] == ["tur_finish"])
    E.apply(st, TurFinish())
    check("P0 hand is just the 2nd joker", st.players[0].hand == [JK])
    E.apply(st, Discard(card=JK))               # discard joker #2 -> x8
    check("finish type tur", st.finish_type == "tur")
    check("loser pays 100 x8 = 800", st.players[1].score == 800)


def test_objection_contest():
    print("test_objection_contest")
    top = [C(S, 7)]

    # (a) allow -> taker gets the card
    st = mkstate([[C(S, 1)], [C(H, 9), C(H, 10)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=top, discard_by=[0])
    E.apply(st, TakeDiscard())
    check("contest stage 1 (discarder may object)", st.contest_stage == 1)
    E.apply(st, Allow())
    check("P1 took S7 after allow", C(S, 7) in st.players[1].hand)
    check("P1 flagged took_discard", st.took_discard)

    # (b) block then counter -> both double, taker keeps the card
    st = mkstate([[C(S, 1)], [C(H, 9), C(H, 10)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=list(top), discard_by=[0])
    E.apply(st, TakeDiscard())
    E.apply(st, BlockWithDouble())
    check("baraj -> 101 on objection", st.barrier == 101)
    check("P0 became double", st.players[0].is_double)
    check("contest stage 2 (taker responds)", st.contest_stage == 2)
    E.apply(st, CounterDeclareDouble())
    check("both players double", st.players[0].is_double and st.players[1].is_double)
    check("counter taker still got S7", C(S, 7) in st.players[1].hand)

    # (c) block then decline -> taker draws stock, discarder stays double
    st = mkstate([[C(S, 1)], [C(H, 9), C(H, 10)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=list(top), discard_by=[0])
    E.apply(st, TakeDiscard())
    E.apply(st, BlockWithDouble())
    E.apply(st, DeclineAndDrawStock())
    check("P0 stays double, P1 not", st.players[0].is_double and not st.players[1].is_double)
    check("S7 still on the discard", st.discard[-1] == C(S, 7))
    check("P1 drew from stock (3 cards now)", len(st.players[1].hand) == 3)


def test_gosterge_swap():
    print("test_gosterge_swap")
    g = C(H, 7)
    st = mkstate([[g, C(S, 2), C(S, 3)], [C(Cl, 4)]], to_act=0, phase="draw",
                 stock=[g, C(D, 5), C(D, 6)], gosterge=g)   # stock[0] == gosterge
    set_player(st, 0, is_double=True)
    legal = E.legal_actions(st)
    # must REVEAL the duplicate (before drawing) before the swap is eligible
    check("swap NOT offered before revealing", not any(a.kind == "gosterge_swap" for a in legal))
    reveals = [a for a in legal if a.kind == "reveal_gosterge"]
    check("reveal offered to the duplicate holder", len(reveals) >= 1)
    E.apply(st, reveals[0])
    check("no swap in the draw phase", not any(a.kind == "gosterge_swap" for a in E.legal_actions(st)))
    E.apply(st, next(a for a in E.legal_actions(st) if a.kind == "draw_stock"))
    legal = E.legal_actions(st)
    swaps = [a for a in legal if a.kind == "gosterge_swap"]
    check("swap offered after revealing (declared double, table phase)", len(swaps) >= 1)
    E.apply(st, GostergeSwap(give_up=C(S, 2)))
    check("now holds a PAIR of the gosterge", Counter(st.players[0].hand)[g] == 2)
    check("given-up card is new stock bottom", st.stock[0] == C(S, 2))
    check("gosterge spent", not st.gosterge_available)


def test_double_pairs_open():
    print("test_double_pairs_open")
    pairs = []
    for r in range(2, 7):                 # five pairs: 2,3,4,5,6 of spades
        pairs += [C(S, r), C(S, r)]
    st = mkstate([pairs + [C(D, 13)], [C(Cl, 4)]], to_act=0, phase="table")
    set_player(st, 0, is_double=True)
    check("pairs opening is offered", any(a.kind == "open_pairs_with"
                                          for a in E.legal_actions(st)))
    E.apply(st, open_pairs_for(st, [C(S, r) for r in range(2, 7)]))
    check("P0 opened on the double route", st.players[0].opened)
    check("five pairs on the table", len(st.players[0].pairs) == 5)
    check("one card left in hand", st.players[0].hand == [C(D, 13)])


def test_double_discards_and_opened_objection():
    print("test_double_discards_and_opened_objection")
    # (1) a normal player can never take a double player's discard; a double can
    st = mkstate([[C(S, 1)], [C(H, 9), C(H, 10)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=[C(S, 7)], discard_by=[0])
    set_player(st, 0, is_double=True)
    check("normal P1 can't take double P0's discard",
          not any(a.kind == "take_discard" for a in E.legal_actions(st)))
    set_player(st, 1, is_double=True)
    check("double P1 may take it", any(a.kind == "take_discard" for a in E.legal_actions(st)))

    # (2) an opened taker who is objected to can't counter -- only give it up and draw
    st = mkstate([[C(S, 1)], [C(Cl, 7), C(H, 2)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=[C(Cl, 7)], discard_by=[0])
    sevens = [m for m in enumerate_melds(Counter([C(S, 7), C(H, 7), C(D, 7)])) if m.kind == "set"][0]
    set_player(st, 1, opened=True, melds=[sevens])
    E.apply(st, TakeDiscard())
    E.apply(st, BlockWithDouble())
    legal = E.legal_actions(st)
    check("opened taker: only 'give it up'", [a.kind for a in legal] == ["decline_and_draw_stock"])
    E.apply(st, DeclineAndDrawStock())
    check("P1 stays normal and drew from stock",
          not st.players[1].is_double and len(st.players[1].hand) == 3)


def test_opened_double_must_pair_taken_card():
    print("test_opened_double_must_pair_taken_card")
    # P1 is an opened double; P0's discard S5 pairs with the S5 P1 holds
    st = mkstate([[C(Cl, 9)], [C(S, 5), C(H, 9), C(Cl, 2)]], to_act=1, phase="draw",
                 stock=[C(D, 2), C(D, 3)], discard=[C(S, 5)], discard_by=[0])
    set_player(st, 1, opened=True, is_double=True)
    E.apply(st, TakeDiscard())                      # a double is never objected to
    legal = E.legal_actions(st)
    check("no discard while the taken S5 can still be paired",
          not any(a.kind == "discard" for a in legal))
    pair = [a for a in legal if a.kind == "lay_pair" and a.card == C(S, 5)]
    check("laying the S5 pair is offered", len(pair) == 1)
    E.apply(st, pair[0])
    check("discards open up once it's placed",
          any(a.kind == "discard" for a in E.legal_actions(st)))



def test_tur_needs_complete_hand_and_freezes():
    print("test_tur_needs_complete_hand_and_freezes")
    # both jokers but a loose card (C K) besides the spare joker -> no tur
    p0 = run(S, 2, 7) + run(H, 2, 6) + [JK, JK, C(Cl, 13), C(D, 9)]
    st = mkstate([p0, [C(Cl, 5)]], to_act=0, phase="table", stock=[C(D, 2), C(D, 7), C(D, 13)])
    check("incomplete hand: tur not offered", not any(a.kind == "declare_tur" for a in E.legal_actions(st)))
    # complete: S2-7, H2-6 + JK (H2-7), spare JK ... 15th card: S8
    p0 = run(S, 2, 8) + run(H, 2, 6) + [JK, JK]
    st = mkstate([p0, [C(Cl, 5), C(Cl, 6)]], to_act=0, phase="table",
                 stock=[C(D, 2), C(D, 7), C(D, 13)], gosterge=C(D, 2))
    check("complete hand + spare joker: tur offered", any(a.kind == "declare_tur" for a in E.legal_actions(st)))
    E.apply(st, DeclareTur(give_up=JK))
    E.apply(st, DrawStock())                     # P1
    E.apply(st, Discard(card=C(D, 13)))
    E.apply(st, DrawStock())                     # P0 draws D7: not a wait
    legal = E.legal_actions(st)
    check("non-wait: only throwing it back", [(a.kind, getattr(a, "card", None)) for a in legal] == [("discard", C(D, 7))])
    E.apply(st, legal[0])
    check("hand frozen and still tur", st.tur_declared and len(st.players[0].hand) == 13)


def test_gosterge_timing():
    print("test_gosterge_timing")
    g = C(H, 7)
    st = mkstate([[g, C(S, 2), C(S, 3)], [C(Cl, 4)]], to_act=0, phase="draw",
                 stock=[g, C(D, 5), C(D, 6), C(D, 8)], gosterge=g)
    st.drew_stock_ever.add(0)
    check("no showing after a stock draw this hand",
          not any(a.kind == "reveal_gosterge" for a in E.legal_actions(st)))
    st = mkstate([[g, C(S, 2), C(S, 3)], [C(Cl, 4)]], to_act=0, phase="table",
                 stock=[g, C(D, 5), C(D, 6), C(D, 8)], gosterge=g)
    set_player(st, 0, is_double=True)
    st.gosterge_revealed.add(0)
    st.drew_stock_ever.add(0)
    st.drew_stock_this_turn = True
    check("a shown gösterge can be swapped in after drawing",
          any(a.kind == "gosterge_swap" for a in E.legal_actions(st)))
    sw = [a for a in E.legal_actions(st) if a.kind == "gosterge_swap"]
    check("the player picks the card for the slot", {a.give_up for a in sw} == {C(S, 2), C(S, 3)})
    E.apply(st, next(a for a in sw if a.give_up == C(S, 3)))
    check("swapped: the card sits in the slot (still the last draw), turn goes on",
          st.stock[0] == C(S, 3) and st.gosterge_swapped_by == 0 and st.to_act == 0
          and st.players[0].hand.count(g) == 2)



def test_joker_swaps_and_layoffs():
    print("test_joker_swaps_and_layoffs")
    JKc = JK
    # P1's run H2 H3 JK(as H4); opened P0 lays off H4 and takes the joker
    run_j = Meld(kind="run", cards=[C(H, 2), C(H, 3), JKc], suit=H, start=2, length=3, joker_values=(4,))
    st = mkstate([[C(H, 4), C(S, 9), C(Cl, 13)], [C(D, 2)]], to_act=0, phase="table",
                 stock=[C(D, 3), C(D, 4)])
    set_player(st, 0, opened=True)
    set_player(st, 1, opened=True, melds=[run_j])
    lays = [a for a in E.legal_actions(st) if a.kind == "lay_off" and a.card == C(H, 4)]
    check("H4 can swap the run's joker", len(lays) == 1)
    E.apply(st, lays[0])
    check("P0 took the joker", JKc in st.players[0].hand and C(H, 4) not in st.players[0].hand)
    check("the run is natural now", st.players[1].melds[0].joker_values == ())
    # joker lay-off: P0 holds JK + S9, P1 has S5-S7 -> the joker may go on either end
    st = mkstate([[JKc, C(S, 9), C(Cl, 13)], [C(D, 2)]], to_act=0, phase="table", stock=[C(D, 3)])
    set_player(st, 0, opened=True)
    set_player(st, 1, opened=True, melds=[Meld(kind="run", cards=run(S, 5, 7), suit=S, start=5, length=3)])
    jl = [a for a in E.legal_actions(st) if a.kind == "lay_off" and a.card.joker]
    check("joker offered on both run ends", sorted(a.end for a in jl) == [0, 1])
    E.apply(st, next(a for a in jl if a.end == 1))
    check("S9 now extends the run (after the joker as S8)",
          any(a.kind == "lay_off" and a.card == C(S, 9) for a in E.legal_actions(st)))
    # joker pair of a double: S7 swaps it out
    st = mkstate([[C(S, 7), C(S, 9), C(Cl, 13)], [C(D, 2)]], to_act=0, phase="table", stock=[C(D, 3)])
    set_player(st, 0, opened=True)
    set_player(st, 1, opened=True, is_double=True, pairs=[Pair(C(S, 7), with_joker=True)])
    ps = [a for a in E.legal_actions(st) if a.kind == "lay_off" and a.target_pair == 0]
    check("joker-pair swap offered", len(ps) == 1)
    E.apply(st, ps[0])
    check("pair natural, joker to P0", not st.players[1].pairs[0].with_joker and JKc in st.players[0].hand)


def test_islek_and_double_one_layoff():
    print("test_islek_and_double_one_layoff")
    hrun = Meld(kind="run", cards=run(H, 7, 9), suit=H, start=7, length=3)
    st = mkstate([[C(H, 10), C(S, 2), C(Cl, 13)], [C(D, 2)]], to_act=0, phase="table", stock=[C(D, 3)])
    set_player(st, 0, opened=True)
    set_player(st, 1, opened=True, melds=[hrun])
    disc = [a.card for a in E.legal_actions(st) if a.kind == "discard"]
    check("an opened player can't throw an işlek card", C(H, 10) not in disc and C(S, 2) in disc)
    # all işlek -> the ban is waived, no penalty
    st = mkstate([[C(H, 10), C(H, 6)], [C(D, 2)]], to_act=0, phase="table", stock=[C(D, 3)])
    set_player(st, 1, opened=True, melds=[hrun])
    before = st.players[0].score
    disc = {a.card for a in E.legal_actions(st) if a.kind == "discard"}
    E.apply(st, Discard(card=C(H, 10)))
    check("all-işlek hand: either card may go, no penalty",
          {C(H, 10), C(H, 6)} <= disc and st.players[0].score == before)
    # an opened double: one lay-off per turn
    st = mkstate([[C(H, 10), C(H, 6), C(S, 2), C(Cl, 13)], [C(D, 2)]], to_act=0, phase="table",
                 stock=[C(D, 3)])
    set_player(st, 0, opened=True, is_double=True)
    set_player(st, 1, opened=True, melds=[hrun])
    lay = [a for a in E.legal_actions(st) if a.kind == "lay_off"]
    check("two lay-offs available at first", {a.card for a in lay} == {C(H, 10), C(H, 6)})
    E.apply(st, next(a for a in lay if a.card == C(H, 10)))
    check("no second lay-off this turn", not any(a.kind == "lay_off" for a in E.legal_actions(st)))



def test_no_layoff_onto_fresh_meld():
    print("test_no_layoff_onto_fresh_meld")
    # opened P0 lays H7-H9 this turn: H10 can't go onto it until next turn
    st = mkstate([[C(H, 7), C(H, 8), C(H, 9), C(H, 10), C(S, 2), C(Cl, 13)], [C(D, 2)]], to_act=0,
                 phase="table", stock=[C(D, 3), C(D, 4)])
    set_player(st, 0, opened=True, melds=[Meld(kind="run", cards=run(D, 5, 7), suit=D, start=5, length=3)])
    lm = next(a for a in E.legal_actions(st) if a.kind == "lay_meld"
              and _sig(enumerate_melds(Counter(st.players[0].hand))[a.meld_index].cards)
              == _sig([C(H, 7), C(H, 8), C(H, 9)]))
    E.apply(st, lm)
    check("no lay-off onto the meld just laid",
          not any(a.kind == "lay_off" and a.card == C(H, 10) for a in E.legal_actions(st)))
    check("...and H10 is still işlek (can't be thrown)",
          not any(a.kind == "discard" and a.card == C(H, 10) for a in E.legal_actions(st)))
    st.fresh_melds = set()
    check("next turn it is fine",
          any(a.kind == "lay_off" and a.card == C(H, 10) for a in E.legal_actions(st)))


ALL = [
    test_meld_values,
    test_open_ratchet_and_layoff,
    test_normal_finish_scoring,
    test_elden_tiers,
    test_tur_end_to_end,
    test_objection_contest,
    test_gosterge_swap,
    test_double_pairs_open,
    test_opened_double_must_pair_taken_card,
    test_double_discards_and_opened_objection,
    test_tur_needs_complete_hand_and_freezes,
    test_gosterge_timing,
    test_joker_swaps_and_layoffs,
    test_islek_and_double_one_layoff,
    test_no_layoff_onto_fresh_meld,
]


def main():
    for t in ALL:
        t()
    print(f"\nAll {len(ALL)} scenario tests passed.")


if __name__ == "__main__":
    main()
