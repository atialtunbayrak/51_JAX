"""The 51 state machine: deal, legal_actions, apply and scoring.

Small explicit functions over a plain `GameState` (state.py): agents call
`legal_actions(state)`, pick one and `apply(state, a)`, and a hand is replayable from
(config, seed, action list). Notes on the rules as implemented:

  * Every double declaration, including one made in the objection contest, raises the baraj
    to max(101, current).
  * Tur (x8): a closed player whose hand is complete with one joker, holding the second joker
    spare, may discard that joker to declare tur. The hand is then frozen until a drawn or
    taken card frees the joker.
  * The gösterge can be shown only before your first stock draw; a double who has shown it may
    swap it in while it is still the bottom card of the stock.
"""

from __future__ import annotations

from collections import Counter

from .tur import decompose, tur_complete, tur_waits
from .action import (
    Action, Allow, BlockWithDouble, CounterDeclareDouble, DeclareDouble,
    DeclareTur, DeclineAndDrawStock, Discard, DrawStock, GostergeSwap, RevealGosterge, LayMeld,
    TurFinish,
    LayOff, LayPair, OpenPairsWith, OpenWith, TakeDiscard,
)
from .cards import Card, build_full_deck
from .meld import Meld, Pair, enumerate_melds, joker_layoffs, layoff_onto, swap_joker
from .opening import normal_opening_options, pairs_opening_options
from .rng import SplitMix64
from .state import GameState, PlayerState

FINISH_MULTIPLIER = {"normal": 1, "elden": 2, "elden_joker": 4, "tur": 8}


def _P(seat: int) -> str:
    return f"P{seat}"


class GameEngine:
    """Stateless rules engine. All methods take/return a `GameState`."""

    # ===================================================================== #
    # Setup / deal 
    # ===================================================================== #
    @staticmethod
    def new_hand(num_players: int, dealer: int = 0, hand_number: int = 0,
                 seed: int = 0) -> GameState:
        assert 2 <= num_players <= 4, "51 is for 2-4 players"
        rng = SplitMix64(seed)
        deck = build_full_deck()
        rng.shuffle(deck)

        gosterge = deck[0]                      # bottom of stock, drawn last
        starter = (dealer + 1) % num_players
        players = [PlayerState() for _ in range(num_players)]
        # a joker gosterge goes face up to the dealer -- the seat before
        # the starter -- in place of their 14th card; no gosterge that hand, the new stock bottom
        # is a hidden card and the stock keeps its length
        joker_to = dealer if gosterge.joker else None

        # 14 rounds, dealing one card per player from the END of the deck
        for _round in range(14):
            for p in range(num_players):
                seat = (starter + p) % num_players
                if _round == 13 and seat == joker_to:
                    continue
                players[seat].hand.append(deck.pop())
        if joker_to is not None:
            joker = deck.pop(0)
            players[joker_to].hand.append(joker)
            players[joker_to].known[joker] += 1
            gosterge = None
        # one extra, public card to the starter (now holds 15)
        extra = deck.pop()
        players[starter].hand.append(extra)
        players[starter].known[extra] += 1
        for p in players:
            p.sort_hand()

        state = GameState(
            num_players=num_players, dealer=dealer, hand_number=hand_number,
            seed=seed, players=players, stock=deck, gosterge=gosterge,
            gosterge_available=joker_to is None, gosterge_joker=joker_to,
            starter=starter, starter_public_card=extra,
            to_act=starter, phase="table", barrier=51, rng=rng,
        )
        state.log.append(
            f"Hand {hand_number}: dealer {_P(dealer)}, starter {_P(starter)}. "
            + (f"Gosterge {gosterge.label}. " if gosterge is not None
               else f"The gosterge came up a joker: it goes to {_P(joker_to)}. ")
            + f"Stock {len(deck)} cards."
        )
        state.check_invariant()
        return state

    # ===================================================================== #
    # Legal actions
    # ===================================================================== #
    @staticmethod
    def legal_actions(state: GameState) -> list[Action]:
        if state.over:
            return []
        if state.contest_stage == 1:
            return [Allow(), BlockWithDouble()]
        if state.contest_stage == 2:
            # an already-opened taker can't go double, and a normal player can't take a
            # double's card -- so giving it up is their only answer to the objection
            if (state.players[state.contest_taker].opened
                    or (state.tur_declared and state.contest_taker == state.tur_player)):
                return [DeclineAndDrawStock()]
            return [CounterDeclareDouble(), DeclineAndDrawStock()]
        if state.tur_declared and state.tur_player == state.to_act:
            return GameEngine._tur_actions(state)
        if state.phase == "draw":
            return GameEngine._draw_actions(state)
        return GameEngine._table_actions(state)

    @staticmethod
    def _tur_actions(state: GameState) -> list[Action]:
        """A frozen tur hand: draw (or take a freeing discard); then finish if the card freed the
        joker, otherwise throw it straight back."""
        seat = state.to_act
        p = state.players[seat]
        if state.phase == "draw":
            acts: list[Action] = []
            if state.stock:
                acts.append(DrawStock())
            if (state.stock and state.discard and not state.top_discard_locked
                    and state.top_discard in state.tur_waits
                    and (p.is_double or not state.players[state.discard_by[-1]].is_double)):
                acts.append(TakeDiscard())
            return acts
        hand = Counter(p.hand)
        if len(p.hand) == 1:
            return [Discard(card=p.hand[0])]
        nat = Counter({c: n for c, n in hand.items() if not c.joker})
        if hand[Card.make_joker()] == 1 and decompose(nat, p.is_double) is not None:
            return [TurFinish()]
        back = state.received_card if state.received_card in hand else p.hand[0]
        return [Discard(card=back)]

    # ---- draw phase -------------------------------------------------------
    @staticmethod
    def _draw_actions(state: GameState) -> list[Action]:
        seat = state.to_act
        p = state.players[seat]
        acts: list[Action] = []
        acts += GameEngine._reveal_gosterge_actions(state, seat)
        if state.stock:
            acts.append(DrawStock())
        if not p.opened and not p.is_double:
            acts.append(DeclareDouble())
        if (state.stock and state.discard and not state.top_discard_locked
                and GameEngine._can_request_discard(state, seat)):
            acts.append(TakeDiscard())
        return acts

    @staticmethod
    def _can_request_discard(state: GameState, seat: int) -> bool:
        """Whether `seat` may request the top discard (the previous player's card)."""
        p = state.players[seat]
        if p.is_double:
            return True                                   # always (build pairs / lay off)
        # a normal player can never pick up a double player's discard
        if state.discard_by and state.players[state.discard_by[-1]].is_double:
            return False
        if p.opened:
            return GameEngine._can_layoff_top(state)      # opened normal: must be layoff-able
        return True                                       # closed normal: open/finish/declare double

    @staticmethod
    def _can_layoff_top(state: GameState) -> bool:
        top = state.top_discard
        if top is None:
            return False
        return any(layoff_onto(m, top) is not None for _, _, m in state.all_table_melds())

    # ---- table phase ------------------------------------------------------
    @staticmethod
    def _table_actions(state: GameState) -> list[Action]:
        seat = state.to_act
        p = state.players[seat]
        acts: list[Action] = []
        acts += GameEngine._reveal_gosterge_actions(state, seat)
        acts += GameEngine._gosterge_swap_actions(state, seat)

        if p.is_double:
            acts += GameEngine._double_table_actions(state, seat)
        else:
            acts += GameEngine._normal_table_actions(state, seat)

        acts += GameEngine._discard_actions(state, seat)
        return acts

    @staticmethod
    def _forced_card(state: GameState, seat: int) -> Card | None:
        """The card a taker must use this turn, else None."""
        if state.took_discard and not state.placed_this_turn:
            return state.taken_card
        return None

    @staticmethod
    def _normal_table_actions(state: GameState, seat: int) -> list[Action]:
        p = state.players[seat]
        acts: list[Action] = []
        hand = Counter(p.hand)

        if not p.opened:
            acts.append(DeclareDouble())
            options = normal_opening_options(hand, state.barrier,
                                             forced_card=GameEngine._forced_card(state, seat))
            for i in range(len(options)):
                acts.append(OpenWith(option_index=i))
        else:
            # already opened: lay one more complete meld, or lay off, one at a time
            if len(p.hand) >= 2:
                melds = enumerate_melds(hand)
                for i, m in enumerate(melds):
                    if m.size <= len(p.hand) - 1:        # keep >= 1 card to discard
                        acts.append(LayMeld(meld_index=i))
                acts += GameEngine._layoff_actions(state, seat)

        if (not p.opened and not state.tur_declared
                and hand[Card.make_joker()] >= 2 and tur_complete(hand, False) is not None):
            acts.append(DeclareTur(give_up=Card.make_joker()))
        return acts

    @staticmethod
    def _double_table_actions(state: GameState, seat: int) -> list[Action]:
        p = state.players[seat]
        acts: list[Action] = []
        hand = Counter(p.hand)
        jokers = hand[Card.make_joker()]

        if not p.opened:
            options = pairs_opening_options(hand,
                                            forced_card=GameEngine._forced_card(state, seat))
            for i in range(len(options)):
                acts.append(OpenPairsWith(option_index=i))
        else:
            # opened: lay one more pair, or lay off
            if len(p.hand) >= 3:                          # need 2 for the pair + 1 to discard
                for card in sorted(set(p.hand)):
                    if card.joker:
                        continue
                    if hand[card] >= 2 or (hand[card] >= 1 and jokers >= 1):
                        acts.append(LayPair(card=card))
            if len(p.hand) >= 2:
                acts += GameEngine._layoff_actions(state, seat)

        if (not p.opened and not state.tur_declared and jokers >= 2
                and tur_complete(hand, True) is not None):
            acts.append(DeclareTur(give_up=Card.make_joker()))
        return acts

    @staticmethod
    def _layoff_actions(state: GameState, seat: int) -> list[Action]:
        """Lay-offs: a natural extends a meld or swaps a table joker out
        (runs, 4-card sets, joker pairs -- the joker comes to hand); a joker goes on a run end
        or a triplet. A double lays off once per turn."""
        p = state.players[seat]
        if p.is_double and state.laid_off_this_turn:
            return []
        acts: list[Action] = []
        n = len(p.hand)
        for card in sorted(set(state.available_cards(seat))):
            for tp, mi, meld in state.all_table_melds():
                if (tp, mi) in state.fresh_melds:  # not onto a meld laid this turn
                    continue
                if card.joker:
                    if n >= 2:
                        for e, res in enumerate(joker_layoffs(meld)):
                            if res is not None:
                                acts.append(LayOff(card=card, target_player=tp, target_meld=mi, end=e))
                elif swap_joker(meld, card) is not None or (n >= 2 and layoff_onto(meld, card) is not None):
                    acts.append(LayOff(card=card, target_player=tp, target_meld=mi))
            if not card.joker:
                for tp, other in enumerate(state.players):
                    for pi, pr in enumerate(other.pairs):
                        if pr.with_joker and pr.card == card and (tp, pi) not in state.fresh_pairs:
                            acts.append(LayOff(card=card, target_player=tp, target_pair=pi))
        return acts

    # ---- discards -------------------------------------------------
    @staticmethod
    def _discard_actions(state: GameState, seat: int) -> list[Action]:
        p = state.players[seat]
        if not p.hand:
            return []

        # finishing-discard exemption: the last card may always be discarded
        if len(p.hand) == 1:
            return [Discard(card=p.hand[0])]

        # must-place after taking: place the taken card before any discard
        if (state.took_discard and not state.placed_this_turn
                and GameEngine._placement_pending(state, seat)):
            return []

        distinct = sorted(set(p.hand))

        # işlek: nobody may discard a card the table takes (lay-off or joker swap); if every
        # card is işlek the ban is waived for that discard
        kept = [c for c in distinct if c.joker or not GameEngine._card_works(state, c)]
        if kept:
            distinct = kept

        # protected: a joker and the just-taken card are not discarded while holding >1
        protected = [c for c in distinct
                     if not c.joker and not (state.took_discard and c == state.taken_card)]
        if protected:
            distinct = protected                 # else: waived

        return [Discard(card=c) for c in distinct]

    @staticmethod
    def _card_works(state: GameState, card: Card) -> bool:
        """İşlek: a natural the table takes -- extends a meld, swaps a table joker out, or
        completes a joker pair."""
        if card.joker:
            return False
        if any(layoff_onto(m, card) is not None or swap_joker(m, card) is not None
               for _, _, m in state.all_table_melds()):
            return True
        return any(pr.with_joker and pr.card == card for pl in state.players for pr in pl.pairs)

    @staticmethod
    def _placement_pending(state: GameState, seat: int) -> bool:
        """Is the taken card still required to be placed before discarding?

        This must never trap a player. An opened player can always lay it off (they may only take
        when a lay-off exists) or lay it as a pair; a closed normal player can open with it or
        declare double; a closed double who cannot use it keeps it (it still may not be
        re-discarded) and discards another card."""
        p = state.players[seat]
        tc = state.taken_card
        if tc is None:
            return False
        if p.opened:
            if any(layoff_onto(m, tc) is not None for _, _, m in state.all_table_melds()):
                return True
            # an opened double's "meld" is a pair: if the taken card can be laid as one
            # (LayPair is offered), it must be -- same obligation as a lay-off
            if p.is_double and len(p.hand) >= 3 and not tc.joker:
                hand = Counter(p.hand)
                return hand[tc] >= 2 or hand[Card.make_joker()] >= 1
            return False
        if not p.is_double:
            return True
        return False

    # ---- gosterge swap ----------------------------------------------
    @staticmethod
    def _reveal_gosterge_actions(state: GameState, seat: int) -> list[Action]:
        """Optionally show the indicator duplicate, before drawing - enables the swap."""
        p = state.players[seat]
        if (state.gosterge is None or not state.gosterge_available
                or seat in state.gosterge_revealed or seat in state.drew_stock_ever
                or seat != state.to_act):
            return []
        if Counter(p.hand)[state.gosterge] < 1:      # must actually hold the duplicate
            return []
        return [RevealGosterge()]

    @staticmethod
    def _gosterge_swap_actions(state: GameState, seat: int) -> list[Action]:
        p = state.players[seat]
        if not p.is_double or not state.gosterge_available or not state.stock:
            return []
        if seat not in state.gosterge_revealed:      # must reveal the duplicate first
            return []
        if seat != state.to_act:                 # any time while it is still the stock bottom
            return []
        if Counter(p.hand)[state.gosterge] < 1:  # need a duplicate of the indicator
            return []
        if state.phase != "table" or (state.tur_declared and state.tur_player == seat):
            return []
        acts: list[Action] = []
        pending = GameEngine._forced_card(state, seat)
        for give in sorted(set(state.available_cards(seat))):
            if give == state.gosterge or give.joker or give == pending:
                continue                         # keep the duplicate / the joker / a card you must use
            acts.append(GostergeSwap(give_up=give))
        return acts

    # ===================================================================== #
    # Apply
    # ===================================================================== #
    @staticmethod
    def apply(state: GameState, action: Action, validate: bool = True) -> GameState:
        if validate:
            legal = GameEngine.legal_actions(state)
            if action not in legal:
                raise ValueError(f"illegal action {action!r}; legal: {legal}")
        state.action_history.append(action.to_dict())

        handler = {
            "draw_stock": GameEngine._do_draw_stock,
            "take_discard": GameEngine._do_take_discard,
            "declare_double": GameEngine._do_declare_double,
            "declare_tur": GameEngine._do_declare_tur,
            "tur_finish": GameEngine._do_tur_finish,
            "reveal_gosterge": GameEngine._do_reveal_gosterge,
            "gosterge_swap": GameEngine._do_gosterge_swap,
            "open_with": GameEngine._do_open_with,
            "open_pairs_with": GameEngine._do_open_pairs_with,
            "lay_meld": GameEngine._do_lay_meld,
            "lay_pair": GameEngine._do_lay_pair,
            "lay_off": GameEngine._do_lay_off,
            "discard": GameEngine._do_discard,
            "allow": GameEngine._do_allow,
            "block_with_double": GameEngine._do_block,
            "counter_declare_double": GameEngine._do_counter,
            "decline_and_draw_stock": GameEngine._do_decline,
        }[action.kind]
        handler(state, action)
        if not state.over:
            state.check_invariant()
        return state

    # ---- hand mutation helpers -------------------------------------------
    @staticmethod
    def _remove(p: PlayerState, card: Card) -> None:
        p.hand.remove(card)
        if p.known.get(card, 0) > 0:
            p.known[card] -= 1
            if p.known[card] == 0:
                del p.known[card]

    @staticmethod
    def _remove_many(p: PlayerState, cards: list[Card]) -> None:
        for c in cards:
            GameEngine._remove(p, c)

    @staticmethod
    def _draw_card_from_stock(state: GameState, seat: int) -> Card:
        card = state.stock.pop()                 # top of stock == end of list
        p = state.players[seat]
        p.hand.append(card)
        p.sort_hand()
        if not state.stock:
            state.gosterge_available = False
        state.drew_stock_this_turn = True
        state.drew_stock_ever.add(seat)
        state.received_card = card
        state.phase = "table"
        return card

    @staticmethod
    def _resolve_take(state: GameState, taker: int) -> None:
        card = state.discard.pop()
        state.discard_by.pop()
        p = state.players[taker]
        p.hand.append(card)
        p.sort_hand()
        p.known[card] += 1
        state.took_discard = True
        state.taken_card = card
        state.received_card = card
        state.placed_this_turn = False
        state.phase = "table"
        state.contest_stage = 0
        state.contest_taker = None
        state.contest_discarder = None
        state.log.append(f"{_P(taker)} takes {card.label} from the discard.")

    # ---- individual action handlers --------------------------------------
    @staticmethod
    def _do_draw_stock(state: GameState, action: DrawStock) -> None:
        card = GameEngine._draw_card_from_stock(state, state.to_act)
        state.log.append(f"{_P(state.to_act)} draws from stock "
                         f"(stock now {len(state.stock)}).")

    @staticmethod
    def _do_take_discard(state: GameState, action: TakeDiscard) -> None:
        taker = state.to_act
        discarder = state.last_discarder
        tur_discarder = state.tur_declared and discarder == state.tur_player
        can_block = (
            discarder is not None and discarder != taker
            and not state.players[discarder].opened
            and not state.players[discarder].is_double
            and not state.players[taker].is_double
            and not tur_discarder
        )
        if can_block:
            state.contest_stage = 1
            state.contest_taker = taker
            state.contest_discarder = discarder
            state.log.append(
                f"{_P(taker)} requests {state.top_discard.label} from the discard; "
                f"{_P(discarder)} may object (declare double)."
            )
        else:
            GameEngine._resolve_take(state, taker)

    @staticmethod
    def _do_allow(state: GameState, action: Allow) -> None:
        state.log.append(f"{_P(state.contest_discarder)} allows the pickup.")
        GameEngine._resolve_take(state, state.contest_taker)

    @staticmethod
    def _do_block(state: GameState, action: BlockWithDouble) -> None:
        x = state.contest_discarder
        y = state.contest_taker
        state.players[x].is_double = True
        state.double_declared = True
        state.barrier = max(state.barrier, 101)
        state.log.append(f"{_P(x)} OBJECTS by declaring double! Baraj -> {state.barrier}.")
        if state.players[y].is_double:
            GameEngine._resolve_take(state, y)
        else:
            state.contest_stage = 2

    @staticmethod
    def _do_counter(state: GameState, action: CounterDeclareDouble) -> None:
        y = state.contest_taker
        state.players[y].is_double = True
        state.double_declared = True
        state.barrier = max(state.barrier, 101)
        state.log.append(f"{_P(y)} COUNTERS: also double, takes the card. Both double.")
        GameEngine._resolve_take(state, y)

    @staticmethod
    def _do_decline(state: GameState, action: DeclineAndDrawStock) -> None:
        y = state.contest_taker
        state.contest_stage = 0
        state.contest_taker = None
        state.contest_discarder = None
        state.log.append(f"{_P(y)} declines the pickup and draws from stock.")
        if state.stock:
            GameEngine._draw_card_from_stock(state, y)
        else:
            GameEngine._end_by_exhaustion(state)

    @staticmethod
    def _do_declare_double(state: GameState, action: DeclareDouble) -> None:
        seat = state.to_act
        p = state.players[seat]
        p.is_double = True
        state.double_declared = True
        state.barrier = max(state.barrier, 101)
        state.log.append(f"{_P(seat)} declares DOUBLE (cift). Baraj -> {state.barrier}.")

    @staticmethod
    def _do_declare_tur(state: GameState, action: DeclareTur) -> None:
        seat = state.to_act
        p = state.players[seat]
        GameEngine._remove(p, action.give_up)    # discard the first joker
        state.discard.append(action.give_up)
        state.discard_by.append(seat)
        state.last_discarder = seat
        state.locked_discard_index = len(state.discard) - 1   # opponents can't take it
        state.tur_declared = True
        state.tur_player = seat
        state.tur_waits = tur_waits(Counter(p.hand), p.is_double)
        state.barrier = max(state.barrier, 101)
        state.log.append(
            f"{_P(seat)} declares TUR and discards a joker. Baraj -> {state.barrier}. "
            f"Frozen hand; waits: {' '.join(c.label for c in sorted(state.tur_waits)) or 'none'}."
        )
        GameEngine._advance_turn(state)

    @staticmethod
    def _do_tur_finish(state: GameState, action: TurFinish) -> None:
        seat = state.to_act
        p = state.players[seat]
        nat = Counter({c: n for c, n in Counter(p.hand).items() if not c.joker})
        parts = decompose(nat, p.is_double)
        laid: list[Card] = []
        for part in parts:
            GameEngine._remove_many(p, part.cards)
            (p.pairs if isinstance(part, Pair) else p.melds).append(part)
            laid += part.cards
        GameEngine._mark_placed_if_taken(state, laid)
        p.opened = True
        state.opened_this_turn = True
        p.sort_hand()
        state.log.append(f"{_P(seat)} frees the joker: lays the whole hand down ({len(parts)} groups); "
                         f"the joker goes last.")

    @staticmethod
    def _do_reveal_gosterge(state: GameState, action: RevealGosterge) -> None:
        seat = state.to_act
        p = state.players[seat]
        state.gosterge_revealed.add(seat)
        p.known[state.gosterge] = min(Counter(p.hand)[state.gosterge],
                                      p.known[state.gosterge] + 1)   # the shown copy is public
        state.log.append(f"{_P(seat)} reveals a duplicate of the gosterge {state.gosterge.label}.")

    @staticmethod
    def _do_gosterge_swap(state: GameState, action: GostergeSwap) -> None:
        seat = state.to_act
        p = state.players[seat]
        g = state.gosterge
        assert state.stock and state.stock[0] == g, "gosterge must be at stock bottom"
        GameEngine._remove(p, action.give_up)
        state.stock.pop(0)                        # remove indicator from the bottom
        state.stock.insert(0, action.give_up)     # given-up card becomes the new bottom
        p.hand.append(g)
        p.sort_hand()
        p.known[g] += 1
        state.gosterge_available = False
        state.gosterge_swapped_by = seat
        state.log.append(
            f"{_P(seat)} swaps the gösterge {g.label} into hand, "
            f"putting {action.give_up.label} in the gösterge slot (still the last card drawn)."
        )

    @staticmethod
    def _mark_placed_if_taken(state: GameState, cards: list[Card]) -> None:
        if state.took_discard and not state.placed_this_turn and state.taken_card in cards:
            state.placed_this_turn = True

    @staticmethod
    def _do_open_with(state: GameState, action: OpenWith) -> None:
        seat = state.to_act
        p = state.players[seat]
        options = normal_opening_options(Counter(p.hand), state.barrier,
                                         forced_card=GameEngine._forced_card(state, seat))
        melds = options[action.option_index]
        total = sum(m.value() for m in melds)
        laid: list[Card] = []
        for m in melds:
            GameEngine._remove_many(p, m.cards)
            p.melds.append(m)
            state.fresh_melds.add((seat, len(p.melds) - 1))
            laid += m.cards
        GameEngine._mark_placed_if_taken(state, laid)
        p.opened = True
        state.opened_this_turn = True
        state.barrier = max(state.barrier, total + 1)
        p.sort_hand()
        state.log.append(f"{_P(seat)} OPENS in one shot for {total} pts "
                         f"({len(melds)} meld(s)); baraj -> {state.barrier}.")

    @staticmethod
    def _do_open_pairs_with(state: GameState, action: OpenPairsWith) -> None:
        seat = state.to_act
        p = state.players[seat]
        options = pairs_opening_options(Counter(p.hand),
                                        forced_card=GameEngine._forced_card(state, seat))
        pairs, meld = options[action.option_index]
        laid: list[Card] = []
        for pr in pairs:
            GameEngine._remove_many(p, pr.cards)
            p.pairs.append(pr)
            state.fresh_pairs.add((seat, len(p.pairs) - 1))
            laid += pr.cards
        if meld is not None:
            GameEngine._remove_many(p, meld.cards)
            p.melds.append(meld)
            state.fresh_melds.add((seat, len(p.melds) - 1))
            laid += meld.cards
        GameEngine._mark_placed_if_taken(state, laid)
        p.opened = True
        state.opened_this_turn = True
        p.sort_hand()
        state.log.append(f"{_P(seat)} OPENS double with {len(pairs)} pair(s)"
                         f"{' + 1 meld' if meld else ''}.")

    @staticmethod
    def _do_lay_meld(state: GameState, action: LayMeld) -> None:
        seat = state.to_act
        p = state.players[seat]
        meld = enumerate_melds(Counter(p.hand))[action.meld_index]
        GameEngine._remove_many(p, meld.cards)
        p.melds.append(meld)
        state.fresh_melds.add((seat, len(p.melds) - 1))
        GameEngine._mark_placed_if_taken(state, meld.cards)
        p.sort_hand()
        state.log.append(f"{_P(seat)} lays a meld [{meld.describe()}] ({meld.value()} pts).")

    @staticmethod
    def _do_lay_pair(state: GameState, action: LayPair) -> None:
        seat = state.to_act
        p = state.players[seat]
        hand = Counter(p.hand)
        pair = Pair(action.card, with_joker=(hand[action.card] < 2))
        GameEngine._remove_many(p, pair.cards)
        p.pairs.append(pair)
        state.fresh_pairs.add((seat, len(p.pairs) - 1))
        GameEngine._mark_placed_if_taken(state, pair.cards)
        p.sort_hand()
        state.log.append(f"{_P(seat)} lays a pair of {action.card.label}"
                         f"{' (+joker)' if pair.with_joker else ''}.")

    @staticmethod
    def _do_lay_off(state: GameState, action: LayOff) -> None:
        seat = state.to_act
        p = state.players[seat]
        owner = state.players[action.target_player]
        card = action.card
        got_joker = False
        if action.target_pair >= 0:                          # joker pair: card in, joker out
            pr = owner.pairs[action.target_pair]
            assert pr.with_joker and pr.card == card, "illegal pair swap slipped through"
            owner.pairs[action.target_pair] = Pair(card)
            got_joker = True
            where = f"{_P(action.target_player)}'s joker pair"
        else:
            meld = owner.melds[action.target_meld]
            if card.joker:
                new_meld = joker_layoffs(meld)[max(action.end, 0)]
            else:
                new_meld = swap_joker(meld, card)
                got_joker = new_meld is not None
                if new_meld is None:
                    new_meld = layoff_onto(meld, card)
            assert new_meld is not None, "illegal lay-off slipped through"
            owner.melds[action.target_meld] = new_meld
            where = f"{_P(action.target_player)}'s meld"
        GameEngine._remove(p, card)
        if got_joker:
            p.hand.append(Card.make_joker())
            p.known[Card.make_joker()] += 1                  # everyone saw the joker come back
        if state.took_discard and card == state.taken_card:
            state.placed_this_turn = True
        state.laid_off_this_turn = True
        p.sort_hand()
        state.log.append(f"{_P(seat)} lays off {card.label} onto {where}"
                         + (" and takes the joker." if got_joker else "."))

    @staticmethod
    def _do_discard(state: GameState, action: Discard) -> None:
        seat = state.to_act
        p = state.players[seat]
        GameEngine._remove(p, action.card)
        state.discard.append(action.card)
        state.discard_by.append(seat)
        state.last_discarder = seat

        if not p.hand:
            GameEngine._finish(state, seat, action.card)
            return
        state.log.append(f"{_P(seat)} discards {action.card.label}.")
        GameEngine._advance_turn(state)

    # ===================================================================== #
    # Turn flow / termination
    # ===================================================================== #
    @staticmethod
    def _advance_turn(state: GameState) -> None:
        state.to_act = (state.to_act + 1) % state.num_players
        state.phase = "draw"
        state.opened_this_turn = False
        state.took_discard = False
        state.taken_card = None
        state.placed_this_turn = False
        state.drew_stock_this_turn = False
        state.received_card = None
        state.laid_off_this_turn = False
        state.fresh_melds = set()
        state.fresh_pairs = set()
        state.contest_stage = 0
        state.contest_taker = None
        state.contest_discarder = None
        # a player who must draw into an empty stock ends the hand
        if not state.stock:
            GameEngine._end_by_exhaustion(state)

    @staticmethod
    def _finish(state: GameState, finisher: int, last_card: Card) -> None:
        if (state.tur_player == finisher and state.tur_declared
                and last_card.joker and state.opened_this_turn):
            ft = "tur"                            # elden + 2 jokers, x8
        # elden: the whole hand went down this turn as the player's own melds / pairs; laying
        # off onto the table in the same turn makes it a normal finish
        elif state.opened_this_turn and not state.laid_off_this_turn and last_card.joker:
            ft = "elden_joker"                    # x4
        elif state.opened_this_turn and not state.laid_off_this_turn:
            ft = "elden"                          # x2
        else:
            ft = "normal"                         # opened earlier, or laid off this turn: x1
        state.finisher = finisher
        state.finish_type = ft
        state.over = True
        state.log.append(f"{_P(finisher)} FINISHES ({ft}) by discarding {last_card.label}.")
        GameEngine._score_hand(state)

    @staticmethod
    def _end_by_exhaustion(state: GameState) -> None:
        state.over = True
        state.finisher = None
        state.finish_type = "normal"
        state.log.append("Stock exhausted -- hand ends with no finisher.")
        GameEngine._score_hand(state)

    @staticmethod
    def _score_hand(state: GameState) -> None:
        mult = FINISH_MULTIPLIER[state.finish_type]
        finisher = state.finisher
        fin_double = finisher is not None and state.players[finisher].is_double
        lines = []
        for seat, p in enumerate(state.players):
            if finisher is not None and seat == finisher:
                lines.append(f"{_P(seat)}: 0 (finisher)")
                continue
            base = p.hand_penalty() if p.opened else 100
            penalty = base * mult * (2 if fin_double else 1) * (2 if p.is_double else 1)
            p.score += penalty
            lines.append(f"{_P(seat)}: +{penalty} (total {p.score})")
        state.log.append("Scoring -- " + "; ".join(lines))

    # ===================================================================== #
    # Convenience for agents / GUI
    # ===================================================================== #
    @staticmethod
    def legal_action_dicts(state: GameState) -> list[dict]:
        out = []
        for a in GameEngine.legal_actions(state):
            d = a.to_dict()
            d["label"] = a.label()
            out.append(d)
        return out
