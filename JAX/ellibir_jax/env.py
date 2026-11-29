"""EllibirEnv: the 51 (Elli Bir) environment as a pure, fixed-shape JAX state machine.

`init` and `step` return a State whose `legal_action_mask`, `current_player` and PLAY
candidates (`cand_*`) describe the position. Fast rollouts call the lean `_transition` and then
`refresh` (or `batch_refresh`) once per step. `_transition` never applies an action the stored
mask forbids: `legalize` replaces it with the lowest legal action.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import tables
from . import candidates as cand
from . import goout
from . import jokers as jk
from . import observation as _obs
from .action import (
    A_DRAW, A_TAKE_DISCARD, A_DECLARE_DOUBLE, A_DECLARE_TUR, A_REVEAL_GOSTERGE,
    A_ALLOW, A_BLOCK, A_COUNTER, A_DECLINE, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE,
    NUM_ACTIONS, N_SLOTS,
)
from .state import State, K, JOKER, M, MAX_MELDS, DECK_N, FINISH_MULT, MAX_LAID, LOOK_N

# ---- static rule tables (jnp) ------------------------------------------- #
_T = tables.as_jax()
MELD_CARDS = _T["MELD_CARDS"]
MELD_VALUE = _T["MELD_VALUE"]
MELD_SIZE = _T["MELD_SIZE"]
LAYOFF = _T["LAYOFF"]
PENALTY = _T["PENALTY"]
DECK_BASE = jnp.asarray(np.tile(np.arange(K, dtype=np.int32), 2))  # 106 kind ids
_NOT_JOKER = jnp.arange(K) != JOKER
_max_pairs = cand.max_pairs                                       # re-export (shaping, heuristics)


def meld_fits(cards: jax.Array) -> jax.Array:
    """[M] bool: meld type m fits the multiset `cards` (exact; the full A..A run needs both aces).
    The hot paths use `candidates.hand_melds` instead (no scan over all M types)."""
    return (MELD_CARDS <= cards[None, :]).all(axis=1)


def _counts(kinds: jax.Array) -> jax.Array:
    return jnp.zeros((K,), jnp.int32).at[kinds].add(1)


def _onehot(k, n=K, dtype=jnp.int32):
    return jax.nn.one_hot(jnp.maximum(k, 0), n, dtype=dtype) * (k >= 0)


class EllibirEnv:
    """A 51 environment for a fixed (static) number of players."""

    def __init__(self, num_players: int = 3):
        assert 2 <= num_players <= 4
        self.P = num_players
        self.deal_count = 14 * num_players + 1
        self.stock_size = DECK_N - self.deal_count

    # ------------------------------------------------------------------ #
    # init / deal
    # ------------------------------------------------------------------ #
    def init(self, key: jax.Array) -> State:
        return self.refresh(self._deal(key))

    def _deal(self, key: jax.Array, dealer=0, deck=None) -> State:
        """Raw deal (no mask / candidates yet -- call `refresh`). `dealer` rotates in match play;
        the seat after the dealer starts with the extra (15th) card. `deck` (a permutation of the
        106 kinds) replaces the shuffle -- curriculum deals arrange one, so cards are conserved."""
        P = self.P
        key, sub = jax.random.split(key)
        if deck is None:
            deck = jax.random.permutation(sub, DECK_BASE)
        dealt = deck[self.stock_size:]                 # dealt from the top; deck[0] stays the bottom
        hands = jnp.zeros((P, K), jnp.int32)
        for p in range(P):
            hands = hands.at[p].add(_counts(dealt[p * 14:(p + 1) * 14]))
        extra = dealt[14 * P]
        starter = (dealer + 1) % P                     # dealer 0 -> starter 1
        hands = hands.at[starter, extra].add(1)
        known = jnp.zeros((P, K), jnp.int32).at[starter, extra].add(1)
        # a joker gosterge goes face up to the dealer -- the seat before
        # the starter -- in place of their 14th card; that card stays in the stock as its bottom
        # (a hidden card), so the stock keeps its length and there is no gosterge this hand
        jg = deck[0] == JOKER
        d14 = self.stock_size + dealer * 14 + 13       # the dealer's 14th dealt card
        c14 = deck[d14]
        hands = jnp.where(jg, hands.at[dealer, c14].add(-1).at[dealer, JOKER].add(1), hands)
        known = jnp.where(jg, known.at[dealer, JOKER].add(1), known)
        deck = jnp.where(jg, deck.at[0].set(c14).at[d14].set(JOKER), deck)
        zP = jnp.zeros((P,), bool)
        return State(
            current_player=jnp.int32(starter),
            legal_action_mask=jnp.zeros(NUM_ACTIONS, jnp.bool_),
            rewards=jnp.zeros((P,), jnp.float32),
            terminated=jnp.bool_(False), truncated=jnp.bool_(False), step_count=jnp.int32(0),
            key=key, deck=deck, stock_top=jnp.int32(self.stock_size - 1),
            discard=jnp.full((DECK_N,), -1, jnp.int32), discard_owner=jnp.full((DECK_N,), -1, jnp.int32),
            discard_len=jnp.int32(0), last_discarder=jnp.int32(-1), locked_discard_index=jnp.int32(-1),
            gosterge=jnp.where(jg, -1, deck[0]), gosterge_available=~jg, gosterge_revealed=zP,
            gosterge_joker=jnp.where(jg, dealer, -1),
            hands=hands, known=known, opened=zP, is_double=zP,
            score=jnp.zeros((P,), jnp.int32),
            meld_ids=jnp.full((P, MAX_MELDS), -1, jnp.int32), meld_count=jnp.zeros((P,), jnp.int32),
            meld_fresh=jnp.zeros((P, MAX_MELDS), bool),
            go_table=jnp.full((P * MAX_MELDS,), -1, jnp.int32),
            go_pair_cards=jnp.zeros((P, K), jnp.int32),
            pair_count=jnp.zeros((P,), jnp.int32), pair_cards=jnp.zeros((P, K), jnp.int32),
            drew_stock_ever=zP, pickups_double=jnp.zeros((P,), jnp.int32),
            turns=jnp.zeros((P,), jnp.int32), last_disc=jnp.full((P,), -1, jnp.int32),
            last_disc_fresh=zP, fed=jnp.zeros((P, P), jnp.int32),
            match_score=jnp.zeros((P,), jnp.int32), hands_left=jnp.int32(11),
            to_act=jnp.int32(starter), phase=jnp.int32(1),   # the starter begins in the table phase
            barrier=jnp.int32(51), double_declared=jnp.bool_(False),
            opened_this_turn=jnp.bool_(False), drew_stock_this_turn=jnp.bool_(False),
            received_card=jnp.int32(-1), tur_declared=jnp.bool_(False), tur_player=jnp.int32(-1),
            tur_waits=jnp.zeros((K,), bool),
            took_discard=jnp.bool_(False), taken_card=jnp.int32(-1), taken_from=jnp.int32(-1),
            placed_this_turn=jnp.bool_(False), contest_stage=jnp.int32(0),
            contest_taker=jnp.int32(-1), contest_discarder=jnp.int32(-1),
            finisher=jnp.int32(-1), finish_type=jnp.int32(0), dealer=jnp.int32(dealer),
        )

    # ------------------------------------------------------------------ #
    # refresh: candidates + mask + actor for the current position
    # ------------------------------------------------------------------ #
    def _actor(self, s: State) -> jax.Array:
        return jnp.where(s.contest_stage == 1, s.contest_discarder,
                         jnp.where(s.contest_stage == 2, s.contest_taker, s.to_act))

    def _works(self, s: State) -> jax.Array:
        """[K] cards the table takes: işlek naturals (a lay-off onto a meld, or a swap for a table
        joker -- runs, 4-card sets, joker pairs) and the joker if a meld has a spot for it."""
        return jk.islek(s.meld_ids, s.pair_cards).at[JOKER].set(jk.joker_spots(s.meld_ids))

    def _lay_ids(self, s: State) -> jax.Array:
        """meld_ids as lay-off targets: nobody lays off onto a meld laid this turn (one turn
        later it is fine)."""
        return jnp.where(s.meld_fresh, -1, s.meld_ids)

    def _lay_pc(self, s: State) -> jax.Array:
        """pair_cards as lay-off targets: the pairs the seat on turn laid this turn are left out."""
        to = s.to_act
        fresh = s.pair_fresh.at[JOKER].set(False)
        return s.pair_cards.at[to].set(jnp.where(fresh, 0, s.pair_cards[to]))

    def _lay_works(self, s: State) -> jax.Array:
        """[K] what the seat on turn may lay off now (`_works` minus this turn's own melds/pairs)."""
        ids = self._lay_ids(s)
        return jk.islek(ids, self._lay_pc(s)).at[JOKER].set(jk.joker_spots(ids))

    def _joker_pairs(self, s: State, pc=None):
        """Up to 2 joker pairs on the table (there are only 2 jokers): (kind [2], owner [2]), -1 = none."""
        jp = jk.joker_pairs(s.pair_cards if pc is None else pc).reshape(-1)  # [P * 52]
        idx = jnp.nonzero(jp, size=2, fill_value=-1)[0]
        return jnp.where(idx >= 0, idx % JOKER, -1), jnp.where(idx >= 0, idx // JOKER, -1)

    def _swappable(self, s: State) -> jax.Array:
        """[K] naturals that would swap a table joker out (the hand keeps its size)."""
        ids = self._lay_ids(s).reshape(-1)
        row = jnp.where(ids >= 0, ids, jk.NM)
        sw = (jk.SWAP[row] >= 0).any(0) | jnp.concatenate(
            [jk.joker_pairs(self._lay_pc(s)).any(0), jnp.zeros((1,), bool)])
        return sw.at[JOKER].set(False)

    def _tur_wait(self, s: State, seat) -> jax.Array:
        return s.tur_declared & (s.tur_player == seat)

    def _swap_ok(self, s: State, seat) -> jax.Array:
        """The gösterge pair is folded into this seat's pairs laydowns: a
        declared double who showed the gösterge (only possible before their first stock draw)
        may swap it in any time while it is still the stock bottom -- best at the pairs opening,
        where it is a free pair."""
        return (s.is_double[seat] & s.gosterge_revealed[seat] & s.gosterge_available
                & (s.stock_top >= 0) & (s.hands[seat, jnp.maximum(s.gosterge, 0)] >= 1))

    # exact go-out search inputs: the table phase checks the hand itself; before drawing it
    # checks the hand + the top discard (could I go out by taking it?)
    def _go_inputs(self, s: State):
        to = s.to_act
        h = s.hands[to]
        works = self._works(s)
        has_top = s.discard_len > 0
        top = jnp.where(has_top, s.discard[jnp.maximum(s.discard_len - 1, 0)], 0)
        take = self._take_legal(s, works)
        draw = s.phase == 0
        tur_wait = self._tur_wait(s, to)
        swap = self._swap_ok(s, to) & ~tur_wait
        g = jnp.maximum(s.gosterge, 0)
        X = h + jnp.where(draw & take, _onehot(top), 0) + jnp.where(swap, _onehot(g), 0)
        jp_kind, jp_owner = self._joker_pairs(s, self._lay_pc(s))
        dbl = s.is_double[to]
        inp = dict(X=X, table=self._lay_ids(s).reshape(-1), opened=s.opened[to], dbl=dbl,
                   barrier=s.barrier, pend=jnp.where(draw, take, s.took_discard & ~s.placed_this_turn),
                   tc=jnp.where(draw, jnp.where(take, top, -1), s.taken_card), tur=tur_wait, swap=swap,
                   g=g, meld_count=s.meld_count[to], jp_kind=jp_kind, jp_owner=jp_owner,
                   lay_budget=jnp.where(dbl, 1 - s.laid_off_this_turn.astype(jnp.int32), 99),
                   elden_ok=(~s.opened[to] | s.opened_this_turn) & ~s.laid_off_this_turn)
        need = ~s.terminated & (s.contest_stage == 0) & (~draw | take)
        return inp, need

    def refresh(self, s: State) -> State:
        inp, need = self._go_inputs(s)
        go = goout.solve(**inp)
        go = jax.lax.cond(go["overflow"], lambda: goout.solve(**inp, cap=goout.CAP_BIG), lambda: go)
        go = dict(go, found=go["found"] & need, tur=go["tur"] & need)
        return self._refresh_with(s, go)

    def batch_refresh(self, s: State, chunk_frac: float = 0.25) -> State:
        """`refresh` over a batch of states: the exact go-out search runs only for the positions
        that pass its cheap pre-check (packed into chunks); the rest of refresh is vmapped."""
        inp, need = jax.vmap(self._go_inputs)(s)
        need = need & jax.vmap(lambda x: goout.root_ok(**x))(inp)
        B = need.shape[0]
        go = goout.solve_batch(inp, need, max(1, int(B * chunk_frac)))
        # the rare positions that overflow the fast pass are re-run with a 16x larger frontier
        redo = need & go["overflow"]
        big = goout.solve_batch(inp, redo, max(1, B // 64), cap=goout.CAP_BIG)
        go = jax.tree.map(lambda a, b: jnp.where(redo.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), go, big)
        go = dict(go, found=go["found"] & need, tur=go["tur"] & need)
        return jax.vmap(self._refresh_with)(s, go)

    def _refresh_with(self, s: State, go) -> State:
        to = s.to_act
        h = s.hands[to]
        opened, dbl = s.opened[to], s.is_double[to]
        works = self._works(s)
        pending = s.took_discard & ~s.placed_this_turn
        dead = _obs.dead_counts(s, to)
        unseen = jnp.clip(2 - h - dead, 0, 2)
        tur_wait = self._tur_wait(s, to)
        table_phase = s.phase == 1
        c = cand.generate(
            h, opened=opened, dbl=dbl, barrier=s.barrier, pend_closed=pending & ~opened & ~dbl,
            tc=s.taken_card, works=works, unseen=unseen, tur_wait=tur_wait,
            swap_ok=self._swap_ok(s, to), gosterge=s.gosterge, meld_count=s.meld_count[to],
            go=go, use_go=table_phase)
        # option (b): a closed player who can go out is only offered the go-outs
        any_go = (c["valid"] & c["goes_out"]).any()
        valid = jnp.where(~opened & any_go, c["valid"] & c["goes_out"], c["valid"])
        # an elden go-out that keeps the joker for the last discard (x4) strictly beats the same
        # finish with the joker in a meld (x2) -- the hand ends either way -- so when one exists
        # (the exact search prefers it), the joker-burning go-outs are not offered
        jlast = c["feat"][:, K + 5] > 0.5
        jlast = jlast & ~c["layoff"]                     # laying off makes it a normal finish
        elden_now = (~opened | s.opened_this_turn) & ~s.laid_off_this_turn
        any_jl = (valid & c["goes_out"] & jlast).any()
        valid = jnp.where(elden_now & any_jl, valid & (~c["goes_out"] | jlast), valid)
        tur_ok = (~opened & (h[JOKER] >= 2) & ~s.tur_declared & go["tur"] & table_phase)
        top = s.discard[jnp.maximum(s.discard_len - 1, 0)]
        has_top = s.discard_len > 0
        topk = jnp.where(has_top, top, 0)
        gpair = (s.gosterge_available & (s.gosterge_revealed[to] | ~s.drew_stock_ever[to])
                 & (h[jnp.maximum(s.gosterge, 0)] >= 1)).astype(jnp.int32)   # shown / still showable
        look = jnp.stack([
            c["best_open"] / 100.0,
            c["can_open"].astype(jnp.float32),
            (has_top & cand.greedy_open_with(h, topk, s.barrier)).astype(jnp.float32),
            jnp.maximum(s.barrier - c["best_any"], 0) / 100.0,
            (cand.max_pairs(h)[0] + gpair) / 7.0,
            jnp.where(has_top, cand.max_pairs(h.at[topk].add(1))[0], 0) / 7.0,
            jnp.where(valid, c["isler"], 0).max() / 16.0,
            (h * works).sum() / 15.0,
            go["found"].astype(jnp.float32),
        ]).astype(jnp.float32)
        s2 = s.replace(cand_valid=valid, cand_melds=c["melds"], cand_pairs=c["pairs"],
                       cand_swap=c["swap"] & valid, cand_give=c["give"], cand_layoff=c["layoff"],
                       cand_feat=c["feat"] * valid[:, None], tur_ok=tur_ok,
                       tur_wait_cand=jnp.where(table_phase, go["waits"], s.tur_wait_cand),
                       go_lay=go["lay"],
                       go_table=jnp.where(go["found"] & ~s.meld_fresh.reshape(-1), go["table_after"],
                                          s.meld_ids.reshape(-1)),
                       go_left=jnp.where(go["found"], go["left"], -1),
                       go_pair_cards=self._pairs_after(s, go["pair_swaps"]),
                       look=look)
        mask = self._mask(s2, works)
        mask = jnp.where(s2.terminated, jnp.ones((NUM_ACTIONS,), bool), mask)
        return s2.replace(legal_action_mask=mask, current_player=self._actor(s2))

    def _pairs_after(self, s: State, swaps) -> jax.Array:
        """pair_cards after the go-out's joker-pair swaps (the card goes in, the joker comes out)."""
        kind, owner = self._joker_pairs(s, self._lay_pc(s))
        pc = s.pair_cards
        for i in range(2):
            do = swaps[i] & (kind[i] >= 0)
            o, k = jnp.maximum(owner[i], 0), jnp.maximum(kind[i], 0)
            pc = jnp.where(do, pc.at[o, k].add(1).at[o, JOKER].add(-1), pc)
        return pc

    def _take_legal(self, s: State, works: jax.Array) -> jax.Array:
        """TAKE_DISCARD is legal for the seat on turn (before objections)."""
        to = s.to_act
        dbl, opened = s.is_double[to], s.opened[to]
        has_top = s.discard_len > 0
        top_i = jnp.maximum(s.discard_len - 1, 0)
        top = s.discard[top_i]
        top_works = has_top & works[jnp.where(has_top, top, 0)]
        can_request = jnp.where(dbl, True, jnp.where(opened, top_works, True))
        top_locked = (s.locked_discard_index >= 0) & (s.locked_discard_index == s.discard_len - 1)
        owner = s.discard_owner[top_i]
        from_double = has_top & (owner >= 0) & s.is_double[jnp.maximum(owner, 0)]
        take_legal = ((s.stock_top >= 0) & has_top & can_request & ~top_locked
                      & (dbl | ~from_double))                       # normal never takes a double's card
        return take_legal & jnp.where(self._tur_wait(s, to), s.tur_waits[jnp.where(has_top, top, 0)], True)

    # ------------------------------------------------------------------ #
    # legal action mask (reads the candidates refresh just stored)
    # ------------------------------------------------------------------ #
    def _mask(self, s: State, works: jax.Array) -> jax.Array:
        to = s.to_act
        hand = s.hands[to]
        hand_size = hand.sum()
        dbl, opened = s.is_double[to], s.opened[to]
        tur_wait = self._tur_wait(s, to)
        tc = jnp.maximum(s.taken_card, 0)
        pending = s.took_discard & ~s.placed_this_turn

        # ---- draw phase: draw / take / declare double / reveal ----
        take_legal = self._take_legal(s, works)
        declare_double_ok = ~opened & ~dbl & ~tur_wait
        g = jnp.maximum(s.gosterge, 0)
        reveal_ok = (s.gosterge_available & ~s.gosterge_revealed[to] & ~s.drew_stock_ever[to]
                     & (hand[g] >= 1) & ~tur_wait)

        # ---- table phase ----
        play = s.cand_valid
        swappable = self._swappable(s)
        lay_works = self._lay_works(s)
        lay_cards = (lay_works & (hand > 0) & opened & ((hand_size >= 2) | swappable) & ~tur_wait
                     & ~(dbl & s.laid_off_this_turn))                 # a double lays off once a turn
        base = hand > 0
        islek = works.at[JOKER].set(False)
        f1 = base & ~islek                                           # nobody throws an işlek card
        f1 = jnp.where(f1.any(), f1, base)                           # ...waived if every card is işlek
        taken_protect = jnp.arange(K) != jnp.where(s.took_discard, s.taken_card, -1)
        f2 = f1 & _NOT_JOKER & taken_protect
        f2 = jnp.where(f2.any(), f2, f1)
        discard_legal = jnp.where(hand_size == 1, base, f2)
        # the taken card must be used: closed normal -> open WITH it or declare double;
        # opened -> while it can still go down (lay-off / a laydown using it)
        tc_lay = opened & (hand_size >= 2) & lay_works[tc] & (hand[tc] > 0)
        tc_play = (play & (s.cand_feat[:, K + 7] > 0.5)).any()
        must = pending & ((~opened & ~dbl) | (opened & (tc_lay | tc_play)))
        discard_legal = discard_legal & ~((hand_size > 1) & must)
        # tur: the hand is frozen -- finish if the card frees the joker, else throw it back
        tw_disc = (jnp.arange(K) == s.received_card) & base
        tw_any = play.any()
        play_t = jnp.where(tur_wait, play, play)
        disc_t = jnp.where(tur_wait, jnp.where(hand_size == 1, base, tw_disc & ~tw_any), discard_legal)
        lay_t = jnp.where(tur_wait, jnp.zeros((K,), bool), lay_cards)

        # gösterge swap (a double who showed it): A_REVEAL_GOSTERGE in the table phase starts the
        # swap; the next card chosen (a discard index) goes into the gösterge slot, the turn goes on
        idx = jnp.arange(K)
        can_give = (base & _NOT_JOKER & (idx != g)
                    & ~((idx == jnp.where(pending, s.taken_card, -1))))
        swap_start = (self._swap_ok(s, to) & ~tur_wait & ~s.gosterge_swapping & can_give.any())
        none4 = jnp.zeros((4,), bool)
        table = jnp.concatenate([
            jnp.array([False, False]),                                # draw / take
            jnp.reshape(declare_double_ok, (1,)), jnp.reshape(s.tur_ok, (1,)),
            jnp.reshape(reveal_ok | swap_start, (1,)), none4, play_t, lay_t, disc_t])
        give_mask = jnp.zeros((NUM_ACTIONS,), bool).at[DISCARD_BASE:].set(can_give)
        table = jnp.where(s.gosterge_swapping, give_mask, table)
        draw = jnp.concatenate([
            jnp.reshape(s.stock_top >= 0, (1,)), jnp.reshape(take_legal, (1,)),
            jnp.reshape(declare_double_ok, (1,)), jnp.array([False]), jnp.reshape(reveal_ok, (1,)),
            none4, jnp.zeros((N_SLOTS + K + K,), bool)])
        phase_mask = jnp.where(s.phase == 0, draw, table)

        def _onehot2(a, b):
            return jnp.zeros((NUM_ACTIONS,), bool).at[a].set(True).at[b].set(True)
        contest1 = _onehot2(A_ALLOW, A_BLOCK)
        ctaker = jnp.maximum(s.contest_taker, 0)
        can_counter = ~s.opened[ctaker] & ~self._tur_wait(s, ctaker)   # opened / tur takers can't go double
        contest2 = _onehot2(A_COUNTER, A_DECLINE).at[A_COUNTER].set(can_counter)
        result = jnp.where(s.contest_stage == 1, contest1,
                           jnp.where(s.contest_stage == 2, contest2, phase_mask))
        disc_fallback = jnp.zeros((NUM_ACTIONS,), bool).at[DISCARD_BASE:].set(hand > 0)
        return jnp.where(result.any(), result, disc_fallback)

    # back-compat names (old call sites)
    def _exposed_mask(self, s: State) -> jax.Array:
        return self.refresh(s).legal_action_mask

    def legal_action_mask(self, s: State) -> jax.Array:
        return self.refresh(s).legal_action_mask

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    def legalize(self, s: State, action: jax.Array) -> jax.Array:
        """The action `_transition` applies: `action` if the stored mask allows it, else the
        lowest-index legal action (an unpopulated all-False mask is unchecked)."""
        action = jnp.asarray(action, jnp.int32)
        mask = s.legal_action_mask
        in_range = (action >= 0) & (action < NUM_ACTIONS)
        ok = (in_range & mask[jnp.clip(action, 0, NUM_ACTIONS - 1)]) | (~mask.any())
        return jnp.where(ok, action, jnp.argmax(mask).astype(jnp.int32))

    def step(self, s: State, action: jax.Array) -> State:
        return self.refresh(self._transition(s, action))

    def _transition(self, s: State, action: jax.Array) -> State:
        action = self.legalize(s, action)
        live = s.replace(rewards=jnp.zeros_like(s.rewards))
        idx = ((action == A_TAKE_DISCARD) * 1 + (action == A_DECLARE_DOUBLE) * 2
               + (action == A_DECLARE_TUR) * 3 + (action == A_REVEAL_GOSTERGE) * 4
               + (action == A_ALLOW) * 5 + (action == A_BLOCK) * 6 + (action == A_COUNTER) * 7
               + (action == A_DECLINE) * 8
               + ((action >= PLAY_BASE) & (action < LAYOFF_BASE)) * 9
               + ((action >= LAYOFF_BASE) & (action < DISCARD_BASE)) * 10
               + (action >= DISCARD_BASE) * 11).astype(jnp.int32)
        nxt = jax.lax.switch(
            idx, [self._do_draw, self._do_take_discard, self._do_declare_double,
                  self._do_declare_tur, self._do_reveal_gosterge, self._do_allow, self._do_block,
                  self._do_counter, self._do_decline, self._do_play, self._do_layoff,
                  self._do_discard], live, action)
        nxt = nxt.replace(step_count=s.step_count + 1)
        return jax.tree_util.tree_map(lambda old, new: jnp.where(s.terminated, old, new), s, nxt)

    # ---- helpers --------------------------------------------------------
    def _draw_stock_for(self, s: State, seat) -> State:
        """Top stock card -> `seat` (table phase). Drawing the last card (the gösterge, or the
        card swapped under it) spends the gösterge."""
        card = s.deck[s.stock_top]
        return s.replace(hands=s.hands.at[seat, card].add(1), stock_top=s.stock_top - 1,
                         phase=jnp.int32(1), drew_stock_this_turn=jnp.bool_(True),
                         drew_stock_ever=s.drew_stock_ever.at[seat].set(True),
                         received_card=card,
                         gosterge_available=s.gosterge_available & (s.stock_top >= 1))

    def _placed(self, s: State, laid: jax.Array, seat):
        """(placed_this_turn, fed) after `seat` lays the cards `laid`: the must-use obligation is
        met only when the taken card itself goes down; that also 'feeds' the discarder."""
        tc = jnp.maximum(s.taken_card, 0)
        newly = s.took_discard & ~s.placed_this_turn & (laid[tc] > 0)
        fed = s.fed.at[jnp.maximum(s.taken_from, 0), seat].add(
            (newly & (s.taken_from >= 0)).astype(jnp.int32))
        return s.placed_this_turn | newly, fed

    # ---- branches -------------------------------------------------------
    def _do_draw(self, s: State, action) -> State:
        return self._draw_stock_for(s, s.to_act)

    def _resolve_take(self, s: State, taker) -> State:
        top_idx = s.discard_len - 1
        c = s.discard[jnp.maximum(top_idx, 0)]
        owner = s.discard_owner[jnp.maximum(top_idx, 0)]
        return s.replace(
            discard=s.discard.at[top_idx].set(-1), discard_len=top_idx,
            hands=s.hands.at[taker, c].add(1), known=s.known.at[taker, c].add(1),
            took_discard=jnp.bool_(True), taken_card=c, taken_from=owner,
            placed_this_turn=jnp.bool_(False), received_card=c, phase=jnp.int32(1),
            pickups_double=s.pickups_double.at[taker].add(s.is_double[taker].astype(jnp.int32)),
            contest_stage=jnp.int32(0), contest_taker=jnp.int32(-1), contest_discarder=jnp.int32(-1))

    def _do_take_discard(self, s: State, action) -> State:
        taker = s.to_act
        d = s.last_discarder
        di = jnp.maximum(d, 0)
        can_block = ((d >= 0) & (d != taker) & ~s.opened[di] & ~s.is_double[di]
                     & ~s.is_double[taker] & ~self._tur_wait(s, d))
        return jax.lax.cond(
            can_block,
            lambda st: st.replace(contest_stage=jnp.int32(1), contest_taker=taker, contest_discarder=d),
            lambda st: self._resolve_take(st, taker), s)

    def _do_allow(self, s: State, action) -> State:
        return self._resolve_take(s, s.contest_taker)

    def _do_block(self, s: State, action) -> State:
        x, y = s.contest_discarder, s.contest_taker
        s2 = s.replace(is_double=s.is_double.at[x].set(True), double_declared=jnp.bool_(True),
                       barrier=jnp.maximum(s.barrier, 101))
        return jax.lax.cond(s2.is_double[y], lambda st: self._resolve_take(st, y),
                            lambda st: st.replace(contest_stage=jnp.int32(2)), s2)

    def _do_counter(self, s: State, action) -> State:
        y = s.contest_taker
        s2 = s.replace(is_double=s.is_double.at[y].set(True), double_declared=jnp.bool_(True),
                       barrier=jnp.maximum(s.barrier, 101))
        return self._resolve_take(s2, y)

    def _do_decline(self, s: State, action) -> State:
        y = s.contest_taker
        s2 = s.replace(contest_stage=jnp.int32(0), contest_taker=jnp.int32(-1),
                       contest_discarder=jnp.int32(-1))
        return jax.lax.cond(s2.stock_top >= 0, lambda st: self._draw_stock_for(st, y),
                            lambda st: self._score(st, jnp.int32(-1), jnp.int32(0)), s2)

    def _do_declare_double(self, s: State, action) -> State:
        to = s.to_act
        # going double after someone else did (not an object / counter, which are about a discard)
        reactive = (s.is_double & (jnp.arange(self.P) != to)).any()
        return s.replace(is_double=s.is_double.at[to].set(True), double_declared=jnp.bool_(True),
                         barrier=jnp.maximum(s.barrier, 101),
                         dbl_reactive_this_turn=reactive,
                         placed_this_turn=jnp.bool_(True))      # a double is never trapped by a take

    def _do_declare_tur(self, s: State, action) -> State:
        """Complete hand + the second joker as the 15th card: discard that joker to declare
        tur (baraj -> max(current, 101)); the hand is then frozen until a card frees the joker."""
        to = s.to_act
        s2 = s.replace(
            hands=s.hands.at[to, JOKER].add(-1),
            known=s.known.at[to, JOKER].add(-(s.known[to, JOKER] > 0).astype(jnp.int32)),
            discard=s.discard.at[s.discard_len].set(JOKER),
            discard_owner=s.discard_owner.at[s.discard_len].set(to),
            discard_len=s.discard_len + 1, last_discarder=to, locked_discard_index=s.discard_len,
            last_disc=s.last_disc.at[to].set(JOKER),
            last_disc_fresh=s.last_disc_fresh.at[to].set(s.received_card == JOKER),
            tur_declared=jnp.bool_(True), tur_player=to, tur_waits=s.tur_wait_cand,
            barrier=jnp.maximum(s.barrier, 101))
        return self._advance(s2)

    def _do_reveal_gosterge(self, s: State, action) -> State:
        """Show the gösterge duplicate -- or, already shown (a double in its table phase), start
        the swap: the next card picked goes into the gösterge slot."""
        to = s.to_act
        g = jnp.maximum(s.gosterge, 0)
        swap = s.gosterge_revealed[to] & (s.phase == 1)
        known_to = jnp.minimum(s.known[to].at[g].add(1), s.hands[to])
        return s.replace(known=jnp.where(swap, s.known, s.known.at[to].set(known_to)),
                         gosterge_revealed=s.gosterge_revealed.at[to].set(True),
                         gosterge_swapping=swap)

    def _give_gosterge(self, s: State, c) -> State:
        """The gösterge swap: card c goes face-up into the gösterge slot (the new stock bottom --
        it is still the last card drawn), the gösterge comes to hand. The turn goes on."""
        to = s.to_act
        g = jnp.maximum(s.gosterge, 0)
        hands = s.hands.at[to, c].add(-1).at[to, g].add(1)
        known = s.known.at[to, c].add(-(s.known[to, c] > 0).astype(jnp.int32)).at[to, g].add(1)
        return s.replace(hands=hands, known=jnp.minimum(known, hands), deck=s.deck.at[0].set(c),
                         gosterge_available=jnp.bool_(False), gosterge_swapping=jnp.bool_(False),
                         gosterge_swapped_by=to, gosterge_swap_turn=s.turns[to])

    def _do_play(self, s: State, action) -> State:
        """Lay down candidate `i`: (gösterge swap) -> melds -> pairs -> (go-out lay-offs)."""
        i = action - PLAY_BASE
        to = s.to_act
        h0 = s.hands[to]
        sw = s.cand_swap[i]
        give = jnp.maximum(s.cand_give[i], 0)
        g = jnp.maximum(s.gosterge, 0)
        h = jnp.where(sw, h0 - _onehot(give) + _onehot(g), h0)
        deck = jnp.where(sw, s.deck.at[0].set(give), s.deck)
        known_to = jnp.where(sw, s.known[to].at[g].add(1), s.known[to])

        new = s.cand_melds[i]                                         # [4]
        laid = jnp.zeros((K,), jnp.int32)
        pts = jnp.int32(0)
        for j in range(MAX_LAID):
            v = new[j] >= 0
            laid = laid + MELD_CARDS[jnp.maximum(new[j], 0)].astype(jnp.int32) * v
            pts = pts + MELD_VALUE[jnp.maximum(new[j], 0)] * v
        pairs = s.cand_pairs[i]
        h = h - laid - pairs
        # the exact go-out (slot 0) also lays off onto the table, as planned by goout.solve
        do_lo = s.cand_layoff[i]
        h_end = jnp.where(do_lo, _onehot(jnp.maximum(s.go_left, 0)), h)
        meld_ids = jnp.where(do_lo, s.go_table, s.meld_ids.reshape(-1)).reshape(s.meld_ids.shape)
        new_after = new
        base_pairs = jnp.where(do_lo, s.go_pair_cards, s.pair_cards)
        row, mc = meld_ids[to], s.meld_count[to]
        frow = s.meld_fresh[to]
        for j in range(MAX_LAID):
            v = new_after[j] >= 0
            row = jnp.where(v, row.at[mc].set(new_after[j]), row)
            frow = jnp.where(v, frow.at[mc].set(True), frow)
            mc = mc + v.astype(jnp.int32)
        meld_ids = meld_ids.at[to].set(row)

        first_open = ~s.opened[to]
        normal = ~s.is_double[to]
        placed, fed = self._placed(s, laid + pairs + jnp.where(do_lo, s.go_lay, 0), to)
        n_pairs = (pairs[:JOKER] > 0).sum()
        return s.replace(
            hands=s.hands.at[to].set(h_end), deck=deck,
            gosterge_available=s.gosterge_available & ~sw,
            gosterge_swapped_by=jnp.where(sw, to, s.gosterge_swapped_by),     # the go-out's folded swap
            gosterge_swap_turn=jnp.where(sw, s.turns[to], s.gosterge_swap_turn),
            known=s.known.at[to].set(jnp.minimum(known_to, h_end)),
            meld_ids=meld_ids, meld_count=s.meld_count.at[to].set(mc),
            meld_fresh=s.meld_fresh.at[to].set(frow),
            pair_fresh=s.pair_fresh | ((pairs > 0) & _NOT_JOKER),
            pair_count=s.pair_count.at[to].add(n_pairs), pair_cards=base_pairs.at[to].add(pairs),
            opened=s.opened.at[to].set(True), opened_this_turn=s.opened_this_turn | first_open,
            barrier=jnp.where(first_open & normal, jnp.maximum(s.barrier, pts + 1), s.barrier),
            laid_off_this_turn=s.laid_off_this_turn | do_lo,
            placed_this_turn=placed, fed=fed)

    def _do_layoff(self, s: State, action) -> State:
        """Lay off card c: a natural that a table joker stands for swaps
        it out (the joker comes to hand -- a run's joker cell, a 4-card set's missing suit, a
        joker pair's card); otherwise it extends a meld. A joker goes onto the run end / triplet
        where the hand can keep going (else the high end). Counts as the turn's lay-off."""
        c = action - LAYOFF_BASE
        to = s.to_act
        flat = s.meld_ids.reshape(-1)
        lflat = self._lay_ids(s).reshape(-1)                       # not onto this turn's melds
        row = jnp.where(lflat >= 0, lflat, jk.NM)
        n = flat.shape[0]
        is_j = c == JOKER
        # natural: swap a table joker, a joker pair, or lay off normally
        sw = jk.SWAP[row, jnp.minimum(c, JOKER - 1)]
        jp = jk.joker_pairs(self._lay_pc(s))[:, jnp.minimum(c, JOKER - 1)]
        do_sw = ~is_j & (sw >= 0).any()
        do_jp = ~is_j & ~do_sw & jp.any()
        nl = jk.LAYP[row, c]
        # joker: every (slot, end) spot, preferring one the rest of the hand can follow up on
        hand_after = s.hands[to].at[JOKER].add(-1)
        opts = jk.JLAY[row]                                               # [n, 2]
        oc = jnp.where(opts >= 0, opts, jk.NM)
        follow = (((jk.LAYP[oc] >= 0) | (jk.SWAP[oc] >= 0)) & (hand_after > 0)[None, None, :]).any(-1)
        score = jnp.where(opts >= 0, 4 * follow + jnp.array([0, 1])[None, :], -1).reshape(-1)
        jt = jnp.argmax(score)
        target = jnp.where(is_j, jt // 2, jnp.where(do_sw, jnp.argmax(sw >= 0), jnp.argmax(nl >= 0)))
        new_id = jnp.where(is_j, opts.reshape(-1)[jt], jnp.where(do_sw, sw[target], nl[target]))
        flat2 = jnp.where(do_jp, flat, flat.at[target].set(new_id))
        d = jnp.argmax(jp)
        pc = jnp.where(do_jp, s.pair_cards.at[d, c].add(1).at[d, JOKER].add(-1), s.pair_cards)
        gets_joker = do_sw | do_jp
        hands = s.hands.at[to, c].add(-1).at[to, JOKER].add(gets_joker.astype(jnp.int32))
        known = s.known.at[to, c].add(-(s.known[to, c] > 0).astype(jnp.int32))
        known = known.at[to, JOKER].add(gets_joker.astype(jnp.int32))      # everyone saw the joker go
        placed, fed = self._placed(s, _onehot(c), to)
        return s.replace(hands=hands, known=known, meld_ids=flat2.reshape(s.meld_ids.shape),
                         pair_cards=pc, placed_this_turn=placed, fed=fed,
                         laid_off_this_turn=jnp.bool_(True))

    def _do_discard(self, s: State, action) -> State:
        c = action - DISCARD_BASE
        return jax.lax.cond(s.gosterge_swapping, lambda st: self._give_gosterge(st, c),
                            lambda st: self._discard_card(st, c), s)

    def _discard_card(self, s: State, c) -> State:
        to = s.to_act
        hands = s.hands.at[to, c].add(-1)
        base = s.replace(
            hands=hands, known=s.known.at[to, c].add(-(s.known[to, c] > 0).astype(jnp.int32)),
            discard=s.discard.at[s.discard_len].set(c),
            discard_owner=s.discard_owner.at[s.discard_len].set(to),
            discard_len=s.discard_len + 1, last_discarder=to,
            last_disc=s.last_disc.at[to].set(c),
            last_disc_fresh=s.last_disc_fresh.at[to].set(c == s.received_card))
        return jax.lax.cond(hands[to].sum() == 0, lambda st: self._finish(st, c), self._advance, base)

    def _finish(self, s: State, c) -> State:
        is_joker = c == JOKER
        is_tur = self._tur_wait(s, s.to_act) & s.opened_this_turn & is_joker
        # elden: the whole hand went down this turn as the player's own melds / pairs; laying
        # off onto the table in the same turn makes it a normal finish
        elden = s.opened_this_turn & ~s.laid_off_this_turn
        ft = jnp.where(is_tur, 3, jnp.where(elden & is_joker, 2, jnp.where(elden, 1, 0)))
        return self._score(s, s.to_act, ft)

    def _advance(self, s: State) -> State:
        to = s.to_act
        s2 = s.replace(to_act=(to + 1) % self.P, phase=jnp.int32(0), turns=s.turns.at[to].add(1),
                       opened_this_turn=jnp.bool_(False), drew_stock_this_turn=jnp.bool_(False),
                       received_card=jnp.int32(-1), took_discard=jnp.bool_(False),
                       taken_card=jnp.int32(-1), taken_from=jnp.int32(-1),
                       placed_this_turn=jnp.bool_(False), laid_off_this_turn=jnp.bool_(False),
                       dbl_reactive_this_turn=jnp.bool_(False),
                       meld_fresh=jnp.zeros_like(s.meld_fresh), pair_fresh=jnp.zeros_like(s.pair_fresh),
                       gosterge_swapping=jnp.bool_(False),
                       contest_stage=jnp.int32(0),
                       contest_taker=jnp.int32(-1), contest_discarder=jnp.int32(-1))
        return jax.lax.cond(s2.stock_top < 0, lambda st: self._score(st, jnp.int32(-1), jnp.int32(0)),
                            lambda st: st, s2)

    def _score(self, s: State, finisher, finish_type) -> State:
        mult = FINISH_MULT[finish_type]
        hand_pen = (s.hands * PENALTY[None, :]).sum(axis=1)
        base = jnp.where(s.opened, hand_pen, 100)
        fin_double = (finisher >= 0) & s.is_double[jnp.maximum(finisher, 0)]
        penalty = base * mult * jnp.where(fin_double, 2, 1) * jnp.where(s.is_double, 2, 1)
        is_fin = (jnp.arange(self.P) == finisher) & (finisher >= 0)
        add = jnp.where(is_fin, 0, penalty)
        rewards = jnp.where(is_fin, 0.0, -penalty.astype(jnp.float32))
        return s.replace(score=s.score + add, rewards=rewards,
                         terminated=jnp.bool_(True), finisher=finisher, finish_type=finish_type)

    # ------------------------------------------------------------------ #
    # observation
    # ------------------------------------------------------------------ #
    def observe(self, s: State, seat: jax.Array) -> jax.Array:
        return _obs.observe(s, seat)

    def observation(self, s: State, seat: jax.Array) -> jax.Array:
        return _obs.observe(s, seat)


# --------------------------------------------------------------------------- #
# module-level convenience bound to a default 3-player env
# --------------------------------------------------------------------------- #
_ENVS = {3: EllibirEnv(3)}


def _env(num_players: int) -> EllibirEnv:
    if num_players not in _ENVS:
        _ENVS[num_players] = EllibirEnv(num_players)
    return _ENVS[num_players]


def init(key, num_players: int = 3) -> State:
    return _env(num_players).init(key)


def step(s: State, action, num_players: int = 3) -> State:
    return _env(num_players).step(s, action)


def legal_action_mask(s: State, num_players: int = 3) -> jax.Array:
    return _env(num_players).legal_action_mask(s)


def observe(s: State, seat, num_players: int = 3) -> jax.Array:
    return _env(num_players).observe(s, seat)


observation = observe
