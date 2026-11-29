"""Rewards shared by every collector.

* Hand result: the env's -penalty (finisher 0), squashed to -ln(1 + penalty/100) so big losses
  stay ordered but bounded.
* Feeding: a small penalty when an opponent uses my discard (larger if they go out with it).
* Shaping, annealed to 0 by `shape_mult`: potentials for penalty shed, dead cards, a joker held
  while opened and distance to going out; events such as going double with or without pairs,
  skipping an available lay-off, showing the gösterge, gösterge swap timing, feeding a double,
  dealing in, and passing on a x2 finish to aim for x4 / x8 when that is safe.
* Objective terms, never annealed: a win bonus that grows with the penalty the finisher
  inflicts, flat bonuses for elden / elden+joker / tur finishes, and the reactive-double penalty.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import tables, candidates as cand, goout
from .. import observation as obs_mod
from ..action import (A_DECLARE_DOUBLE, A_DECLARE_TUR, A_BLOCK, A_COUNTER, A_REVEAL_GOSTERGE,
                      PLAY_BASE, LAYOFF_BASE, DISCARD_BASE, N_SLOTS)
from ..state import FINISH_MULT

K = tables.K
JOKER = tables.JOKER
PENALTY = jnp.asarray(tables.PENALTY_NP)
MELD_CARDS = cand.MELD_CARDS
MELD_SIZE = cand.MELD_SIZE

SHAPING_DEFAULTS = dict(
    reward_transform="log", reward_mode="absolute", reward_scale=0.01, reward_clip=2.0,
    shape_scale=0.005, double_coef=0.1, double_target=4.0, dead_coef=0.01, pair_grace_turns=6,
    joker_open_coef=0.05, layoff_open_coef=0.02, double_meld_coef=0.01, reveal_coef=0.03,
    unopened_finish_pen=30.0, feed_coef=0.1, feed_cap=0.5,
    win_bonus_coef=0.25, skip_win_coef=0.15, skip_safe_stuck=3, skip_min_stock=8,
    dealin_coef=0.05, isler_throw_coef=0.0, dist_coef=0.01, gosterge_timing_coef=0.1,
    double_unseen_coef=0.02, tur_bonus=0.5, double_elden_bonus=0.4,
    elden_bonus=0.0, elden_joker_bonus=0.0, log_scale=100.0, dumb_double_pen=0.0,
)


def shaping_from_config(cfg) -> dict:
    return {k: getattr(cfg, k, v) for k, v in SHAPING_DEFAULTS.items()}


# --------------------------------------------------------------------------- #
# potentials (one state, one seat)
# --------------------------------------------------------------------------- #
def dead_cards(s, seat, grace_turns):
    """Cards in `seat`'s hand that can no longer be used on its route."""
    h = s.hands[seat]
    unseen = jnp.clip(2 - h - obs_mod.dead_counts(s, seat), 0, 2)
    avail = h + unseen
    ids, ok = cand.hand_melds(avail)
    live_meld = ((MELD_CARDS[ids][:, :JOKER] > 0) & ok[:, None]).any(0)    # in a still-possible meld
    hn = h[:JOKER]
    live_pair = (hn >= 2) | (unseen[:JOKER] >= 1) | (avail[JOKER] > 0)     # twin or a joker still out
    held = hn > 0
    meld_dead = held & ~live_meld
    pair_dead = held & ~live_pair
    pairs_held = hn >= 2
    grace = (s.turns[seat] < grace_turns) | (pairs_held.sum() >= 2)
    undeclared = meld_dead & ~(pairs_held & grace)
    dead = jnp.where(s.is_double[seat], pair_dead, jnp.where(s.opened[seat], meld_dead, undeclared))
    return (dead * hn).sum().astype(jnp.float32)


def _joker_phi(s, seat):
    return -(s.opened[seat] & (s.hands[seat, JOKER] > 0)).astype(jnp.float32)


def _double_meld_phi(s, seat):
    mids = s.meld_ids[seat]
    sizes = jnp.where(mids >= 0, MELD_SIZE[jnp.maximum(mids, 0)], 0)
    term = (sizes >= 4).any().astype(jnp.float32) - (sizes == 3).any().astype(jnp.float32)
    return s.is_double[seat].astype(jnp.float32) * term


def _hand_pen(s, seat):
    return (s.hands[seat] * PENALTY).sum().astype(jnp.float32)


LAYOFF = jnp.asarray(tables.LAYOFF_NP)
JOKER_REPL = jnp.asarray(tables.JOKER_REPL_NP.astype(bool))
MELD_KIND = jnp.asarray(tables.MELD_KIND_NP.astype(jnp.int32))
_RS, _RA, _RB = (jnp.asarray(goout._NP[k][:-1]) for k in ("RUN_SUIT", "RUN_START", "RUN_END"))


def _stuck(s, seat):
    """Cards in `seat`'s hand that can't be melded / paired / laid off at all right now (the exact
    go-out pre-check's over-approximation; 0-1 = could be going out)."""
    h = s.hands[seat]
    tab = jnp.concatenate([s.meld_ids.reshape(-1), jnp.full((goout.OWN,), -1, jnp.int32)])[None]
    f = jnp.zeros((1,), bool)
    dbl, opened = s.is_double[seat], s.opened[seat]
    _, unc, *_r = goout._cover(h[None], tab, f, f, jnp.zeros((1,), jnp.int32), dbl=dbl,
                               meld_ok0=~dbl | (~opened & (s.meld_count[seat] == 0)),
                               allow_lay=jnp.bool_(True), tur=jnp.bool_(False), swap=jnp.bool_(False))
    return unc[0].astype(jnp.float32)


def _danger_stuck(s, seat, P):
    """Fewest stuck cards among `seat`'s opponents (privileged; small = someone is close)."""
    return jnp.min(jnp.stack([_stuck(s, (seat + i) % P) for i in range(1, P)]))


def _card(suit, v):
    return suit * 13 + jnp.where(v == 14, 0, v - 1)


def _joker_waits(melds):
    """[K] cards that would free a joker of these melds: the card it stands for, and for a run
    with a joker at one end the card beyond the other end (the run shifts)."""
    m = jnp.maximum(melds, 0)
    nj = jnp.where(melds >= 0, MELD_CARDS[m, JOKER], 0)
    w = (JOKER_REPL[m] & (nj > 0)[:, None]).any(0)
    isr = (MELD_KIND[m] == 0) & (nj == 1)
    s, a, b = _RS[m], _RA[m], _RB[m]
    j_lo = JOKER_REPL[m, _card(jnp.maximum(s, 0), a)] & isr
    j_hi = JOKER_REPL[m, _card(jnp.maximum(s, 0), jnp.minimum(b, 14))] & isr
    hi = jnp.where(j_lo & (b + 1 <= 14) & ~((a == 1) & (b + 1 == 14)), _card(s, b + 1), K)
    lo = jnp.where(j_hi & (a - 1 >= 1), _card(s, a - 1), K)
    extra = jnp.zeros(K + 1, bool).at[hi].set(True).at[lo].set(True)[:K]
    return w | extra


def _skip_win(s, action, danger, sh):
    """Passing on an available x2 go-out to aim for x4 (joker discard) / x8 (tur), when it is
    reasonable: >= 2 live freeing cards and low danger."""
    to = s.to_act
    h = s.hands[to]
    table = (s.phase == 1) & (s.contest_stage == 0) & ~s.terminated
    closed = ~s.opened[to] & ~s.is_double[to]
    can_go = s.look[8] > 0.5
    slot = jnp.clip(action - PLAY_BASE, 0, N_SLOTS - 1)
    is_play = (action >= PLAY_BASE) & (action < LAYOFF_BASE)
    took_win = is_play & (s.cand_feat[slot, K + 4] > 0.5)
    jlast = (s.cand_valid & (s.cand_feat[:, K + 5] > 0.5) & ~s.cand_layoff).any()
    unseen = jnp.clip(2 - h - obs_mod.dead_counts(s, to), 0, 2)
    live_j = (_joker_waits(s.cand_melds[0]) * unseen).sum()
    joker_case = (h[JOKER] >= 1) & ~jlast & (live_j >= 2) & ~took_win & (action != A_DECLARE_TUR)
    tur_case = (action == A_DECLARE_TUR) & ((s.tur_wait_cand * unseen).sum() >= 2)
    safe = (danger >= sh["skip_safe_stuck"]) & (s.stock_top >= sh["skip_min_stock"])
    return table & closed & can_go & safe & (joker_case | tur_case)


# --------------------------------------------------------------------------- #
# the per-step reward
# --------------------------------------------------------------------------- #
def make_reward_fn(sh: dict):
    """`fn(states, stepped, actions, mask, actor, shape_mult) -> (hand_term [B,P], feed [B,P],
    shaped [B])`. `hand_term` and `feed` are non-zero only where the hand just ended."""
    sh = {**SHAPING_DEFAULTS, **sh}
    vdead = jax.vmap(lambda s, a: dead_cards(s, a, sh["pair_grace_turns"]))
    vjok = jax.vmap(_joker_phi)
    vdmeld = jax.vmap(_double_meld_phi)
    vpen = jax.vmap(_hand_pen)
    vpairs = jax.vmap(lambda h: cand.max_pairs(h)[0])
    vstuck = jax.vmap(_stuck)

    def parts(states, stepped, actions, mask, actor, shape_mult):
        """Every reward component, already scaled: `bp` {name: [B,P]} land on each seat at hand
        end; `b` {name: [B]} go to the acting seat this step. fn() sums them."""
        b = actions.shape[0]
        B = jnp.arange(b)
        done = stepped.terminated
        P = stepped.hands.shape[1]
        bp, sb = {}, {}

        # ---- hand result ----
        pen = -stepped.rewards                                               # [B,P] >= 0, finisher 0
        if sh["unopened_finish_pen"]:
            caught = (~stepped.opened) & (stepped.finisher[:, None] >= 0)
            pen = pen + sh["unopened_finish_pen"] * caught
        if sh["reward_transform"] == "log":
            # -c ln(1 + pen / s), c = ln 2 / ln(1 + 100 / s): a 100-point hand always scores -ln 2.
            # s = 100 (default) is the original; a larger s is closer to linear, i.e. less
            # risk-seeking on big losses (at s = 100 a sure 100 equals a 50/50 of 0 or 300)
            ls = float(sh.get("log_scale", 100.0))
            c = float(np.log(2.0) / np.log1p(100.0 / ls))
            term = (-jnp.log1p(jnp.maximum(pen, 0.0) / 100.0) if ls == 100.0
                    else -c * jnp.log1p(jnp.maximum(pen, 0.0) / ls))
        else:
            term = jnp.clip(-pen * sh["reward_scale"], -sh["reward_clip"], sh["reward_clip"])
        if sh["reward_mode"] == "zero_sum":
            term = term - term.mean(axis=1, keepdims=True)
        bp["hand"] = jnp.where(done[:, None], term, 0.0)
        fin0 = stepped.finisher
        # the big finishes, on top (part of the objective, never annealed): elden (x2), elden +
        # joker (x4), tur (x8) -- the log squash compresses x2/x4/x8 (the win bonus for x8 is only
        # ~2x that of x2), these restore a roughly linear value -- and a double going out in its
        # opening turn (elden / elden + joker / tur) gets `double_elden_bonus` on top
        is_fin0 = (jnp.arange(P)[None, :] == fin0[:, None]) & (fin0[:, None] >= 0)
        fdbl = (fin0 >= 0) & stepped.is_double[jnp.arange(b), jnp.maximum(fin0, 0)]
        ft = stepped.finish_type
        big = (sh["elden_bonus"] * (ft == 1) + sh["elden_joker_bonus"] * (ft == 2)
               + sh["tur_bonus"] * (ft == 3)
               + sh["double_elden_bonus"] * (fdbl & (ft >= 1)))
        bp["big_finish"] = jnp.where(done[:, None] & is_fin0, big[:, None], 0.0)
        bp["win_bonus"] = jnp.zeros_like(term)
        if sh["win_bonus_coef"] and sh["reward_mode"] != "zero_sum":
            is_fin = (jnp.arange(P)[None, :] == fin0[:, None]) & (fin0[:, None] >= 0)
            inflicted = -(jnp.where(is_fin, 0.0, term).sum(1) / (P - 1))            # >= 0
            bp["win_bonus"] = jnp.where(done[:, None] & is_fin, sh["win_bonus_coef"] * inflicted[:, None], 0.0)

        # ---- feeding / deal-in ----
        fin = stepped.finisher
        fin_mult = (FINISH_MULT[stepped.finish_type]
                    * jnp.where((fin >= 0) & stepped.is_double[B, jnp.maximum(fin, 0)], 2, 1))
        mult_to = jnp.where(jnp.arange(P)[None, :] == fin[:, None], fin_mult[:, None], 1)   # [B,P]
        feed_raw = (stepped.fed * mult_to[:, None, :]).sum(-1).astype(jnp.float32)          # [B,P]
        bp["feed"] = jnp.where(done[:, None], -jnp.minimum(sh["feed_coef"] * feed_raw, sh["feed_cap"]), 0.0) * shape_mult
        bp["dealin"] = jnp.zeros_like(term)
        if sh["dealin_coef"]:
            dealt = (done & (fin >= 0) & stepped.took_discard & (stepped.taken_from >= 0)
                     & (stepped.taken_from != fin))
            who = jnp.arange(P)[None, :] == stepped.taken_from[:, None]
            bp["dealin"] = -jnp.where(dealt[:, None] & who, sh["dealin_coef"] * fin_mult[:, None], 0.0) * shape_mult

        # ---- shaping for the acting seat ----
        sb["pen_shed"] = sh["shape_scale"] * (vpen(states, actor) - vpen(stepped, actor))
        if sh["dead_coef"]:
            sb["dead_cards"] = -sh["dead_coef"] * (vdead(stepped, actor) - vdead(states, actor))
        if sh["joker_open_coef"]:
            sb["joker_opened"] = sh["joker_open_coef"] * (vjok(stepped, actor) - vjok(states, actor))
        if sh["double_meld_coef"]:
            sb["double_meld"] = sh["double_meld_coef"] * (vdmeld(stepped, actor) - vdmeld(states, actor))
        hand_a = states.hands[B, actor]
        npairs = vpairs(hand_a)
        is_dd = (actions == A_DECLARE_DOUBLE) | (actions == A_BLOCK) | (actions == A_COUNTER)
        sb["double_decl"] = jnp.where(is_dd, sh["double_coef"] * (npairs - sh["double_target"]), 0.0)
        if sh["layoff_open_coef"]:
            declined = mask[:, LAYOFF_BASE:DISCARD_BASE].any(-1) & (actions >= DISCARD_BASE)
            sb["layoff_declined"] = -sh["layoff_open_coef"] * declined
        if sh["reveal_coef"]:
            # (in the table phase the same action starts a shown double's swap: not a reveal)
            sb["reveal"] = sh["reveal_coef"] * ((actions == A_REVEAL_GOSTERGE) & (npairs >= 1)
                                                & ~states.gosterge_revealed[B, actor])
        if sh["double_unseen_coef"]:
            # feeding a double: discarding a card whose twin is unseen (not in my hand, not dead)
            # when the next seat -- the one who may take it -- is a double: it may complete a pair
            c = jnp.clip(actions - DISCARD_BASE, 0, K - 1)
            disc = (actions >= DISCARD_BASE) & ~states.gosterge_swapping & (hand_a.sum(-1) > 1)
            nxt_dbl = states.is_double[B, (actor + 1) % P]
            dead = jax.vmap(obs_mod.dead_counts)(states, actor)                       # [B, K]
            twin_live = (hand_a[B, c] == 1) & (dead[B, c] == 0) & (c != JOKER)
            sb["double_unseen"] = -sh["double_unseen_coef"] * (disc & nxt_dbl & twin_live)
        if sh["gosterge_timing_coef"]:
            # swap the gösterge when it goes straight down: judged when the swapping turn ends --
            # + if the gösterge pair was laid that turn (or the seat went out), - if it was not
            g = jnp.maximum(states.gosterge, 0)
            ends_turn = (actions >= DISCARD_BASE) & ~states.gosterge_swapping
            swapped_now = ((states.gosterge_swapped_by == actor)
                           & (states.gosterge_swap_turn == states.turns[B, actor]))
            laid = states.pair_cards[B, actor, g] >= 2
            went_out = stepped.terminated & (stepped.finisher == actor)
            sb["gosterge_timing"] = sh["gosterge_timing_coef"] * jnp.where(
                ends_turn & swapped_now, jnp.where(laid | went_out, 1.0, -1.0), 0.0)
        if sh["dist_coef"]:
            sb["distance"] = sh["dist_coef"] * (vstuck(states, actor) - vstuck(stepped, actor))
        if sh["isler_throw_coef"]:
            ids = states.meld_ids.reshape(b, -1)
            works = ((LAYOFF[jnp.maximum(ids, 0)] >= 0) & (ids >= 0)[..., None]).any(1)      # [B, K]
            c = jnp.clip(actions - DISCARD_BASE, 0, K - 1)
            threw = (actions >= DISCARD_BASE) & works[B, c] & states.opened[B, actor] & (hand_a.sum(-1) > 1)
            sb["isler_throw"] = -sh["isler_throw_coef"] * threw
        if sh["skip_win_coef"]:
            danger = jax.vmap(lambda s, a: _danger_stuck(s, a, P))(states, actor)
            skip = jax.vmap(lambda s, a, d: _skip_win(s, a, d, sh))(states, actions, danger)
            sb["skip_win"] = sh["skip_win_coef"] * skip
        sb = {k: jnp.where(states.terminated, 0.0, v.astype(jnp.float32)) * shape_mult for k, v in sb.items()}
        if sh["dumb_double_pen"]:
            # the reactive double: going double after another seat did, "out of
            # nothing" -- the turn ends (its discard) without taking the discard, opening or going
            # out. As a double loser it then usually pays x4 (its x2 times the finisher's double).
            # Judged when the turn ends; part of the objective, never annealed.
            ends_turn = (actions >= DISCARD_BASE) & ~states.gosterge_swapping & (states.contest_stage == 0)
            went_out = stepped.terminated & (stepped.finisher == actor)
            dumb = (states.dbl_reactive_this_turn & ends_turn & ~went_out
                    & ~states.took_discard & ~states.opened_this_turn)
            sb["dumb_double"] = jnp.where(states.terminated, 0.0, -sh["dumb_double_pen"] * dumb.astype(jnp.float32))
        return bp, sb

    def fn(states, stepped, actions, mask, actor, shape_mult):
        bp, sb = parts(states, stepped, actions, mask, actor, shape_mult)
        hand_term = bp["hand"] + bp["win_bonus"] + bp["big_finish"]
        feed = bp["feed"] + bp["dealin"]
        shaped = sum(sb.values())
        return hand_term, feed, shaped

    fn.parts = parts
    return fn


# --------------------------------------------------------------------------- #
# credit assignment
# --------------------------------------------------------------------------- #
def compute_returns(done, term, shaped, actor, value, gamma, gae_lambda, use_gae, arangeB):
    """Per-seat credit assignment over the [T,B] trajectory (backward scan).

    MC (use_gae=False): each decision = its shaped reward + the acting seat's discounted future
    rewards incl. the terminal. GAE: bootstrap off the value head (gamma kept at 1 so the hand
    result isn't discounted away). Returns (returns, valid); for GAE `returns = adv + value`.
    `valid` = the hand completed in-window."""
    batch, P = term.shape[1], term.shape[2]
    # `term` [T,B,P] is each seat's reward arriving at step t: the episode's terminal where `done`,
    # and possibly mid-episode per-seat rewards elsewhere (match mode: a hand's feeding penalty).
    if use_gae:
        def body(carry, x):
            A, vnext, acc, seen = carry
            done_t, term_t, shaped_t, actor_t, value_t = x
            vnext = jnp.where(done_t[:, None], term_t, vnext)
            A = jnp.where(done_t[:, None], 0.0, A)
            acc = jnp.where(done_t[:, None], 0.0, acc + term_t)       # rewards since each seat's next turn
            seen = seen | done_t
            vn_a = jnp.take_along_axis(vnext, actor_t[:, None], 1)[:, 0]
            acc_a = jnp.take_along_axis(acc, actor_t[:, None], 1)[:, 0]
            delta = shaped_t + acc_a + gamma * vn_a - value_t
            A_a = delta + gamma * gae_lambda * jnp.take_along_axis(A, actor_t[:, None], 1)[:, 0]
            A = A.at[arangeB, actor_t].set(A_a)
            vnext = vnext.at[arangeB, actor_t].set(value_t)
            acc = acc.at[arangeB, actor_t].set(0.0)
            return (A, vnext, acc, seen), (A_a + value_t, seen)
        init = (jnp.zeros((batch, P)), jnp.zeros((batch, P)), jnp.zeros((batch, P)),
                jnp.zeros((batch,), bool))
        _, (returns, valid) = jax.lax.scan(body, init, (done, term, shaped, actor, value), reverse=True)
        return returns, valid

    def body(carry, x):
        g, seen = carry
        done_t, term_t, shaped_t, actor_t = x
        g = jnp.where(done_t[:, None], term_t, gamma * g + term_t)
        seen = seen | done_t
        ret_t = shaped_t + jnp.take_along_axis(g, actor_t[:, None], 1)[:, 0]
        g = g.at[arangeB, actor_t].set(ret_t)
        return (g, seen), (ret_t, seen)
    init = (jnp.zeros((batch, P)), jnp.zeros((batch,), bool))
    _, (returns, valid) = jax.lax.scan(body, init, (done, term, shaped, actor), reverse=True)
    return returns, valid
