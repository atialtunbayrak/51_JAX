"""A hand-written "chase the big hand" rule as a per-state action mask.

When a closed hand is close to an elden and a rule row's conditions hold (cards short, live
extensions, stock size, jokers, melds; optionally only while an opponent is double), the mask
keeps the hand closed: no normal opening (go-outs stay), no going double, no taking the
discard, and only discards from outside the hand's best melds. Used for optional imitation in
training (`chase_rule`, `kick_coef`) and by scripts/research/chase_ev.py.

A row is (elden, double, punish, D, O, V, S, Pp, M4, J, NM, veto, Pv, vafter), the chase_ev.py
layout; only the elden fields are used here.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from .. import candidates as cand, observation as obs_mod
from ..action import (A_ALLOW, A_TAKE_DISCARD, A_DECLARE_DOUBLE, A_BLOCK, PLAY_BASE, LAYOFF_BASE,
                      DISCARD_BASE)
from ..state import K

JOKER = K - 1
LAYOFF = jnp.asarray(np.asarray(cand.LAYOFF) > 0)
MELD_SIZE = jnp.asarray(cand.MELD_SIZE)

#: rule sets by name (rows in the chase_ev layout)
RULES = {
    "j1d5": ((1, 0, 0, 5, 0, 0, 30, 0, 0, 1, 2, 0, 0, 0),),
    "combo": ((1, 0, 0, 5, 0, 0, 30, 0, 0, 1, 2, 0, 0, 0),      # joker, 2+ melds, <= 5 short
              (1, 0, 0, 3, 6, 0, 30, 0, 0, 0, 0, 0, 0, 0),      # <= 3 short, 6+ live extensions
              (1, 0, 1, 5, 0, 0, 20, 0, 0, 0, 2, 0, 0, 0)),     # punish a declared double
}


def hand_info(s, seat):
    """What the rule knows about `seat`'s hand (own cards + public information only)."""
    h = s.hands[seat]
    n = h.sum()
    r = cand._normal(h, jnp.bool_(False), jnp.int32(0), jnp.bool_(False), jnp.int32(-1),
                     jnp.zeros(K, jnp.int32), jnp.bool_(False))
    rem = jnp.where(r["valid"], r["rem"], 99.0)
    best = jnp.argmin(rem - 1e-3 * r["pts"])                      # fewest left, then most points
    has = r["valid"].any()
    dist = jnp.where(has, rem[best] + (15 - n) - 1, 99.0)        # cards short of a go-out
    melds = r["melds"][best]
    ext = (LAYOFF[jnp.maximum(melds, 0)] & (melds >= 0)[:, None]).any(0)
    unseen = jnp.clip(2 - h - obs_mod.dead_counts(s, seat), 0, 2)
    outs = jnp.where(has, (ext * unseen).sum(), 0)
    loose = jnp.where(has, r["left"][best], h)
    nat = h[:JOKER]
    pairs = (nat == 2).sum() + h[JOKER]
    single = jnp.concatenate([jnp.where(nat == 2, 0, nat), jnp.zeros(1, h.dtype)])
    ids, ok = cand.hand_melds(single)
    meld4 = (ok & (MELD_SIZE[ids] >= 4)).any()
    return dict(dist=dist.astype(jnp.float32), outs=outs.astype(jnp.float32), loose=loose,
                nmelds=jnp.where(has, r["n_melds"][best], 0.0).astype(jnp.float32),
                jokers=h[JOKER].astype(jnp.float32), best_val=r["best_any"].astype(jnp.float32),
                pairs=pairs.astype(jnp.float32), meld4=meld4)


def rule_mask(s, actor, rows):
    """(fire [], mask [A]) for one state; `rows` [R, 14] (static R)."""
    rows = jnp.asarray(rows, jnp.float32).reshape(-1, 14)
    mask = s.legal_action_mask
    info = hand_info(s, actor)
    P = s.opened.shape[0]
    others = jnp.arange(P) != actor
    opp_open = (s.opened & others).any()
    opp_dbl = (s.is_double & others).any()
    closed = ~s.opened[actor] & ~s.is_double[actor]
    stock = s.stock_top.astype(jnp.float32) + 1
    pending = s.took_discard & ~s.placed_this_turn

    def row(r):
        return ((r[0] > 0) & (stock >= r[6]) & (info["dist"] <= r[3]) & (info["outs"] >= r[4])
                & (info["best_val"] >= r[5]) & (info["jokers"] >= r[9]) & (info["nmelds"] >= r[10])
                & ((r[2] < 0.5) | opp_dbl))

    hit = row(rows[0])
    for i in range(1, rows.shape[0]):
        hit = hit | row(rows[i])
    fire = closed & ~opp_open & ~pending & ~s.terminated & hit

    m = chase_mask(s, info)
    # the rule only matters where it removes something the policy could do
    fire = fire & (mask & ~m).any()
    return fire, m


def chase_mask(s, info):
    """Keep building a closed hand: no normal opening (go-outs stay), no double declaration or
    double block, no discard pickup (a closed taker must open with it), and discard only cards
    outside the hand's best melds (never the joker)."""
    mask = s.legal_action_mask
    go = s.cand_feat[:, K + 4] > 0.5
    m = mask.at[PLAY_BASE:LAYOFF_BASE].set(mask[PLAY_BASE:LAYOFF_BASE] & go)
    m = m.at[A_DECLARE_DOUBLE].set(False).at[A_TAKE_DISCARD].set(False)
    m = m.at[A_BLOCK].set(mask[A_BLOCK] & ~mask[A_ALLOW])
    disc = m[DISCARD_BASE:DISCARD_BASE + K]
    loose_ok = disc & (info["loose"] > 0) & (jnp.arange(K) != JOKER)
    m = m.at[DISCARD_BASE:DISCARD_BASE + K].set(jnp.where(loose_ok.any(), loose_ok, disc))
    return jnp.where(m.any(), m, mask)


def upgrade_mask(s):
    """Hold a complete x2 hand for the x4: take a go-out only when it is the joker-last (x4) one,
    otherwise throw back the go-out's spare card (never the joker), keep closed and normal."""
    mask = s.legal_action_mask
    play = mask[PLAY_BASE:LAYOFF_BASE]
    go = s.cand_feat[:, K + 4] > 0.5
    jl = (s.cand_feat[:, K + 5] > 0.5) & ~s.cand_layoff          # x4 needs no lay-offs
    go4 = play & go & jl
    m = mask.at[PLAY_BASE:LAYOFF_BASE].set(go4)
    m = m.at[A_DECLARE_DOUBLE].set(False).at[A_TAKE_DISCARD].set(False)
    m = m.at[A_BLOCK].set(mask[A_BLOCK] & ~mask[A_ALLOW])
    disc = m[DISCARD_BASE:DISCARD_BASE + K]
    notj = jnp.arange(K) != JOKER
    spare = (s.cand_feat[0, :K] > 0) & notj & disc            # the go-out witness' leftover card
    other = disc & notj
    m = m.at[DISCARD_BASE:DISCARD_BASE + K].set(jnp.where(spare.any(), spare,
                                                          jnp.where(other.any(), other, disc)))
    return jnp.where(m.any(), m, mask)
