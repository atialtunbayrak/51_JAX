"""Stop-or-hold decisions of a closed player: take a sure result now or wait for a bigger one.

  O  open now, or stay closed and build toward an elden (x2)
  G  go out x2 now, or wait for the card that makes the joker the last card (x4)
  T  go out x4 now, or declare tur (x8)

`decision(s, a)` detects these from the state and returns the STOP and HOLD action sets and the
public features used by the fitted gain model (scripts/research/stop_solver.py and
fit_stop_model.py). Training uses the model only as an annealed advantage hint and to keep a
small probability on HOLD (an exploration floor); see ppo.py and mixed_match.py.
"""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

from .. import observation as obs_mod
from ..action import A_DECLARE_TUR, A_TAKE_DISCARD, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE
from ..state import K
from .chase_rule import hand_info, chase_mask, upgrade_mask
from .rewards import _joker_waits

JOKER = K - 1
TYPES = ("none", "open_or_build", "x2_or_hold_x4", "x4_or_tur")
FEATS = ("type", "stock", "opp_open", "opp_dbl", "opp_min_hand", "opp_mean_hand", "barrier",
         "dist", "outs", "jokers", "nmelds", "best_val", "up_outs", "tur_outs", "hand_n")
NF = len(FEATS)


def _type_parts(s, a):
    mask = s.legal_action_mask
    h = s.hands[a]
    closed = ~s.opened[a] & ~s.is_double[a]
    pending = s.took_discard & ~s.placed_this_turn
    play = mask[PLAY_BASE:LAYOFF_BASE]
    go = s.cand_feat[:, K + 4] > 0.5
    jl = (s.cand_feat[:, K + 5] > 0.5) & ~s.cand_layoff          # x4 needs no lay-offs
    open_offer = (play & ~go).any()
    go_any = (play & go).any()
    go4 = (play & go & jl).any()
    unseen = jnp.clip(2 - h - obs_mod.dead_counts(s, a), 0, 2)
    up_outs = (_joker_waits(s.cand_melds[0]) * unseen).sum()
    tur_outs = (s.tur_wait_cand * unseen).sum()
    live = ~s.terminated
    t_T = live & closed & mask[A_DECLARE_TUR]
    t_G = live & closed & go_any & ~go4 & (h[JOKER] >= 1) & (up_outs > 0) & ~t_T
    t_O = live & closed & open_offer & ~go_any & ~pending & ~t_T
    typ = jnp.where(t_T, 3, jnp.where(t_G, 2, jnp.where(t_O, 1, 0))).astype(jnp.int32)
    return typ, play, go, up_outs, tur_outs


def decision_type(s, a):
    """Just the decision type of `decision(s, a)` (cheap: no hand analysis)."""
    return _type_parts(s, a)[0]


def decision(s, a):
    """(type [] int32 0..3, stop_mask [A], hold_mask [A], feats [NF]) for seat `a` (unbatched)."""
    mask = s.legal_action_mask
    h = s.hands[a]
    P = s.opened.shape[0]
    others = jnp.arange(P) != a
    typ, play, go, up_outs, tur_outs = _type_parts(s, a)

    info = hand_info(s, a)
    stop = jnp.zeros_like(mask).at[PLAY_BASE:LAYOFF_BASE].set(jnp.where(typ == 1, play & ~go, play & go))
    hold = jnp.where(typ == 2, upgrade_mask(s), chase_mask(s, info))
    hold = jnp.where(typ == 3, jnp.zeros_like(mask).at[A_DECLARE_TUR].set(True), hold)
    # HOLD at O / G = a discard (the turn ends closed); keep only the discards of the hold mask
    disc_only = jnp.zeros_like(mask).at[DISCARD_BASE:DISCARD_BASE + K].set(
        hold[DISCARD_BASE:DISCARD_BASE + K])
    hold = jnp.where((typ == 1) | (typ == 2), disc_only, hold)
    stop = jnp.where(stop.any(), stop, mask)
    hold = jnp.where(hold.any(), hold, mask)

    sizes = s.hands.sum(-1).astype(jnp.float32)                       # hand sizes are public
    opp_sizes = jnp.where(others, sizes, 99.0)
    feats = jnp.stack([
        typ.astype(jnp.float32), s.stock_top.astype(jnp.float32) + 1,
        (s.opened & others).sum().astype(jnp.float32), (s.is_double & others).sum().astype(jnp.float32),
        opp_sizes.min(), jnp.where(others, sizes, 0.0).sum() / (P - 1), s.barrier.astype(jnp.float32),
        jnp.minimum(info["dist"], 20.0), info["outs"], info["jokers"], info["nmelds"], info["best_val"],
        up_outs.astype(jnp.float32), tur_outs.astype(jnp.float32), h.sum().astype(jnp.float32)])
    return typ, stop, hold, feats


def take_decision(s, a):
    """Type 5 'K' (the take floor): a useful discard pickup is possible for seat `a` -- it is
    on turn before drawing, taking is legal, and either it is closed and normal and can open with
    the card (the engine's look-ahead; any other closed take forces a double), or it is a declared
    double and the card gives it a pair (its twin is in hand, or the card is a joker)."""
    top = jnp.clip(s.discard[jnp.maximum(s.discard_len - 1, 0)], 0, K - 1)
    dbl = s.is_double[a]
    closed = ~s.opened[a] & ~dbl
    pair = (top == JOKER) | (s.hands[a, top] >= 1)
    useful = jnp.where(dbl, pair, closed & (s.look[2] > 0.5))
    return (s.legal_action_mask[A_TAKE_DISCARD] & (s.phase == 0) & (s.contest_stage == 0)
            & ~s.terminated & (s.to_act == a) & useful)


def pairs_held(s):
    """Formable pairs of the seat on turn (jokers and a showable goesterge pair counted): the
    engine's look-ahead feature 4, as a count."""
    return jnp.round(s.look[4] * 7.0)


def hold_continue_mask(s, a, mode):
    """The hold policy's mask while it keeps holding (mode 1 = building, 2 = holding for x4)."""
    return jnp.where(mode == 2, upgrade_mask(s), chase_mask(s, hand_info(s, a)))


# --------------------------------------------------------------------------- #
# the learned gain model: E[tally(HOLD) - tally(STOP) | public features], per decision type
# --------------------------------------------------------------------------- #
def phi(f):
    """Basis features for the gain model (same order everywhere; `f` [..., NF])."""
    g = {n: f[..., i] for i, n in enumerate(FEATS)}
    st = g["stock"] / 63.0
    return jnp.stack([
        jnp.ones_like(st), st, st ** 2, g["opp_open"], g["opp_dbl"],
        jnp.minimum(g["opp_min_hand"], 15.0) / 15.0, g["barrier"] / 100.0,
        jnp.minimum(g["dist"], 8.0) / 8.0, jnp.minimum(g["outs"], 16.0) / 16.0,
        jnp.minimum(g["jokers"], 2.0), g["nmelds"] / 4.0, g["best_val"] / 100.0,
        jnp.minimum(g["up_outs"], 8.0) / 8.0, jnp.minimum(g["tur_outs"], 8.0) / 8.0,
        st * (jnp.minimum(g["dist"], 8.0) / 8.0), st * g["opp_open"],
        (jnp.minimum(g["dist"], 8.0) / 8.0) * jnp.minimum(g["jokers"], 2.0)], -1)


NPHI = 17


def load_model(path):
    """{'coef': [V, 4, NPHI]} (one linear model per hold policy v and decision type; type row 0
    unused) as a jnp array; a single [4, NPHI] model is read as V = 1."""
    with open(path) as fh:
        m = json.load(fh)
    c = np.asarray(m["coef"], np.float32)
    if c.ndim == 2:
        c = c[None]
    assert c.shape[1:] == (4, NPHI), c.shape
    return jnp.asarray(c)


def gain(feats, typ, coef):
    """Predicted tally-point gain of HOLD over STOP: the best hold policy's prediction,
    max_v phi(feats) . coef[v, typ] (0 where typ == 0)."""
    coef = coef if coef.ndim == 3 else coef[None]
    g = (phi(feats)[None] * coef[:, typ]).sum(-1).max(0)
    return jnp.where(typ > 0, g, 0.0)
