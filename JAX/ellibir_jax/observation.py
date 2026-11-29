"""Observation encoder: one flat float vector per (state, seat).

Seats are ordered from the observer (slot 0 = me, then turn order). Three blocks, split by
`obs_dims(P)`:

  base        public information for the policy and the critic: my hand, cards seen
              elsewhere, discards, melds and pairs per seat, per-seat status, the objection
              contest, a short look-ahead (best opening, can go out, ...), scalars and the
              match score
  candidates  features of each PLAY slot (policy only)
  privileged  opponents' hands and the stock (critic only)

docs/environment.md lists every part of the layout.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import tables
from .action import N_SLOTS
from .state import CAND_FEAT, LOOK_N

K = tables.K
JOKER = tables.JOKER
DECK_N = 106
_T = tables.as_jax()
MELD_CARDS = _T["MELD_CARDS"]


def obs_dims(P: int) -> dict:
    base = 2 * K + 2 * K + P * K + (P * K + P) + 3 * P * K + K + K + 10 * P + (3 + 2 * P) + LOOK_N + 4 + (P + 2)
    return {"base": base, "cand": N_SLOTS * CAND_FEAT, "cand_feat": CAND_FEAT,
            "priv": (P - 1) * K + 2 * K}


def layout(P: int) -> list:
    """(name, size, kind) blocks in order -- for decoders / the GUI."""
    seats = [f"seat{i}" for i in range(P)]
    blocks = [("own ≥1", K, "cards"), ("own =2", K, "cards"), ("dead ≥1", K, "cards"),
              ("dead =2", K, "cards")]
    blocks += [(f"discards {s}", K, "cards") for s in seats]
    blocks += [(f"last discard {s}", K, "card") for s in seats] + [("last discard fresh", P, "flags")]
    for cat in ("melds", "pairs", "known"):
        blocks += [(f"{cat} {s}", K, "cards") for s in seats]
    blocks += [("my gösterge duplicate", K, "card"), ("card I must use", K, "card"),
               ("per-seat status", 10 * P, "seats"), ("objection", 3 + 2 * P, "flags"),
               ("look-ahead", LOOK_N, "scalars"), ("scalars", 4, "scalars"), ("match", P + 2, "scalars"),
               ("candidates", N_SLOTS * CAND_FEAT, "cands"),
               ("privileged", (P - 1) * K + 2 * K, "priv")]
    return blocks


def dead_counts(s, seat) -> jax.Array:
    """[K] copies visible outside `seat`'s hand (public information), clipped to 2."""
    P = s.hands.shape[0]
    dvalid = jnp.arange(DECK_N) < s.discard_len
    disc = jnp.zeros((K + 1,), jnp.int32).at[jnp.where(dvalid, s.discard, K)].add(1)[:K]
    ids = s.meld_ids.reshape(-1)
    mv = ids >= 0
    table = (MELD_CARDS[jnp.where(mv, ids, 0)].astype(jnp.int32) * mv[:, None]).sum(0)
    others = (jnp.arange(P) != seat)[:, None]
    known_o = (s.known * others).sum(0)
    bottom = jax.nn.one_hot(s.deck[0], K, dtype=jnp.int32) * ((s.stock_top >= 0) & (s.gosterge_joker < 0))
    return jnp.clip(disc + table + s.pair_cards.sum(0) + known_o + bottom, 0, 2)


def observe(s, seat: jax.Array) -> jax.Array:
    P = s.hands.shape[0]
    f = jnp.float32
    ego = (seat + jnp.arange(P)) % P
    own = s.hands[seat]
    dead = dead_counts(s, seat)
    me = seat == s.to_act

    dvalid = jnp.arange(DECK_N) < s.discard_len
    downer = jnp.where(dvalid, s.discard_owner, 0)
    dkind = jnp.where(dvalid, s.discard, 0)
    disc_pp = jnp.zeros((P, K), f).at[downer, dkind].add(dvalid.astype(f))[ego] / 2.0
    last = jax.nn.one_hot(jnp.where(s.last_disc >= 0, s.last_disc, K), K + 1)[:, :K][ego]
    fresh = s.last_disc_fresh[ego].astype(f)

    ids = s.meld_ids
    mv = ids >= 0
    melds_pp = (MELD_CARDS[jnp.where(mv, ids, 0)].astype(f) * mv[..., None]).sum(1)[ego] / 2.0
    pairs_pp = s.pair_cards[ego].astype(f) / 2.0
    known_pp = s.known[ego].astype(f) / 2.0

    g = jnp.maximum(s.gosterge, 0)
    gdup = jax.nn.one_hot(g, K) * ((own[g] >= 1) & s.gosterge_available)
    pending = s.took_discard & ~s.placed_this_turn & me
    must = jax.nn.one_hot(jnp.maximum(s.taken_card, 0), K) * pending

    starter = (s.dealer + 1) % P
    seat_ids = jnp.arange(P)
    status = jnp.stack([
        s.opened.astype(f), s.is_double.astype(f), s.hands.sum(1) / 15.0, s.pair_count / 7.0,
        s.meld_count / 6.0, s.pickups_double / 8.0, s.gosterge_revealed.astype(f),
        (s.tur_declared & (s.tur_player == seat_ids)).astype(f), (seat_ids == starter).astype(f),
        s.turns / 30.0], axis=1)[ego].reshape(-1)

    stage = jax.nn.one_hot(s.contest_stage, 3)
    rel = lambda p: jax.nn.one_hot((p - seat) % P, P) * (p >= 0)      # absolute seat -> ego slot
    asker = rel(s.contest_taker) * (s.contest_stage >= 1)
    objector = rel(s.contest_discarder) * (s.contest_stage == 2)

    look = s.look * me
    scal = jnp.array([(s.stock_top + 1) / DECK_N, s.barrier / 101.0,
                      s.phase.astype(f) + s.gosterge_swapping.astype(f),     # 2 = picking the gösterge card
                      (s.took_discard & me).astype(f)])
    ms = s.match_score.astype(f)
    match = jnp.concatenate([jnp.reshape(ms[seat] / 500.0, (1,)),
                             (ms[ego[1:]] - ms[seat]) / 100.0,
                             jnp.reshape((ms[seat] - ms.min()) / 100.0, (1,)),
                             jnp.reshape(s.hands_left / 11.0, (1,))])

    cands = (s.cand_feat * (me & (s.contest_stage != 1))).reshape(-1)

    # privileged (critic only): what the opponents hold, and the stock
    stock_valid = jnp.arange(DECK_N) <= s.stock_top
    stock = jnp.zeros((K + 1,), f).at[jnp.where(stock_valid, s.deck, K)].add(1.0)[:K] / 2.0
    nxt = jax.nn.one_hot(s.deck[jnp.maximum(s.stock_top, 0)], K) * (s.stock_top >= 0)
    opp = (s.hands[ego[1:]].astype(f) / 2.0).reshape(-1)

    return jnp.concatenate([
        (own >= 1).astype(f), (own >= 2).astype(f), (dead >= 1).astype(f), (dead >= 2).astype(f),
        disc_pp.reshape(-1), last.reshape(-1), fresh,
        melds_pp.reshape(-1), pairs_pp.reshape(-1), known_pp.reshape(-1),
        gdup, must, status, stage, asker, objector, look, scal, match,
        cands, opp, stock, nxt]).astype(f)
