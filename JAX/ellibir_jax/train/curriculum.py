"""Near-finish curriculum: early hands start close to a finish, then anneal to normal deals.

`deal(key, difficulty, batch)` seeds every seat near a finish on one of two routes: ready
high-value sets (the normal route) or several pairs (the double route). At difficulty 0
finishing is common; at difficulty 1 it is a normal random deal. Card counts are not conserved
in these deals, which is fine for training.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

K = 53
HAND_SIZE = 14
HIGH_RANKS = (0, 10, 11, 12)        # rank-1 indices for Ace, Jack, Queen, King (high meld value)
MAX_HIGH_MELDS = len(HIGH_RANKS)
MAX_PAIRS = 7                        # 7 pairs = 14 cards = a complete double finish at diff 0


def make_curriculum_deal(env, pairs_frac: float = 0.5):
    P = env.P
    split = jax.random.split
    vdeal = jax.vmap(env._deal)
    # card indices of each high 3-set (suits spades/hearts/diamonds of the rank)
    high_sets = jnp.array([[s * 13 + r for s in range(3)] for r in HIGH_RANKS])   # [4, 3]

    def deal(key, difficulty, batch):
        """Raw state (hands seeded; no mask/current_player - the caller computes those)."""
        key, dk, mk, pk, ok, ck, fk = split(key, 7)
        s = vdeal(split(dk, batch))                  # real stock / gösterge / flow
        p_inc = jnp.clip(1.0 - difficulty, 0.0, 1.0)  # per-meld/pair keep prob, anneals 1 -> 0

        # --- sets route: high 3-sets, count per seat anneals MAX_HIGH_MELDS -> 0 ----------
        inc = jax.random.bernoulli(mk, p_inc, (batch, P, MAX_HIGH_MELDS))   # [B,P,4]
        set_hand = jnp.zeros((batch, P, K), jnp.int32)
        for i in range(MAX_HIGH_MELDS):
            for j in range(3):
                set_hand = set_hand.at[:, :, high_sets[i, j]].add(inc[:, :, i].astype(jnp.int32))

        # --- pairs route: distinct paired kinds (2 copies each), count anneals MAX_PAIRS -> 0
        pinc = jax.random.bernoulli(pk, p_inc, (batch, P, MAX_PAIRS))       # active pair slots
        # distinct kinds per (game, seat): argsort of uniform noise over the 52 non-joker kinds
        order = jnp.argsort(jax.random.uniform(ok, (batch, P, 52)), axis=-1)
        pair_kinds = order[..., :MAX_PAIRS]                                 # [B,P,MAX_PAIRS] distinct
        b_idx = jnp.broadcast_to(jnp.arange(batch)[:, None, None], (batch, P, MAX_PAIRS))
        p_idx = jnp.broadcast_to(jnp.arange(P)[None, :, None], (batch, P, MAX_PAIRS))
        pair_hand = jnp.zeros((batch, P, K), jnp.int32).at[b_idx, p_idx, pair_kinds].add(
            2 * pinc.astype(jnp.int32))

        # pick the route per game (all seats share it so any acting seat gets the material)
        use_pairs = jax.random.bernoulli(ck, pairs_frac, (batch, 1, 1))     # [B,1,1]
        hand = jnp.where(use_pairs, pair_hand, set_hand)

        # top up to a full hand with random non-joker filler (one card per seat per step,
        # only where still short; collisions just mean a couple fewer distinct kinds).
        # The starter opens in the table phase holding 15, everyone else 14.
        bidx = jnp.arange(batch)[:, None] * jnp.ones((1, P), jnp.int32)
        pidx = jnp.ones((batch, 1), jnp.int32) * jnp.arange(P)[None, :]
        target = HAND_SIZE + (pidx == s.to_act[:, None]).astype(jnp.int32)   # [B, P]

        def fill(carry, k):
            hand = carry
            c = jax.random.randint(k, (batch, P), 0, 52)        # non-joker filler kind
            add = (hand.sum(-1) < target).astype(jnp.int32)
            return hand.at[bidx, pidx, c].add(add), None

        hand, _ = jax.lax.scan(fill, hand, split(fk, HAND_SIZE + 1))
        # "known" (public) cards must be a subset of the new hand -- the real deal's public
        # 15th card usually isn't in it any more
        return s.replace(hands=hand, known=jnp.minimum(s.known, hand))

    return deal
