"""Big-finish curriculum: one seat gets a hand close to a big finish.

With probability `frac` per hand, one seat (the learner half the time) gets a hand `d` cards
away from an elden, elden+joker, tur or double finish. The hand is built by rearranging the
shuffled deck before the normal deal, so all 106 cards are conserved and the other seats stay a
real deal. Optional hints place a missing card where that seat will draw it soon.

Routes (`weights`, in order): 0 elden (x2), 1 elden+joker (x4), 2 tur (x8), 3 double, 4 upgrade
(go out x2 now, or wait for the card that makes the joker the last card, x4).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

K = 53
JOKER = 52
N_TRY = 6                                   # structures drawn per deal; the first valid one is used
PATTERNS = np.array([[5, 5, 4, 0], [5, 3, 3, 3], [4, 4, 3, 3], [3, 4, 3, 4], [4, 5, 5, 0],
                     [3, 3, 4, 4]], np.int32)                    # meld lengths summing to 14
ROUTES = ("elden", "elden_joker", "tur", "double", "upgrade")


def _kind(suit, v):
    """suit 0-3 (S H D C), rank value 1..14 (14 = high ace) -> card kind."""
    return suit * 13 + jnp.where(v == 14, 0, v - 1)


def _structure(key):
    """One random 14-card meld structure: kinds [14] and validity (no kind used > 2 times)."""
    kp, kt, ks, ka, kr, ko = jax.random.split(key, 6)
    lens = jnp.asarray(PATTERNS)[jax.random.randint(kp, (), 0, len(PATTERNS))]       # [4]
    is_set = (lens <= 4) & (lens >= 3) & jax.random.bernoulli(kt, 0.35, (4,))
    suit = jax.random.randint(ks, (4,), 0, 4)
    start = 1 + jnp.floor(jax.random.uniform(ka, (4,)) * (15 - jnp.maximum(lens, 3))).astype(jnp.int32)
    rank = jax.random.randint(kr, (4,), 0, 13)
    order = jnp.argsort(jax.random.uniform(ko, (4, 4)), axis=-1)                     # suits of a set
    cell = jnp.arange(5)
    run_k = _kind(suit[:, None], start[:, None] + cell[None, :])                     # [4,5]
    set_k = order[:, jnp.minimum(cell, 3)] * 13 + rank[:, None]                      # [4,5]
    used = cell[None, :] < lens[:, None]
    kinds = jnp.where(used, jnp.where(is_set[:, None], set_k, run_k), -1).reshape(-1)  # [20]
    cnt = jnp.zeros(K + 1, jnp.int32).at[jnp.where(kinds >= 0, kinds, K)].add(1)[:K]
    flat_used = used.reshape(-1)
    first = jnp.argsort(~flat_used, stable=True)[:14]                                # used cells first
    return kinds[first], (cnt <= 2).all()


def make_special_deck(env, frac=0.25, weights=(0.3, 0.3, 0.25, 0.15), dist_p=(0.45, 0.35, 0.2),
                      p_learner=0.5, p_hint=0.5, p_hint_free=0.25):
    """Returns `special_deck(key, dealer, learner) -> (deck [106], special bool, route, seat)`,
    unbatched (vmap it). Non-special lanes get a plain shuffle (same as the env's own)."""
    from ..env import DECK_BASE
    P, SS = env.P, env.stock_size
    wts = jnp.asarray(weights, jnp.float32)
    dps = jnp.asarray(dist_p, jnp.float32)

    def special_deck(key, dealer, learner):
        (kd, kf, kr, kq, kl, kdist, kst, kj, kjunk, kpair, krem, ksw, kh1, kh2, kh3,
         kh4, kh5) = jax.random.split(key, 17)
        deck = jax.random.permutation(kd, DECK_BASE)
        special = jax.random.bernoulli(kf, frac)
        route = jax.random.choice(kr, wts.shape[0], p=wts / wts.sum())
        seat = jnp.where(jax.random.bernoulli(kl, p_learner), learner, jax.random.randint(kq, (), 0, P))
        starter = (dealer + 1) % P
        n = 14 + (seat == starter).astype(jnp.int32)
        d = jax.random.choice(kdist, len(dist_p), p=dps / dps.sum())

        # ---- the distance-0 hand: 15 cards + which of them may be removed --------------------
        sk = jax.random.split(kst, N_TRY)
        kinds, ok = jax.vmap(_structure)(sk)                                       # [T,14], [T]
        t = jnp.argmax(ok)
        meld14, valid = kinds[t], ok[t]
        junk = jax.random.randint(kjunk, (), 0, 52)
        jcell = jax.random.randint(kj, (), 0, 14)
        tur14 = meld14.at[jcell].set(JOKER)
        pk = jnp.argsort(jax.random.uniform(kpair, (52,)))[:7]
        pairs14 = jnp.repeat(pk, 2)
        body = jnp.stack([meld14, meld14, tur14, pairs14, tur14])[route]          # [14]
        last = jnp.stack([junk, JOKER, JOKER, junk, junk])[route]
        cards = jnp.concatenate([body, last[None]])                                # [15]
        removable = jnp.concatenate([body != JOKER, jnp.zeros((1,), bool)])
        valid = valid | (route == 3)
        freeing = meld14[jcell]                                                    # tur: frees its joker

        # ---- remove (15 - n) + d meld / pair cards ---------------------------------------------
        r = (15 - n) + d
        pri = jnp.where(removable, jax.random.uniform(krem, (15,)), -1.0)
        rank_ = jnp.argsort(-pri)                                                  # removable first
        removed = jnp.zeros(15, bool).at[rank_].set(jnp.arange(15) < r)
        order = jnp.argsort(removed, stable=True)                                  # kept first
        kept = cards[order]
        need = cards[rank_[0]]                                                     # a missing card
        slot_want = jnp.where(jnp.arange(15) < n - d, kept, -1)                    # d random fillers

        # ---- swap the wanted cards into the seat's dealt slots ---------------------------------
        pos = jnp.concatenate([SS + 14 * seat + jnp.arange(14), jnp.full((1,), SS + 14 * P)])
        pos_ok = jnp.concatenate([jnp.ones(14, bool), (seat == starter)[None]])
        noise = jax.random.uniform(ksw, (15, deck.shape[0]))
        use = special & valid

        def place(carry, i):
            dk, locked = carry
            want, p = slot_want[i], pos[i]
            act = use & pos_ok[i] & (want >= 0)
            cand = (dk == want) & ~locked
            j = jnp.argmax(jnp.where(cand, noise[i], -1.0))
            go = act & cand[j]
            a, b = dk[j], dk[p]
            dk = jnp.where(go, dk.at[j].set(b).at[p].set(a), dk)
            locked = locked.at[p].set(locked[p] | (use & pos_ok[i]))
            return (dk, locked), None

        locked0 = jnp.zeros(deck.shape[0], bool)
        (deck, locked), _ = jax.lax.scan(place, (deck, locked0), jnp.arange(15))

        # ---- hints: a missing card where the seat draws it (1st-3rd own draw) -------------------
        first_turn = jnp.where((seat - starter) % P == 0, P, (seat - starter) % P)

        def hint(dk, lk, kind, k_on, k_when, k_pick, prob, extra):
            on = use & (r > 0) & jax.random.bernoulli(k_on, prob)
            draw_no = jax.random.randint(k_when, (), 0, 3) + extra
            hp = jnp.clip(SS - (first_turn + P * draw_no), 1, SS - 1)            # never deck[0]
            cand = (dk == kind) & ~lk
            nz = jax.random.uniform(k_pick, (dk.shape[0],))
            j = jnp.argmax(jnp.where(cand, nz, -1.0))
            go = on & cand[j] & ~lk[hp]
            a, b = dk[j], dk[hp]
            dk = jnp.where(go, dk.at[j].set(b).at[hp].set(a), dk)
            return dk, lk.at[hp].set(lk[hp] | go)

        deck, locked = hint(deck, locked, need, kh1, kh2, kh3, p_hint, 0)
        deck, locked = hint(deck, locked, freeing, kh4, kh5, kh3,
                            p_hint_free * ((route == 2) | (route == 4)), 3)
        return deck, use, route, jnp.where(use, seat, -1)

    return special_deck
