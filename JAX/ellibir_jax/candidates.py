"""Laydown candidates for the PLAY slots: openings, extra melds, pairs, go-outs and tur finishes.

Each decision lists up to `N_SLOTS` complete, legal laydowns with fixed shapes. Every meld the
hand can form is found from the run windows and set types, the best `T_MELDS` are combined (1
to 4 at a time, checked for card conflicts) and a varied set of options is kept. Slot 0 holds
the exact go-out from goout.py whenever one exists. Doubles have their own generator (pairs
plus at most one 3 to 4 card meld). Both report whether the hand is a complete tur hand.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from . import tables
from .action import N_SLOTS, MAX_MELDS

K = tables.K
JOKER = tables.JOKER
MAX_LAID = 4
T_MELDS = 20                       # melds considered for combinations (95% of decisions exact)
LAYOFF_ROUNDS = 4

_T = tables.as_jax()
MELD_CARDS = _T["MELD_CARDS"]
MELD_VALUE = _T["MELD_VALUE"]
MELD_SIZE = _T["MELD_SIZE"]
MELD_KIND = _T["MELD_KIND"]
LAYOFF = _T["LAYOFF"]
JOKER_REPL = _T["JOKER_REPL"]
PENALTY = _T["PENALTY"]
WIN_SUIT, WIN_LEN, WIN_CELLS = _T["WIN_SUIT"], _T["WIN_LEN"], _T["WIN_CELLS"]
PAT_ID, SET_IDS = _T["PAT_ID"], _T["SET_IDS"]
ACCEPT = LAYOFF >= 0                                              # [M, K] meld accepts card
NOT_JOKER = jnp.arange(K) != JOKER
_W = tables.NUM_WINDOWS
_FULL_WIN = jnp.asarray((tables.WIN_START_NP == 1) & (tables.WIN_LEN_NP == 14))
_SET_NAT_T = jnp.asarray(tables.MELD_CARDS_NP[tables.SET_IDS_NP, :JOKER].T.astype(np.float32))
_SET_JOK = jnp.asarray(tables.MELD_CARDS_NP[tables.SET_IDS_NP, JOKER].astype(np.int32))
F32 = jnp.float32
NEG = -1e9


# --------------------------------------------------------------------------- #
# static combination tables
# --------------------------------------------------------------------------- #
def _combo_tables(t: int):
    combos = [c for r in range(1, MAX_LAID + 1) for c in itertools.combinations(range(t), r)]
    n = len(combos)
    mem = np.full((n, MAX_LAID), t, np.int32)                    # t = dummy (empty) member
    mat = np.zeros((n, t), np.float32)
    pairs = np.full((n, 6, 2), t, np.int32)
    triples = np.full((n, 4, 3), t, np.int32)
    for i, c in enumerate(combos):
        mem[i, :len(c)] = c
        mat[i, list(c)] = 1.0
        for j, pr in enumerate(itertools.combinations(c, 2)):
            pairs[i, j] = pr
        for j, tr in enumerate(itertools.combinations(c, 3)):
            triples[i, j] = tr
    return (jnp.asarray(mem), jnp.asarray(mat), jnp.asarray(pairs), jnp.asarray(triples))


COMBO_MEM, COMBO_MAT, COMBO_PAIRS, COMBO_TRIPLES = _combo_tables(T_MELDS)
N_COMBOS = int(COMBO_MAT.shape[0])


# --------------------------------------------------------------------------- #
# basic helpers
# --------------------------------------------------------------------------- #
def max_pairs(hand: jax.Array, cap=None, first=None, prefer=None):
    """Greedy maximal pair set: natural pairs first, then single naturals paired with
    jokers (lowest kind first). `cap` limits the pairs laid (joker pairs dropped first); when it
    binds, the natural pair of kind `first` (e.g. the gösterge pair) is kept before the others,
    then the pairs with the highest `prefer` score (default: lowest kind first).
    Returns (n_pairs, consumed[K])."""
    nat_pair = (hand >= 2) & NOT_JOKER
    singles = (hand == 1) & NOT_JOKER
    n_nat = nat_pair.sum()
    n_jok = jnp.minimum(hand[JOKER], singles.sum())
    if cap is not None:
        cap = jnp.maximum(cap, 0)
        n_nat = jnp.minimum(n_nat, cap)
        n_jok = jnp.minimum(n_jok, cap - n_nat)
        if prefer is None:
            rank = jnp.cumsum(nat_pair.astype(jnp.int32))
        else:
            ix = jnp.arange(K)
            better = ((prefer[None, :] > prefer[:, None])
                      | ((prefer[None, :] == prefer[:, None]) & (ix[None, :] < ix[:, None])))
            rank = 1 + (better & nat_pair[None, :]).sum(1)
        if first is not None:
            is_first = nat_pair & (jnp.arange(K) == first)
            rank = jnp.where(is_first, 1, rank + is_first.any().astype(jnp.int32))
        nat_pair = nat_pair & (rank <= n_nat)
    jok_single = singles & (jnp.cumsum(singles.astype(jnp.int32)) <= n_jok)
    consumed = jnp.where(nat_pair, 2, 0) + jok_single.astype(jnp.int32)
    consumed = consumed.at[JOKER].add(n_jok)
    return n_nat + n_jok, consumed


def hand_melds(cards: jax.Array):
    """Every meld the multiset `cards` can form. Returns (ids [W+S], ok [W+S]).

    Runs come from the 308 windows: a window is formable when its missing cells are at most
    min(2, jokers held) and it keeps >= 1 natural; the jokers fill exactly those missing cells
    (never a held natural). Sets come from the 325 set types."""
    nat = cards[:JOKER].reshape(4, 13) > 0
    p14 = jnp.concatenate([nat, nat[:, :1]], axis=1)             # values 1..14 (14 = high ace)
    pw = p14[WIN_SUIT]                                           # [W, 14]
    # the full A-2-..-K-A run uses the ace twice: its high-ace cell needs the second copy
    two_aces = cards[:JOKER].reshape(4, 13)[WIN_SUIT, 0] >= 2
    pw = pw.at[:, 13].set(jnp.where(_FULL_WIN, two_aces, pw[:, 13]))
    miss = WIN_CELLS & ~pw                                       # [W, 14]
    n_miss = miss.sum(-1)
    first = jnp.argmax(miss, -1)
    second = jnp.argmax(miss & (jnp.arange(14)[None, :] != first[:, None]), -1)
    a = jnp.where(n_miss >= 1, first + 1, 0)
    b = jnp.where(n_miss >= 2, second + 1, 0)
    run_ids = PAT_ID[jnp.arange(_W), a, b]
    ok_run = (n_miss <= jnp.minimum(cards[JOKER], 2)) & (WIN_LEN - n_miss >= 1) & (run_ids >= 0)
    set_missing = (~(cards[:JOKER] > 0)).astype(F32) @ _SET_NAT_T
    ok_set = (set_missing < 0.5) & (_SET_JOK <= cards[JOKER])
    return (jnp.concatenate([jnp.maximum(run_ids, 0), SET_IDS]),
            jnp.concatenate([ok_run, ok_set]))


def _accept_tables():
    """Compact lay-off table: a meld accepts at most a few kinds (a run's two ends, a set's
    missing suits), so store (kind, resulting meld) for up to A of them per meld type."""
    acc = tables.LAYOFF_NP >= 0
    a = int(acc.sum(1).max())
    kinds = np.full((tables.NUM_MELDS + 1, a), K, np.int32)      # row M = the empty slot
    nxt = np.full((tables.NUM_MELDS + 1, a), -1, np.int32)
    for m in range(tables.NUM_MELDS):
        ks = np.nonzero(acc[m])[0]
        kinds[m, :len(ks)] = ks
        nxt[m, :len(ks)] = tables.LAYOFF_NP[m, ks]
    return jnp.asarray(kinds), jnp.asarray(nxt)


ACC_KIND, ACC_NEXT = _accept_tables()                            # [M+1, A] (K = none)
_EMPTY = tables.NUM_MELDS


def layoff_plan(left: jax.Array, ids: jax.Array):
    """Greedy lay-offs of the cards `left` [S, K] onto meld slots `ids` [S, N] (-1 = empty),
    always keeping >= 1 card in hand (the last card is discarded). Each round every meld slot
    takes at most one card (the first one it accepts that is still in hand); conflicts on the
    same card resolve in slot order. Returns (left_after [S, K], ids_after [S, N])."""
    S, N = ids.shape
    lpad = jnp.concatenate([left, jnp.zeros((S, 1), left.dtype)], 1)   # kind K = "none" -> 0
    earlier = jnp.tril(jnp.ones((N, N), bool), -1)                     # [n, n'] n' < n
    for _ in range(LAYOFF_ROUNDS):
        row = jnp.where(ids >= 0, ids, _EMPTY)
        ks, nx = ACC_KIND[row], ACC_NEXT[row]                          # [S, N, A]
        have = jnp.take_along_axis(lpad[:, None, :], ks, axis=2) > 0    # still in hand
        want = have.any(-1)
        j = jnp.argmax(have, -1)
        k = jnp.take_along_axis(ks, j[..., None], -1)[..., 0]           # [S, N]
        new = jnp.take_along_axis(nx, j[..., None], -1)[..., 0]
        same = (k[:, :, None] == k[:, None, :]) & want[:, None, :] & earlier[None]
        rank = same.sum(-1)                                            # earlier slots after this card
        go = want & (rank < jnp.take_along_axis(lpad, k, axis=1))
        budget = lpad.sum(-1, keepdims=True) - 1                       # keep one card to discard
        go = go & (jnp.cumsum(go.astype(jnp.int32), axis=1) <= budget)
        ids = jnp.where(go, new, ids)
        lpad = lpad.at[jnp.arange(S)[:, None], jnp.where(go, k, K)].add(-go.astype(lpad.dtype))
        lpad = lpad.at[:, K].set(0)
    return lpad[:, :K], ids


def _pick_slots(valid, objectives, fill):
    """Indices of up to N_SLOTS valid options: one per objective (best not yet picked), then
    the rest by `fill`. -1 = empty slot."""
    picked = jnp.zeros(valid.shape, bool)
    out = []
    for sc in objectives:
        s = jnp.where(valid & ~picked, sc, NEG)
        i = jnp.argmax(s)
        ok = s[i] > NEG / 2
        out.append(jnp.where(ok, i, -1))
        picked = picked.at[i].set(picked[i] | ok)
    rest = jnp.where(valid & ~picked, fill, NEG)
    tv, ti = jax.lax.top_k(rest, N_SLOTS - len(objectives))
    out = jnp.concatenate([jnp.stack(out), jnp.where(tv > NEG / 2, ti, -1)])
    return out.astype(jnp.int32)


def _features(left, pts, laid, rem, left_after, goes_out, jok_used, uses_tc, isl, isl_live,
              n_melds, n_pairs, swap, is_open, dbl_route):
    jlast = goes_out & (left[..., JOKER] >= 1) & (left.sum(-1) == 1)
    pen = (left * PENALTY).sum(-1)
    sc = jnp.stack([pts / 100.0, laid / 15.0, rem / 15.0, left_after / 15.0,
                    goes_out, jlast, jok_used / 2.0, uses_tc, isl / 16.0, isl_live / 24.0,
                    pen / 100.0, n_melds / 4.0, n_pairs / 7.0, swap, is_open, dbl_route],
                   axis=-1).astype(F32)
    return jnp.concatenate([left.astype(F32) / 2.0, sc], axis=-1)


# --------------------------------------------------------------------------- #
# which melds to combine: a natural backbone + jokers patching what it leaves over
# --------------------------------------------------------------------------- #
T_NAT = 12                         # slots reserved for natural melds (the rest: joker melds)


def _select_melds(h, ids, ok, size, val, pend_closed, tcs):
    """Pick the T_MELDS melds to combine. Ranking by size alone fills the list with long
    joker-extended runs and loses the small melds a complete hand needs (♦2-4, ♣2-3+JK), so:
      * greedily pack natural melds to find the cards they leave over;
      * natural melds rank by (in that packing, size, value); joker melds by how many of the
        leftover cards they cover (jokers patch what the backbone can't), then size;
      * T_NAT slots go to naturals and the rest to joker melds; unused slots spill over;
      * melds holding a taken card that must be used come first either way."""
    mc = MELD_CARDS[ids].astype(jnp.int32)                                   # [N0, K]
    jk = mc[:, JOKER]
    natural = ok & (jk == 0)
    jokerm = ok & (jk > 0)
    base = (size * 100 + val).astype(F32)
    is_run = MELD_KIND[ids] == 0
    # natural backbones: greedy packings runs-first, sets-first and by size/value (a hand's
    # complete decomposition is usually one of these skeletons)
    inpack = jnp.zeros(ids.shape, bool)
    best_left, best_n = h, jnp.int32(10_000)
    for order in (base + 10_000.0 * is_run, base + 10_000.0 * ~is_run, base):
        avail = h
        used = jnp.zeros(ids.shape, bool)
        for _ in range(MAX_LAID + 1):
            fit = natural & (mc <= avail[None, :]).all(-1) & ~used
            i = jnp.argmax(jnp.where(fit, order, NEG))
            take = fit[i]
            avail = avail - mc[i] * take
            used = used.at[i].set(used[i] | take)
        inpack = inpack | used
        n_left = avail[:JOKER].sum()
        better = n_left < best_n
        best_left = jnp.where(better, avail, best_left)
        best_n = jnp.where(better, n_left, best_n)
    leftover = (mc[:, :JOKER] * (best_left[:JOKER] > 0)).sum(-1)            # leftover naturals covered
    tcb = 5000.0 * (pend_closed & (mc[:, tcs] > 0))
    nat_v, nat_i = jax.lax.top_k(jnp.where(natural, base + 2000.0 * inpack + tcb, NEG), T_MELDS)
    jok_v, jok_i = jax.lax.top_k(jnp.where(jokerm, base + 1000.0 * leftover + tcb, NEG), T_MELDS)
    n_nat = (nat_v > NEG / 2).sum()
    n_jok = (jok_v > NEG / 2).sum()
    q_nat = jnp.minimum(n_nat, jnp.maximum(T_NAT, T_MELDS - n_jok))
    q_jok = T_MELDS - q_nat
    r = jnp.arange(T_MELDS)
    key = jnp.concatenate([jnp.where((r < q_nat) & (nat_v > NEG / 2), 2.0 * T_MELDS - r, NEG),
                           jnp.where((r < q_jok) & (jok_v > NEG / 2), 1.0 * T_MELDS - r, NEG)])
    kv, ki = jax.lax.top_k(key, T_MELDS)
    sel_ok = kv > NEG / 2
    cand_i = jnp.concatenate([nat_i, jok_i])[ki]
    return sel_ok, jnp.where(sel_ok, ids[cand_i], 0)


# --------------------------------------------------------------------------- #
# normal route: openings / extra melds / tur finish
# --------------------------------------------------------------------------- #
def _normal(h, opened, barrier, pend_closed, tc, works, tur_wait):
    n = h.sum()
    ids, ok = hand_melds(h)
    tcs = jnp.maximum(tc, 0)
    size, val = MELD_SIZE[ids], MELD_VALUE[ids]
    sel_ok, sel_ids = _select_melds(h, ids, ok, size, val, pend_closed, tcs)
    sel_cards = MELD_CARDS[sel_ids].astype(jnp.int32) * sel_ok[:, None]          # [T, K]
    sel_acc = ACCEPT[sel_ids] & sel_ok[:, None] & NOT_JOKER                      # [T, K]
    sel_feat = jnp.stack([
        sel_cards.sum(-1), MELD_VALUE[sel_ids] * sel_ok, sel_cards[:, JOKER],
        (sel_cards[:, tcs] > 0) & pend_closed, sel_acc.sum(-1),
        (sel_cards * works).sum(-1), (sel_acc * h).sum(-1), ~sel_ok], -1).astype(F32)

    # combinations of up to 4 melds: card conflicts among them
    sn = sel_cards[:, :JOKER].astype(F32)
    one = (h[:JOKER] == 1).astype(F32)
    two = (h[:JOKER] == 2).astype(F32)
    used = (sn > 0).astype(F32)
    both = (sn >= 2).astype(F32) * two                                            # meld uses both copies
    c1 = ((used * one) @ used.T > 0.5) | (both @ used.T > 0.5) | (used @ both.T > 0.5)
    c1 = c1 & ~jnp.eye(T_MELDS, dtype=bool)                                       # share a card too often
    c2 = jnp.einsum("ik,jk,lk->ijl", sn * two, sn, sn) > 0.5                     # 3 share a 2-copy card
    c1p = jnp.zeros((T_MELDS + 1,) * 2, bool).at[:T_MELDS, :T_MELDS].set(c1)
    c2p = jnp.zeros((T_MELDS + 1,) * 3, bool).at[:T_MELDS, :T_MELDS, :T_MELDS].set(c2)
    bad_pair = c1p[COMBO_PAIRS[..., 0], COMBO_PAIRS[..., 1]].any(-1)
    bad_trip = c2p[COMBO_TRIPLES[..., 0], COMBO_TRIPLES[..., 1], COMBO_TRIPLES[..., 2]].any(-1)
    agg = COMBO_MAT @ sel_feat                                                   # [C, 8]
    csize, cval, cjok, ctc, cisl, cwu, csa, cbad = [agg[:, i] for i in range(8)]
    fit = (cbad < 0.5) & ~bad_pair & ~bad_trip & (cjok <= h[JOKER] + 0.5)
    rem = n - csize
    lay_ok = opened | (cval >= barrier)                                          # lay-offs allowed after
    valid = fit & (rem >= 1) & (opened | (cval >= barrier) | (rem == 1)) & (~pend_closed | (ctc > 0.5))
    tur_c = fit & (rem == 1) & (h[JOKER] - cjok > 0.5) & (h[JOKER] - cjok < 1.5)  # leftover = 1 joker
    est = jnp.where(lay_ok, rem - ((h * works).sum() - cwu) - csa, rem)
    est = jnp.maximum(est, 1.0)
    choose = jnp.where(tur_wait, tur_c, valid)

    objectives = [
        -est * 1e4 + (h[JOKER] - cjok >= 1) * 100.0 + cval,                      # go out first
        cval,                                                                    # most points
        csize * 100.0 + cval,                                                    # most cards
        cisl * 100.0 + cval,                                                     # most işler
        jnp.where(rem >= 2, -cval, NEG),                                         # open low
        jnp.where(cjok < 0.5, cval, NEG),                                        # best, joker kept
        jnp.where(cjok > 0.5, cval, NEG),                                        # best using a joker
    ]
    ci = _pick_slots(choose, objectives, cval + 5.0 * csize + 2.0 * cisl)
    sv = ci >= 0
    cs = jnp.maximum(ci, 0)
    mem = COMBO_MEM[cs]                                                          # [S, 4]
    pad_ids = jnp.concatenate([sel_ids, jnp.array([-1], jnp.int32)])
    pad_cards = jnp.concatenate([sel_cards, jnp.zeros((1, K), jnp.int32)])
    pad_acc = jnp.concatenate([sel_acc, jnp.zeros((1, K), bool)])
    m_ids = jnp.where(sv[:, None], pad_ids[mem], -1)
    laid_cards = pad_cards[mem].sum(1) * sv[:, None]                             # [S, K]
    isl_k = pad_acc[mem].any(1)

    # tur: is this a complete hand + a spare joker? which naturals would free the joker?
    in_tur = (COMBO_MAT.T @ tur_c.astype(F32)) > 0.5                             # [T] meld used by one
    waits = ((in_tur & (sel_cards[:, JOKER] > 0))[:, None] & JOKER_REPL[sel_ids]
             & sel_ok[:, None]).any(0)
    can_open = fit & (rem >= 1) & ((cval >= barrier) | (rem == 1))
    return dict(
        valid=sv, melds=m_ids, pairs=jnp.zeros((N_SLOTS, K), jnp.int32),
        swap=jnp.zeros(N_SLOTS, bool), give=jnp.full(N_SLOTS, -1, jnp.int32),
        left=h[None, :] - laid_cards, pts=cval[cs], laid=laid_cards.sum(-1).astype(F32),
        rem=rem[cs], lay_ok=lay_ok[cs], est=jnp.where(sv, est[cs], 99.0), jok_used=cjok[cs],
        uses_tc=ctc[cs] > 0.5, isl_k=isl_k, n_melds=(m_ids >= 0).sum(-1).astype(F32),
        n_pairs=jnp.zeros(N_SLOTS), dbl_route=jnp.zeros(N_SLOTS), tur_complete=tur_c.any(),
        tur_waits=waits, best_open=jnp.where(can_open, cval, 0.0).max(), can_open=can_open.any(),
        best_any=jnp.where(fit & (rem >= 1), cval, 0.0).max())


# --------------------------------------------------------------------------- #
# double route: pairs (+ one 3-4 meld). Variants: every pair the hand makes (with / without
# jokers in pairs), and "fewer pairs" -- just the minimum (5 pairs, 4 + the meld, 1 when opened),
# laying the highest-penalty pairs and keeping the rest in hand.
# --------------------------------------------------------------------------- #
N_DMELDS = (N_SLOTS - 4) // 2                    # meld variants (with / without jokers in pairs)


def _double(h, opened, meld_count, swap_ok, gosterge, tc, tur_wait):
    g1 = jax.nn.one_hot(jnp.maximum(gosterge, 0), K, dtype=jnp.int32) * swap_ok
    hs = h + g1                                                                  # gösterge pair folded in
    ns = hs.sum()
    keep = 1 + swap_ok.astype(jnp.int32)                                         # +1: the given-up card
    tcs = jnp.maximum(tc, 0)

    # candidate 3-4 melds ranked by how many cards meld + pairs-from-the-rest lay down
    ids, ok = hand_melds(hs)
    size = MELD_SIZE[ids]
    mcn = MELD_CARDS[ids][:, :JOKER].astype(F32)
    hn = hs[:JOKER]
    broken = mcn @ (hn == 2).astype(F32)
    spent = mcn @ (hn == 1).astype(F32)
    mj = MELD_CARDS[ids, JOKER].astype(F32)
    natp = (hn >= 2).sum() - broken
    sing = (hn == 1).sum() - spent + broken
    capm = (ns - size - keep) // 2
    npm = jnp.minimum(natp + jnp.minimum(hs[JOKER] - mj, sing), capm)
    sc = jnp.where(ok & (size <= 4) & (npm >= 4), (size + 2 * npm) * 1024.0 + MELD_VALUE[ids], NEG)
    tv, ti = jax.lax.top_k(sc, N_DMELDS)
    mok = tv > NEG / 2
    mids = jnp.where(mok, ids[ti], -1)

    v_meld = jnp.concatenate([jnp.array([-1, -1, -1], jnp.int32), mids, mids, mids[:1]])
    v_usej = jnp.concatenate([jnp.array([True, False, True]), jnp.ones(N_DMELDS, bool),
                              jnp.zeros(N_DMELDS, bool), jnp.array([True])])
    v_min = jnp.concatenate([jnp.array([False, False, True]), jnp.zeros(2 * N_DMELDS, bool),
                             jnp.array([True])])
    v_mok = jnp.concatenate([jnp.array([True, True, True]), mok, mok, mok[:1]])

    def variant(meld, usej, mn):
        mc = MELD_CARDS[jnp.maximum(meld, 0)].astype(jnp.int32) * (meld >= 0)
        rest = hs - mc
        hh = jnp.where(usej, rest, rest.at[JOKER].set(0))
        cap_full = (ns - mc.sum() - keep) // 2
        need = jnp.where(opened, 1, jnp.where(meld >= 0, 4, 5))
        np_, cons = max_pairs(hh, jnp.where(mn, jnp.minimum(need, cap_full), cap_full),
                              first=jnp.where(swap_ok, gosterge, -1),     # the free pair goes down first
                              prefer=jnp.where(mn, PENALTY, 0))           # fewer: lay the costly pairs
        np_full, _ = max_pairs(hh, cap_full)
        return mc, cons, np_, rest - cons, np_full

    mc, cons, npairs, left, np_full = jax.vmap(variant)(v_meld, v_usej, v_min)    # [S, ...]
    # the gösterge swap gives up the worst leftover card to the stock bottom (never the
    # gösterge itself -- that would just hand it back)
    not_g = jnp.arange(K) != jnp.maximum(gosterge, 0)
    rank = jnp.where((left == 1) & NOT_JOKER & not_g, 1000 + PENALTY,
                     jnp.where((left > 0) & NOT_JOKER & not_g, PENALTY,
                               jnp.where(left > 0, -500, -10_000)))
    give = jnp.where(swap_ok, jnp.argmax(rank, -1), -1)
    left = left - jax.nn.one_hot(jnp.maximum(give, 0), K, dtype=jnp.int32) * swap_ok

    has_meld = v_meld >= 0
    first = ~opened
    shape_ok = jnp.where(first, jnp.where(has_meld, (npairs >= 4) & (meld_count == 0), npairs >= 5),
                         (~has_meld) & (npairs >= 1))
    joker_dup = (~v_usej) & (h[JOKER] == 0)                                      # same as the joker variant
    valid = v_mok & shape_ok & (left.sum(-1) >= 1) & ~joker_dup & ~(v_min & (npairs >= np_full))
    only_joker_left = (left.sum(-1) == 1) & (left[:, JOKER] == 1)
    tur_fin = (v_mok & ~v_usej & ~v_min & (mc[:, JOKER] == 0) & only_joker_left
               & ~swap_ok)                                                       # joker-free 14 + joker
    tur_c = v_mok & ~v_min & only_joker_left & ~swap_ok
    valid = jnp.where(tur_wait, tur_fin, valid)

    jpair_single = (cons == 1) & NOT_JOKER                                       # singles paired with a joker
    meld_jrepl = JOKER_REPL[jnp.maximum(v_meld, 0)] & has_meld[:, None] & (mc[:, JOKER:JOKER + 1] > 0)
    waits = (tur_c[:, None] & (jpair_single | meld_jrepl)).any(0)
    isl_k = ACCEPT[jnp.maximum(v_meld, 0)] & has_meld[:, None] & NOT_JOKER
    melds4 = jnp.stack([v_meld, jnp.full(N_SLOTS, -1), jnp.full(N_SLOTS, -1),
                        jnp.full(N_SLOTS, -1)], 1)
    return dict(
        valid=valid, melds=jnp.where(valid[:, None], melds4, -1), pairs=cons,
        swap=jnp.broadcast_to(swap_ok, (N_SLOTS,)), give=jnp.where(valid, give, -1).astype(jnp.int32),
        left=left, pts=jnp.where(has_meld, MELD_VALUE[jnp.maximum(v_meld, 0)], 0).astype(F32),
        laid=(mc.sum(-1) + 2 * npairs).astype(F32), rem=left.sum(-1).astype(F32),
        lay_ok=jnp.ones(N_SLOTS, bool), est=jnp.where(valid, left.sum(-1), 99).astype(F32),
        jok_used=(mc[:, JOKER] + cons[:, JOKER]).astype(F32), uses_tc=(mc[:, tcs] + cons[:, tcs]) > 0,
        isl_k=isl_k, n_melds=has_meld.astype(F32), n_pairs=npairs.astype(F32),
        dbl_route=jnp.ones(N_SLOTS), tur_complete=tur_c.any(), tur_waits=waits)


# --------------------------------------------------------------------------- #
# greedy "could I open with this card" (look-ahead for the take decision)
# --------------------------------------------------------------------------- #
def greedy_open_with(hand: jax.Array, card: jax.Array, barrier: jax.Array) -> jax.Array:
    """Could a closed normal hand open using `card` (e.g. the top discard)? Best meld with the
    card first, then the highest-value melds that still fit (keeping >= 1 card)."""
    h = hand.at[card].add(1)
    ids, ok = hand_melds(h)
    with_c = ok & (MELD_CARDS[ids, card] > 0)
    i0 = jnp.argmax(jnp.where(with_c, MELD_SIZE[ids] * 100 + MELD_VALUE[ids], -1))
    ok0 = with_c[i0]
    m0 = ids[i0]
    avail = h - MELD_CARDS[m0].astype(jnp.int32) * ok0
    pts = MELD_VALUE[m0] * ok0
    laid = MELD_SIZE[m0] * ok0
    total = h.sum()
    for _ in range(3):
        ids, ok = hand_melds(avail)
        okk = ok & (total - laid - MELD_SIZE[ids] >= 1)
        i = jnp.argmax(jnp.where(okk, MELD_VALUE[ids], -1))
        take = okk[i]
        avail = avail - MELD_CARDS[ids[i]].astype(jnp.int32) * take
        pts = pts + MELD_VALUE[ids[i]] * take
        laid = laid + MELD_SIZE[ids[i]] * take
    remaining = total - laid
    return ok0 & (remaining >= 1) & ((pts >= barrier) | (remaining == 1))


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def generate(h, *, opened, dbl, barrier, pend_closed, tc, works, unseen, tur_wait, swap_ok,
             gosterge, meld_count, go, use_go):
    """Laydown candidates for one seat: both routes are built and the seat's route is selected;
    slot 0 then takes the exact go-out from `goout.solve` (`go`) whenever one exists (`use_go`:
    the table phase). A frozen tur hand is only offered that finish."""
    nr = _normal(h, opened, barrier, pend_closed, tc, works, tur_wait)
    # the gösterge swap is its own step (the player picks the card it gives); only the exact
    # go-out (slot 0) still folds it in -- the hand ends at once, so the give cannot matter
    dr = _double(h, opened, meld_count, jnp.zeros((), bool), gosterge, tc, tur_wait)
    r = {k: jnp.where(dbl, dr[k], nr[k]) for k in dr}
    valid = r["valid"] & ~tur_wait
    goes_out = valid & (r["rem"] == 1)

    gw = use_go & go["found"]
    m0 = go["melds"]
    mok = m0 >= 0
    mc0 = (MELD_CARDS[jnp.maximum(m0, 0)].astype(jnp.int32) * mok[:, None]).sum(0)
    laid0 = mc0 + go["pairs"]
    sw0 = dbl & swap_ok & ~tur_wait

    def put(a, x):                      # exact go-out first, the other options shift down one
        shifted = jnp.concatenate([jnp.asarray(x, a.dtype)[None], a[:-1]], 0)
        return jnp.where(gw, shifted, a)

    valid, goes_out = put(valid, True), put(goes_out, True)
    melds, pairs = put(r["melds"], m0), put(r["pairs"], go["pairs"])
    swap = put(r["swap"], sw0)
    give = put(r["give"], jnp.where(sw0, go["give"], -1))
    left = put(r["left"], jax.nn.one_hot(jnp.maximum(go["left"], 0), K, dtype=jnp.int32))
    pts = put(r["pts"], go["val"])
    laid = put(r["laid"], laid0.sum())
    rem = put(r["rem"], 1 + go["lay"].sum())
    jok = put(r["jok_used"], laid0[JOKER])
    utc = put(r["uses_tc"], go["uses_tc"])
    isl_k = put(r["isl_k"], (ACCEPT[jnp.maximum(m0, 0)] & mok[:, None]).any(0) & NOT_JOKER)
    n_melds = put(r["n_melds"], mok.sum())
    n_pairs = put(r["n_pairs"], go["npairs"])
    layoff = jnp.zeros(N_SLOTS, bool).at[0].set(gw & (go["lay"].sum() > 0))
    dbl_route = put(r["dbl_route"], r["dbl_route"][0])
    feat = _features(left, pts, laid, rem, left.sum(-1), goes_out, jok, utc, isl_k.sum(-1),
                     (isl_k * unseen).sum(-1), n_melds, n_pairs, swap,
                     jnp.broadcast_to(~opened, (N_SLOTS,)), dbl_route)
    return dict(valid=valid, melds=melds, pairs=pairs, swap=swap, give=give, layoff=layoff,
                goes_out=goes_out, feat=feat, isler=isl_k.sum(-1),
                best_open=nr["best_open"], can_open=nr["can_open"], best_any=nr["best_any"])
