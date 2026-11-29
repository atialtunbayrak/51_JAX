"""Joker swaps, joker lay-offs and işlek cards.

* Swap: an opened player lays off the card a table joker stands for and takes the joker into
  hand (a run's joker cell, the missing suit of a 4-card set with a joker, or the card of a
  joker pair). A 3-card set never gives its joker back.
* Joker lay-off: a joker can go onto any spot a natural card could take, never onto a joker.
* İşlek: a card that a table meld or joker pair would take. Nobody may discard one except as
  the finishing discard (waived if every card in hand is işlek).

Tables (row NM = empty slot): SWAP [NM+1, K] is the meld after card k replaces a joker, else
-1; JLAY [NM+1, 2] is the meld after laying a joker on the low / high end, else -1.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from . import tables

K, JOKER, NM = tables.K, tables.JOKER, tables.NUM_MELDS


def _card(s, v):
    return s * 13 + (0 if v == 14 else v - 1)


def _build():
    MC = tables.MELD_CARDS_NP.astype(np.int64)
    kind = tables.MELD_KIND_NP
    ws, wst, wl, pat = tables.WIN_SUIT_NP, tables.WIN_START_NP, tables.WIN_LEN_NP, tables.PAT_ID_NP
    win_id, run = {}, {}
    for w in range(len(ws)):
        win_id[(int(ws[w]), int(wst[w]), int(wl[w]))] = w
        for a in range(15):
            for b in range(15):
                m = pat[w, a, b]
                if m >= 0:
                    run[int(m)] = (w, int(ws[w]), int(wst[w]), int(wl[w]), [c for c in (a, b) if c > 0])
    set_key = {}
    for m in tables.SET_IDS_NP:
        nat = tuple(sorted(np.nonzero(MC[m, :JOKER])[0].tolist()))
        set_key[(nat, int(MC[m, JOKER]))] = int(m)

    def run_id(s, start, length, jc):
        w = win_id.get((s, start, length))
        if w is None:
            return -1
        jc = sorted(jc) + [0, 0]
        return int(pat[w, jc[0], jc[1]])

    swap = np.full((NM + 1, K), -1, np.int32)
    jlay = np.full((NM + 1, 2), -1, np.int32)
    for m in range(NM):
        if kind[m] == 0:
            w, s, start, length, jc = run[m]
            end = start + length - 1
            for c in jc:                                   # the natural at a joker cell swaps it out
                k = _card(s, c)
                swap[m, k] = run_id(s, start, length, [x for x in jc if x != c])
            if len(jc) < 2:                                # a joker onto either free end
                if start > 1:
                    jlay[m, 0] = run_id(s, start - 1, length + 1, jc + [start - 1])
                if end < 14:
                    jlay[m, 1] = run_id(s, start, length + 1, jc + [end + 1])
        else:
            nat = np.nonzero(MC[m, :JOKER])[0].tolist()
            nj = int(MC[m, JOKER])
            rank = nat[0] % 13
            suits = [k // 13 for k in nat]
            size = len(nat) + nj
            if size == 4 and nj >= 1:                      # a quad with a joker: the missing suit swaps it
                for s in range(4):
                    if s not in suits:
                        k = s * 13 + rank
                        swap[m, k] = set_key[(tuple(sorted(nat + [k])), nj - 1)]
            if size == 3 and nj < 2:                       # a joker onto a triplet -> quad
                jlay[m, 0] = set_key[(tuple(sorted(nat)), nj + 1)]
    return swap, jlay


SWAP_NP, JLAY_NP = _build()
SWAP = jnp.asarray(SWAP_NP)
JLAY = jnp.asarray(JLAY_NP)
_LAYP = np.full((NM + 1, K), -1, np.int32)
_LAYP[:NM] = tables.LAYOFF_NP
LAYP = jnp.asarray(_LAYP)                                   # normal lay-off (row NM = empty)


def joker_pairs(pair_cards):
    """[P, K] bool: natural k is the card of a joker pair (card + JK) on the table."""
    return (pair_cards[:, :JOKER] == 1) & (pair_cards[:, JOKER:JOKER + 1] >= 1)


def islek(meld_ids, pair_cards):
    """[K] bool: naturals the table would take (lay-off onto a meld, or swap for a joker)."""
    ids = meld_ids.reshape(-1)
    row = jnp.where(ids >= 0, ids, NM)
    take = ((LAYP[row] >= 0) | (SWAP[row] >= 0)).any(0)
    jp = joker_pairs(pair_cards).any(0)
    return take.at[:JOKER].set(take[:JOKER] | jp).at[JOKER].set(False)


def joker_spots(meld_ids):
    """bool: some table meld has a free spot for a joker (a run end or a triplet)."""
    ids = meld_ids.reshape(-1)
    row = jnp.where(ids >= 0, ids, NM)
    return (JLAY[row] >= 0).any()


def _swap2():
    """Per meld, up to 2 (card, result) joker swaps -- lets the go-out search swap any card,
    not only the one it is currently placing (a swapped-in joker may be needed earlier)."""
    kk = np.full((NM + 1, 2), K, np.int32)
    mm = np.full((NM + 1, 2), -1, np.int32)
    for m in range(NM):
        ks = np.nonzero(SWAP_NP[m] >= 0)[0][:2]
        kk[m, :len(ks)] = ks
        mm[m, :len(ks)] = SWAP_NP[m, ks]
    return jnp.asarray(kk), jnp.asarray(mm)


SW2K, SW2M = _swap2()                                               # [NM+1, 2] card / result


def _beyond():
    """[NM+1, 2] the natural just past a joker laid at a run's low / high end (K = none): a
    mid-turn joker lay-off only matters if that card can follow; otherwise it can wait until
    every natural is placed (same result), which keeps the go-out search small."""
    b = np.full((NM + 1, 2), K, np.int32)
    ws, wst, wl, pat = tables.WIN_SUIT_NP, tables.WIN_START_NP, tables.WIN_LEN_NP, tables.PAT_ID_NP
    for w in range(len(ws)):
        s, start, end = int(ws[w]), int(wst[w]), int(wst[w] + wl[w] - 1)
        ids = pat[w][pat[w] >= 0]
        if start - 2 >= 1:
            b[ids, 0] = _card(s, start - 2)
        if end + 2 <= 14:
            b[ids, 1] = _card(s, end + 2)
    b[tables.SET_IDS_NP] = K
    return jnp.asarray(b)


JBEYOND = _beyond()
