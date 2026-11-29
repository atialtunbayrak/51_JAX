"""Exact go-out search: can this hand lay down everything but one card this turn?

The candidate list only combines the top melds, so it could miss go-outs that need lay-offs or
a double's pairs. This search answers exactly and builds the laydown.

It is a fixed-shape breadth-first search. Each level takes the lowest card still in hand and
branches on its role: a new meld starting at it, a lay-off onto a table meld, a pair, or the
final discard. Equal states are merged by hash, and states in which some card can no longer
be used are pruned (this never removes a real go-out). The frontier holds CAP=64 states; a
position that overflows is re-run with CAP_BIG=1024. Within capacity the search is exact.
It also reports whether the hand is a complete tur hand and which cards would free its joker.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from . import tables
from . import jokers as _jk

K = tables.K
JOKER = tables.JOKER
NM = tables.NUM_MELDS
CAP = 64                         # frontier capacity of the fast pass
CAP_BIG = 1024                   # re-run capacity for the (rare) positions where the fast pass overflows
MAX_LEVELS = 26                  # each level places a natural or a joker (+ swaps), + harvest
OWN = 1                          # extra table slot: a double's own new meld (lay-offs onto it)


def _card(s, v):
    return s * 13 + (0 if v == 14 else v - 1)


def _build():
    MC = tables.MELD_CARDS_NP.astype(np.int64)
    ws, wst, wl, pat = tables.WIN_SUIT_NP, tables.WIN_START_NP, tables.WIN_LEN_NP, tables.PAT_ID_NP
    run_suit = np.full(NM + 1, -1, np.int32)
    run_start = np.zeros(NM + 1, np.int32)
    run_end = np.zeros(NM + 1, np.int32)
    for w in range(len(ws)):
        ids = pat[w][pat[w] >= 0]
        run_suit[ids], run_start[ids], run_end[ids] = ws[w], wst[w], wst[w] + wl[w] - 1
    is_run = np.zeros(NM + 1, bool)
    is_run[:NM] = tables.MELD_KIND_NP == 0

    # low-end extension: run m extended down to value v with naturals (v..start-1)
    lay = tables.LAYOFF_NP
    lowext = np.full((NM + 1, 15), -1, np.int32)
    for m in np.nonzero(is_run[:NM])[0]:
        cur = m
        for v in range(run_start[m] - 1, 0, -1):
            cur = lay[cur, _card(run_suit[m], v)]
            if cur < 0:
                break
            lowext[m, v] = cur

    set_key = {}
    for m in tables.SET_IDS_NP:
        set_key[(tuple(np.nonzero(MC[m, :JOKER])[0]), int(MC[m, JOKER]))] = int(m)

    lists = []
    for k in range(52):
        s, r = divmod(k, 13)
        r += 1
        vals = (1, 14) if r == 1 else (r,)
        out = []
        for w in range(len(ws)):
            if ws[w] != s or wl[w] > 5:
                continue
            cells = list(range(wst[w], wst[w] + wl[w]))
            if sum(c in vals for c in cells) != 1:
                continue
            forced = [c for c in cells if _card(s, c) < k]          # lower naturals are gone
            opt = [c for c in cells if _card(s, c) > k]
            for extra in range(0, 3 - len(forced)):
                for ex in itertools.combinations(opt, extra):
                    jc = sorted(forced + list(ex))
                    if len(jc) <= 2:
                        m = pat[w, jc[0] if jc else 0, jc[1] if len(jc) > 1 else 0]
                        if m >= 0:
                            out.append(int(m))
        higher = [t for t in range(4) if t > s]
        for n in range(len(higher) + 1):
            for tt in itertools.combinations(higher, n):
                for j in range(3):
                    if 3 <= 1 + n + j <= 4:
                        nat = tuple(sorted([k] + [t * 13 + r - 1 for t in tt]))
                        out.append(set_key[(nat, j)])
        lists.append(out)
    om = max(map(len, lists))
    anch = np.full((52, om), -1, np.int32)
    for k, lst in enumerate(lists):
        anch[k, :len(lst)] = lst
    nat5 = np.full((52, om, 5), K, np.int32)
    for k in range(52):
        for o, m in enumerate(anch[k]):
            if m >= 0:
                ks = np.nonzero(MC[m, :JOKER])[0]
                nat5[k, o, :len(ks)] = ks
    am = np.maximum(anch, 0)
    jcell = np.full((52, om, 2), K, np.int32)          # kinds a run option's jokers stand for
    for k in range(52):
        for o, m in enumerate(anch[k]):
            if m >= 0 and tables.MELD_KIND_NP[m] == 0:
                cells = [c for c in range(run_start[m], run_end[m] + 1)]
                nat = set(np.nonzero(MC[m, :JOKER])[0].tolist())
                jc = [_card(run_suit[m], c) for c in cells if _card(run_suit[m], c) not in nat]
                jcell[k, o, :len(jc)] = jc
    size = np.where(anch >= 0, MC[am].sum(-1), 0).astype(np.int32)
    jk = np.where(anch >= 0, MC[am, JOKER], 0).astype(np.int32)

    rng = np.random.RandomState(51_2026)
    def rnd(*shape):
        return (rng.randint(1, 2 ** 31, size=shape, dtype=np.int64) * 2 + 1).astype(np.uint64)
    r1, r2 = rnd(K), rnd(K)
    m64 = np.uint64(2 ** 32)
    hm1 = ((MC.astype(np.uint64) * r1[None]).sum(1) % m64).astype(np.uint32)
    hm2 = ((MC.astype(np.uint64) * r2[None]).sum(1) % m64).astype(np.uint32)
    ck = np.array([[K] + [_card(s, v) for v in range(1, 15)] for s in range(4)], np.int32)  # [4, 15]
    pr1 = np.zeros((4, 15), np.uint64)
    pr2 = np.zeros((4, 15), np.uint64)
    for s in range(4):
        for v in range(1, 15):
            pr1[s, v] = (pr1[s, v - 1] + r1[ck[s, v]]) % m64
            pr2[s, v] = (pr2[s, v - 1] + r2[ck[s, v]]) % m64
    # structure of every run meld (window, joker cells) and window lookup -> merging run pieces
    m_ja = np.zeros(NM + 1, np.int32)
    m_jb = np.zeros(NM + 1, np.int32)
    win_id = np.full((4, 15, 15), -1, np.int32)                     # [suit, start, length]
    for w in range(len(ws)):
        win_id[ws[w], wst[w], wl[w]] = w
        for a in range(15):
            for b in range(15):
                m = pat[w, a, b]
                if m >= 0:
                    m_ja[m], m_jb[m] = a, b
    acc = np.zeros((NM + 1, K), bool)
    acc[:NM] = lay >= 0
    layp = np.full((NM + 1, K), -1, np.int32)
    layp[:NM] = lay
    misc = rnd(2, 64)
    return dict(
        ANCH=anch, NAT5=nat5, ASIZE=size, AJK=jk, ASMALL=(size <= 4), JCELL=jcell,
        ANAT=np.where(anch >= 0, MC[am, :JOKER].sum(-1), 0).astype(np.int32),
        RUN_SUIT=run_suit, RUN_START=run_start, RUN_END=run_end, IS_RUN=is_run, LOWEXT=lowext,
        ACC=acc, LAYP=layp, R1=r1.astype(np.uint32), R2=r2.astype(np.uint32),
        HM1=hm1, HM2=hm2, PR1=pr1.astype(np.uint32), PR2=pr2.astype(np.uint32), CK=ck,
        MISC1=misc[0].astype(np.uint32), MISC2=misc[1].astype(np.uint32),
        M_JA=m_ja, M_JB=m_jb, WIN_ID=win_id, PAT=pat.astype(np.int32))


_NP = _build()
_J = {k: jnp.asarray(v) for k, v in _NP.items()}
OM = int(_NP["ANCH"].shape[1])
_MC = jnp.asarray(tables.MELD_CARDS_NP.astype(np.int32))
_MV = jnp.asarray(tables.MELD_VALUE_NP.astype(np.int32))
_REPL = jnp.asarray(tables.JOKER_REPL_NP.astype(bool))
_U32 = jnp.uint32
# misc hash multipliers: [0..31] table slots, 40 lu, 41 gu, 42 tu, 43 meld count, 46 tm
_SLOT = slice(0, 32)


def _neg(x):
    return jnp.zeros_like(x) - x                       # uint32 wrap-around negation


def _u(x):
    return jax.lax.bitcast_convert_type(x.astype(jnp.int32), _U32)


def _empty_front(nt, F):
    zK = jnp.zeros((F, K), jnp.int32)
    return dict(U=zK, tab=jnp.full((F, nt), -1, jnp.int32), lu=jnp.zeros(F, bool),
                gu=jnp.zeros(F, bool), tu=jnp.zeros(F, bool), tm=jnp.zeros(F, bool), lo=jnp.zeros(F, bool),
                nm=jnp.zeros(F, jnp.int32), npairs=jnp.zeros(F, jnp.int32),
                val=jnp.zeros(F, jnp.int32), melds=jnp.full((F, 4), -1, jnp.int32),
                pairs=zK, lay=zK, left=jnp.full(F, -1, jnp.int32), give=jnp.full(F, -1, jnp.int32),
                waits=jnp.zeros((F, K), bool), h1=jnp.zeros(F, _U32), h2=jnp.zeros(F, _U32),
                alive=jnp.zeros(F, bool))


def _cover(U, tab, lu, gu, nm, *, dbl, meld_ok0, allow_lay, tur, swap, jp=None):
    """Over-approximation of which naturals in U [F, K] could still be melded, paired or laid off
    (never marks a placeable card as stuck, so pruning on it is exact). Returns cov [F, 52],
    unc (stuck cards) [F], free (leftover slots) [F] and helpers the options reuse."""
    F = U.shape[0]
    rows = jnp.arange(F)
    nat = U[:, :JOKER] > 0
    jav = U[:, JOKER]
    curc0 = jnp.where(tab >= 0, tab, NM)
    swp = _jk.SWAP[curc0]                                                # [F, nt, K]
    jp = jnp.full((F, 2), -1, jnp.int32) if jp is None else jp            # joker pairs still there
    n_src = (swp >= 0).any(-1).sum(-1) + (jp >= 0).sum(-1)                # jokers a swap could win
    jok = jnp.minimum(jav + jnp.where(allow_lay, n_src, 0), 2)
    P = nat.reshape(F, 4, 13)
    P14 = jnp.concatenate([jnp.zeros((F, 4, 1), bool), P, P[:, :, :1]], -1)    # cells 0..14
    Q = jnp.where(P14, 0, 1).at[:, :, 0].set(99)
    Qp = jnp.concatenate([jnp.full((F, 4, 2), 99), Q, jnp.full((F, 4, 2), 99)], -1)  # cells -2..16
    idx = jnp.arange(1, 15)
    w1 = Qp[:, :, idx] + Qp[:, :, idx + 1]
    w2 = Qp[:, :, idx + 1] + Qp[:, :, idx + 3]
    w3 = Qp[:, :, idx + 3] + Qp[:, :, idx + 4]
    run_v = jnp.minimum(jnp.minimum(w1, w2), w3) <= jok[:, None, None]         # v = 1..14
    run_c = run_v[:, :, :13].at[:, :, 0].set(run_v[:, :, 0] | run_v[:, :, 13])
    meld_ok = meld_ok0 & (~dbl | (nm == 0))
    cnt = P.sum(1)
    set_c = (cnt[:, None, :] - 1 + jok[:, None, None]) >= 2
    mcov = meld_ok[:, None, None] & (run_c | set_c)
    pcov = dbl & ((U[:, :JOKER] >= 2) | (jok[:, None] >= 1)).reshape(F, 4, 13)   # incl. swappable jokers
    curc = jnp.where(tab >= 0, tab, NM)
    jpc = (jp[:, :, None] == jnp.arange(JOKER)[None, None, :]).any(1)
    direct = (_J["ACC"][curc].any(1)[:, :JOKER] | (swp >= 0).any(1)[:, :JOKER] | jpc).reshape(F, 4, 13)
    isr, rs = _J["IS_RUN"][curc], _J["RUN_SUIT"][curc]
    ra, rb = _J["RUN_START"][curc], _J["RUN_END"][curc]
    # consecutive present cells going up / down from each cell
    up_l, dn_l = [jnp.zeros((F, 4), jnp.int32)], [jnp.zeros((F, 4), jnp.int32)]
    for c in range(14, 0, -1):
        up_l.append(jnp.where(P14[:, :, c], up_l[-1] + 1, 0))
    up = jnp.stack([jnp.zeros((F, 4), jnp.int32)] + up_l[::-1], -1)        # cells 0..15
    for c in range(1, 15):
        dn_l.append(jnp.where(P14[:, :, c], dn_l[-1] + 1, 0))
    dn = jnp.stack(dn_l, -1)                               # cells 0..14
    rsc = jnp.maximum(rs, 0)
    upb = up[rows[:, None], rsc, jnp.clip(rb + 1, 0, 15)]
    dna = dn[rows[:, None], rsc, jnp.clip(ra - 1, 0, 14)]
    cells = jnp.arange(15)
    reach = isr[..., None] & ((((cells >= rb[..., None] + 2) & (cells <= rb[..., None] + upb[..., None]))
                   | ((cells <= ra[..., None] - 2) & (cells >= ra[..., None] - dna[..., None]))))
    reach = (jax.nn.one_hot(rsc, 4, dtype=bool)[..., :, None] & reach[..., None, :]).any(1)  # [F,4,15]
    lay_c = reach[:, :, 1:14].at[:, :, 0].set(reach[:, :, 1] | reach[:, :, 14])
    # a joker laid at a run end bridges a gap: any card of a suit with a table run may reach it
    run_suit = (jax.nn.one_hot(rsc, 4, dtype=bool) & isr[..., None]).any(1)         # [F, 4]
    lay_c = lay_c | ((jok >= 1)[:, None, None] & run_suit[:, :, None])
    lcov = allow_lay & (direct | lay_c)
    cov = (P & (mcov | pcov | lcov)).reshape(F, 52)
    unc = (U[:, :JOKER] * ~cov).sum(-1)
    free = (~lu & ~tur).astype(jnp.int32) + (swap & ~gu).astype(jnp.int32)
    lay_k = (P & lcov).reshape(F, 52)
    return cov, unc, free, up, isr, rs, ra, rb, curc, lay_k


def root_ok(X, table, *, opened, dbl, tur, swap, meld_count, jp_kind=None, **_):
    """Cheap exact pre-check: False means no go-out exists (some card can't be placed)."""
    tab = jnp.concatenate([table.astype(jnp.int32), jnp.full((OWN,), -1, jnp.int32)])[None]
    f = jnp.zeros((1,), bool)
    _, unc, free, *_r = _cover(X[None].astype(jnp.int32), tab, f, f, jnp.zeros((1,), jnp.int32), dbl=dbl,
                               meld_ok0=~dbl | (~opened & (meld_count == 0)), allow_lay=~tur, tur=tur,
                               swap=swap, jp=None if jp_kind is None else jp_kind[None])
    return unc[0] <= free[0]


def merge_runs(melds):
    """Join touching same-suit run pieces (e.g. A-5 + 6-10 + J-A -> the full A..A run) while
    the joined run keeps <= 2 jokers. The search lays runs as 3-5 card pieces; this restores
    the natural long runs for the laydown (same cards, same points)."""
    m = melds
    for _ in range(3):
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                a, b = m[i], m[j]
                ac, bc = jnp.where(a >= 0, a, NM), jnp.where(b >= 0, b, NM)
                runs = (a >= 0) & (b >= 0) & _J["IS_RUN"][ac] & _J["IS_RUN"][bc]
                s = _J["RUN_SUIT"][ac]
                touch = runs & (s == _J["RUN_SUIT"][bc]) & (_J["RUN_END"][ac] + 1 == _J["RUN_START"][bc])
                js = jnp.stack([_J["M_JA"][ac], _J["M_JB"][ac], _J["M_JA"][bc], _J["M_JB"][bc]])
                nj = (js > 0).sum()
                jsort = jnp.sort(jnp.where(js > 0, js, 99))
                ja, jb = jnp.where(jsort[0] < 99, jsort[0], 0), jnp.where(jsort[1] < 99, jsort[1], 0)
                start = _J["RUN_START"][ac]
                length = _J["RUN_END"][bc] - start + 1
                w = _J["WIN_ID"][jnp.maximum(s, 0), jnp.clip(start, 0, 14), jnp.clip(length, 0, 14)]
                new = jnp.where(w >= 0, _J["PAT"][jnp.maximum(w, 0), ja, jb], -1)
                ok = touch & (nj <= 2) & (length <= 14) & (new >= 0)
                m = jnp.where(ok, m.at[i].set(new).at[j].set(-1), m)
    order = jnp.argsort(m < 0, stable=True)                        # compact: melds first
    return m[order]


def solve_batch(inp, need, chunk, cap=CAP):
    """`solve` over a batch, run only for the entries with `need` (packed into chunks of `chunk`
    so the expensive search skips the ~80% of positions the pre-check already rules out).
    Entries without `need` come back as not found (all-zero fields)."""
    B = need.shape[0]
    Q = max(1, min(int(chunk), B))
    vs = jax.vmap(lambda x: solve(**x, cap=cap))
    order = jnp.concatenate([jnp.argsort(~need, stable=True).astype(jnp.int32), jnp.zeros((Q,), jnp.int32)])
    n = need.sum()
    sub0 = jax.tree.map(lambda a: a[:Q], inp)
    shapes = jax.eval_shape(vs, sub0)
    out = jax.tree.map(lambda sd: jnp.zeros((B,) + sd.shape[1:], sd.dtype), shapes)

    def body(c):
        i, out = c
        idx = jax.lax.dynamic_slice(order, (i * Q,), (Q,))
        ok = (i * Q + jnp.arange(Q)) < n
        r = vs(jax.tree.map(lambda a: a[idx], inp))
        dest = jnp.where(ok, idx, B)
        out = jax.tree.map(lambda o, v: o.at[dest].set(v, mode="drop"), out, r)
        return i + 1, out

    _, out = jax.lax.while_loop(lambda c: c[0] * Q < n, body, (jnp.int32(0), out))
    return out


def solve(X, table, *, opened, dbl, barrier, pend, tc, tur, swap, g, meld_count, cap=CAP,
          jp_kind=None, jp_owner=None, lay_budget=99, elden_ok=None):
    """Exact go-out for the multiset `X` [K] (the gösterge already added when `swap`) against
    the table meld ids `table` [NT0] (-1 = empty). Returns a dict: found, jleft (finishes by
    discarding a joker), witness (melds [4] / own meld, pairs [K], lay [K] cards laid off,
    table_after [NT0], left / give kinds, val, npairs, nm, uses_tc), tur (complete tur hand)
    and waits [K] (cards that would free its joker), overflow (diagnostic), lays_off.

    `elden_ok` (default: closed) -- a go-out now would still be an elden (nothing laid off this
    turn yet). An elden puts the whole hand down as the player's own melds / pairs: laying off
    onto the table in the same turn makes it a normal finish. So the
    search ranks x4 (joker last, no lay-offs) > x2 (no lay-offs) > go-outs with lay-offs."""
    X = X.astype(jnp.int32)
    nt0 = table.shape[0]
    nt = nt0 + OWN
    F = int(cap)
    G = 2 * F
    tab0 = jnp.concatenate([table.astype(jnp.int32), jnp.full((OWN,), -1, jnp.int32)])
    allow_lay = ~tur
    meld_ok0 = ~dbl | (~opened & (meld_count == 0))
    tur_rel = ~tur & ~opened & ~swap & (X[JOKER] >= 2)
    tcv = jnp.where(tc >= 0, tc, -100)
    xtot = X.sum()
    jp_kind = jnp.full((2,), -1, jnp.int32) if jp_kind is None else jp_kind.astype(jnp.int32)
    budget = jnp.asarray(lay_budget, jnp.int32)          # a double lays off once per turn
    elden_ok = ~opened if elden_ok is None else jnp.asarray(elden_ok, bool)

    fr = _empty_front(nt, F)
    fr["nlay"] = jnp.zeros(F, jnp.int32)
    fr["jpu"] = jnp.zeros((F, 2), bool)
    fr["U"] = fr["U"].at[0].set(X)
    fr["tab"] = fr["tab"].at[0].set(tab0)
    fr["alive"] = fr["alive"].at[0].set(True)
    acc = dict(score=jnp.int32(-1), U=X, tab=tab0, lu=jnp.bool_(False), tu=jnp.bool_(False), tm=jnp.bool_(False),
               lo=jnp.bool_(False),
               nm=jnp.int32(0), npairs=jnp.int32(0), val=jnp.int32(0),
               melds=jnp.full(4, -1, jnp.int32), pairs=jnp.zeros(K, jnp.int32),
               lay=jnp.zeros(K, jnp.int32), left=jnp.int32(-1), give=jnp.int32(-1),
               jpu=jnp.zeros(2, bool),
               tur=jnp.bool_(False), waits=jnp.zeros(K, bool), overflow=jnp.bool_(False))

    def harvest(fr, acc):
        U = fr["U"]
        done = fr["alive"] & ~(U[:, :JOKER] > 0).any(-1)
        jl = U[:, JOKER]
        lu = fr["lu"]
        comp = (done & jnp.where(lu, jl == 0, jl == 1) & (~swap | fr["gu"]) & (~tur | ~lu)
                & (xtot - 1 - swap.astype(jnp.int32) >= 1))           # lays down >= 1 card
        nm, npairs, val, tu, tm, lo = fr["nm"], fr["npairs"], fr["val"], fr["tu"], fr["tm"], fr["lo"]
        # the taken card: a closed normal player opens WITH it (in a meld); an opened player
        # must use it (meld / pair / lay-off); a closed double has no obligation
        normal_ok = jnp.where(opened, ~pend | tu,
                              (nm >= 1) & (~lo | (val >= barrier)) & (~pend | tm))
        dbl_ok = jnp.where(opened, ~pend | tu,
                           ((npairs >= 5) & (nm == 0)) | ((npairs >= 4) & (nm == 1)))
        comp = comp & jnp.where(dbl, dbl_ok, normal_ok)
        eld = (elden_ok & ~lo).astype(jnp.int32)                     # still an elden (x2 / x4)
        score = jnp.where(comp, (2 + (~lu).astype(jnp.int32) + 2 * eld) * 4096 + jnp.minimum(val, 4095),
                          -1)
        i = jnp.argmax(score)
        better = score[i] > acc["score"]
        new = dict(acc)
        for f in ("U", "tab", "lu", "tu", "tm", "lo", "nm", "npairs", "val", "melds", "pairs", "lay",
                  "left", "give"):
            new[f] = jnp.where(better, fr[f][i], acc[f])
        new["score"] = jnp.maximum(acc["score"], score[i])
        tv = comp & ~lu & ~lo & tur_rel
        new["tur"] = acc["tur"] | tv.any()
        new["waits"] = acc["waits"] | (tv[:, None] & fr["waits"]).any(0)
        new["jpu"] = jnp.where(better, fr["jpu"][i], acc["jpu"])
        curc = jnp.where(fr["tab"] >= 0, fr["tab"], NM)
        spot = (_jk.JLAY[curc] >= 0).any((-1, -2))
        cont = done & ~comp & (jl >= 1) & allow_lay & (fr["nlay"] < budget) & spot
        fr = dict(fr, alive=fr["alive"] & (~done | cont))
        return fr, new

    def expand(fr, acc):
        U, tab, alive = fr["U"], fr["tab"], fr["alive"]
        lu, gu, tu, nm, npairs, val = fr["lu"], fr["gu"], fr["tu"], fr["nm"], fr["npairs"], fr["val"]
        tm = fr["tm"]
        rows = jnp.arange(F)
        nat = U[:, :JOKER] > 0
        k = jnp.argmax(nat, -1)
        s, r = k // 13, k % 13 + 1
        v = r                                                           # low value (ace = 1)
        jav = U[:, JOKER]
        jok = jnp.minimum(jav, 2)

        nlay, jpu = fr["nlay"], fr["jpu"]
        jp_live = jnp.where(jpu, -1, jp_kind[None, :])                                 # [F, 2]
        cov, unc, free, up, isr, rs, ra, rb, curc, lay_k = _cover(
            U, tab, lu, gu, nm, dbl=dbl, meld_ok0=meld_ok0, allow_lay=allow_lay, tur=tur, swap=swap,
            jp=jp_live)
        meld_ok = meld_ok0 & (~dbl | (nm == 0))
        has_nat = nat.any(-1)
        rest_all = alive & (unc <= free)                                               # incl. joker-only
        rest_ok = rest_all & has_nat
        a_unc = (~cov[rows, k]).astype(jnp.int32)
        free_ok = alive & has_nat & ((unc - a_unc) <= free - 1)

        # ---- options ----
        am = _J["ANCH"][k]                                                             # [F, OM]
        an = _J["NAT5"][k]                                                             # [F, OM, 5]
        ajk = _J["AJK"][k]
        Up = jnp.concatenate([U, jnp.full((F, 1), 99, jnp.int32)], -1)
        have = jnp.take_along_axis(Up[:, None, :], an.reshape(F, 1, OM * 5), axis=2).reshape(F, OM, 5)
        jc = _J["JCELL"][k]                                                            # [F, OM, 2]
        held = jnp.take_along_axis(Up[:, None, :], jc.reshape(F, 1, OM * 2), axis=2).reshape(F, OM, 2) > 0
        layp = jnp.concatenate([lay_k, jnp.zeros((F, 1), bool)], -1)
        layable = jnp.take_along_axis(layp[:, None, :], jnp.minimum(jc, 52).reshape(F, 1, OM * 2),
                                      axis=2).reshape(F, OM, 2)
        jc_ok = ((jc >= JOKER) | ~held | layable).all(-1) | dbl
        ok_m = (rest_ok[:, None] & (am >= 0) & (have >= 1).all(-1) & (ajk <= jav[:, None])
                & meld_ok[:, None] & (~dbl | _J["ASMALL"][k]) & jc_ok)
        nx = _J["LAYP"][curc, k[:, None]]                                              # [F, nt]
        lay1 = allow_lay & (nlay + 1 <= budget)                                        # [F]
        ok_ls = rest_ok[:, None] & lay1[:, None] & (tab >= 0) & (nx >= 0)
        seglen = ra - v[:, None]
        upv = up[rows, s, v]
        lext = _J["LOWEXT"][curc, v[:, None]]
        ok_lg = (rest_ok[:, None] & allow_lay & isr & (rs == s[:, None]) & (seglen >= 2)
                 & (upv[:, None] >= seglen) & (lext >= 0) & (nlay[:, None] + seglen <= budget))
        # swap (any time, any card): the natural a table joker stands for goes in, the joker
        # comes to hand -- not tied to the anchor, since the joker may be needed earlier
        swk = _jk.SW2K[curc].reshape(F, 2 * nt)                                        # card
        swn = _jk.SW2M[curc].reshape(F, 2 * nt)                                        # result meld
        Up_sw = jnp.take_along_axis(jnp.concatenate([U, jnp.zeros((F, 1), U.dtype)], -1),
                                    jnp.minimum(swk, K), axis=1)
        tab2s = jnp.repeat(tab, 2, axis=1)
        ok_sw = rest_all[:, None] & lay1[:, None] & (tab2s >= 0) & (swk < K) & (Up_sw > 0)
        # joker lay-off onto a run end / triplet (any time a joker is in hand)
        jln = _jk.JLAY[curc]                                                           # [F, nt, 2]
        # mid-turn only where a held card (or the second joker) can follow it; any spot at the end
        bey = _jk.JBEYOND[curc]                                                        # [F, nt, 2]
        Upad = jnp.concatenate([U, jnp.zeros((F, 1), U.dtype)], -1)
        follow = jnp.take_along_axis(Upad, jnp.minimum(bey, K).reshape(F, -1), axis=1).reshape(F, nt, 2) > 0
        useful = ~has_nat[:, None, None] | follow | (jav >= 2)[:, None, None]
        ok_jl = ((rest_all & lay1 & (jav >= 1))[:, None, None] & (tab >= 0)[..., None] & (jln >= 0)
                 & useful)
        ok_jl = ok_jl.reshape(F, 2 * nt)
        jln = jln.reshape(F, 2 * nt)
        # swap with a joker pair (card + JK) on the table (any card of the hand)
        jpk = jnp.maximum(jp_live, 0)
        ok_ps = rest_all[:, None] & lay1[:, None] & (jp_live >= 0) & (jnp.take_along_axis(U, jpk, axis=1) > 0)
        ok_left = free_ok & ~lu & ~tur
        ok_give = free_ok & swap & ~gu & (k != g)
        ok_np = rest_ok & dbl & (U[rows, k] >= 2)
        ok_jp = rest_ok & dbl & (jav >= 1)
        valid = jnp.concatenate([ok_m, ok_ls, ok_lg, ok_sw, ok_jl, ok_ps,
                                 jnp.stack([ok_left, ok_give, ok_np, ok_jp], -1)], -1)

        # ---- priority: cards placed, then points (normal) / pairs (double) ----
        placed0 = X[:JOKER].sum() - U[:, :JOKER].sum(-1)
        amc = jnp.maximum(am, 0)
        ones = lambda n: jnp.ones((F, n), jnp.int32)
        zeros = lambda n: jnp.zeros((F, n), jnp.int32)
        c_opt = jnp.concatenate([_J["ANAT"][k], ones(nt), jnp.maximum(seglen, 0), ones(2 * nt), zeros(2 * nt),
                                 ones(2), jnp.broadcast_to(jnp.array([1, 1, 2, 1], jnp.int32), (F, 4))], -1)
        dval = jnp.concatenate([_MV[amc], zeros(6 * nt + 2 + 4)], -1)
        dpair = jnp.concatenate([zeros(OM + 6 * nt + 2 + 2), ones(2)], -1)
        # ... then jokers still in hand (the x4 joker-discard finish and tur need one kept back)
        djk = jnp.concatenate([ajk, zeros(2 * nt), -ones(2 * nt), ones(2 * nt), -ones(2), zeros(3), ones(1)], -1)
        jleft_c = jnp.clip(jav[:, None] - djk, 0, 2)
        sec = jnp.where(dbl, (npairs[:, None] + dpair) * 8, jnp.minimum(val[:, None] + dval, 1023))
        prio = jnp.where(valid, (placed0[:, None] + c_opt) * 4096 + jleft_c * 1024 + sec, -1)

        # ---- child hashes (incremental, path-independent) ----
        def hashes(R, HM, PR, MISC):
            Rk = R[k]
            uses_m = (an == tcv).any(-1)
            # a double's meld goes to its own table slot (later lay-offs depend on which one)
            own_slot = MISC[_SLOT][nt - 1] * _u(amc + 1)
            d_m = (_neg(HM[amc]) + jnp.where(dbl, MISC[43] + own_slot, 0)
                   + jnp.where(~tu[:, None] & uses_m, MISC[42], 0)
                   + jnp.where(~tm[:, None] & uses_m, MISC[46], 0))
            slot_mul = MISC[_SLOT][:nt][None, :]
            d_ls = (_neg(Rk)[:, None] + slot_mul * _u(nx - tab)
                    + jnp.where(~tu[:, None] & (k == tcv)[:, None], MISC[42], 0))
            segh = PR[s[:, None], jnp.clip(ra - 1, 0, 14)] - PR[s[:, None], jnp.clip(v[:, None] - 1, 0, 14)]
            tcr = tcv % 13 + 1
            tc_in = (tcv >= 0) & (tcv // 13 == s)[:, None] & (tcr >= v)[:, None] & (tcr <= ra - 1)
            d_lg = _neg(segh) + slot_mul * _u(lext - tab) + jnp.where(~tu[:, None] & tc_in, MISC[42], 0)
            tck = jnp.where(~tu & (k == tcv), MISC[42], 0) + jnp.where(~tm & (k == tcv), MISC[46], 0)
            nR = _neg(Rk)
            d_f = jnp.stack([nR + MISC[40], nR + MISC[41],
                             nR + nR + tck,
                             nR - R[JOKER] + tck], -1)
            lay_h = jnp.where(dbl, MISC[48], 0)                       # a double's lay-off count matters
            Rpad = jnp.concatenate([R, jnp.zeros((1,), R.dtype)])
            slot2 = jnp.repeat(MISC[_SLOT][:nt], 2)[None, :]
            tab2 = jnp.repeat(tab, 2, axis=1)
            tcu_sw = jnp.where(~tu[:, None] & (swk == tcv), MISC[42], 0)
            d_sw = _neg(Rpad[jnp.minimum(swk, K)]) + R[JOKER] + slot2 * _u(swn - tab2) + tcu_sw + lay_h
            d_jl = _neg(R[JOKER]) + slot2 * _u(jln - tab2) + lay_h
            tcu_ps = jnp.where(~tu[:, None] & (jp_live == tcv), MISC[42], 0)
            d_ps = _neg(R[jpk]) + R[JOKER] + MISC[50:52][None, :] + tcu_ps + lay_h
            d_ls = d_ls + lay_h
            d_lg = d_lg + lay_h * _u(jnp.maximum(seglen, 0))
            return jnp.concatenate([d_m, d_ls, d_lg, d_sw, d_jl, d_ps, d_f], -1)
        h1 = fr["h1"][:, None] + hashes(_J["R1"], _J["HM1"], _J["PR1"], _J["MISC1"])
        h2 = fr["h2"][:, None] + hashes(_J["R2"], _J["HM2"], _J["PR2"], _J["MISC2"])

        # ---- keep the best G by priority, de-duplicate, keep CAP ----
        O = valid.shape[1]
        pv, pi = jax.lax.top_k(prio.reshape(-1), G)
        ok = pv >= 0
        g1, g2 = h1.reshape(-1)[pi], h2.reshape(-1)[pi]
        pos = jnp.arange(G)
        g1s, g2s = jnp.where(ok, g1, _U32(0xFFFFFFFF)), jnp.where(ok, g2, _U32(0xFFFFFFFF))
        order = jnp.lexsort((pos, g2s, g1s))                  # by hash, then priority order
        s1, s2 = g1s[order], g2s[order]
        newg = jnp.concatenate([jnp.ones((1,), bool), (s1[1:] != s1[:-1]) | (s2[1:] != s2[:-1])])
        gid_s = jnp.cumsum(newg.astype(jnp.int32)) - 1
        gid = jnp.zeros(G, jnp.int32).at[order].set(gid_s)
        dup = jnp.zeros(G, bool).at[order].set(~newg)
        # tur waits of merged duplicates are OR-ed into the kept one (the union over decompositions)
        gp, go_ = pi // O, pi % O
        gk = k[gp]
        gm = jnp.maximum(_J["ANCH"][gk, jnp.clip(go_, 0, OM - 1)], 0)
        gjm = (go_ < OM) & (_MC[gm, JOKER] > 0)
        gjp = go_ == OM + 6 * nt + 2 + 3
        gw = (fr["waits"][gp] | (gjm[:, None] & _REPL[gm])
              | (gjp[:, None] & (jnp.arange(K)[None, :] == gk[:, None])))
        mw = jax.ops.segment_max((gw & ok[:, None]).astype(jnp.int32), gid, num_segments=G)[gid] > 0
        uniq = ok & ~dup
        rank = jnp.cumsum(uniq.astype(jnp.int32)) - 1
        keep = uniq & (rank < F)
        dest = jnp.where(keep, rank, F)
        sel = jnp.zeros(F + 1, bool).at[dest].set(keep)[:F]
        src = jnp.zeros(F + 1, jnp.int32).at[dest].set(pi)[:F]
        waits_sel = jnp.zeros((F + 1, K), bool).at[dest].set(mw)[:F]
        overflow = acc["overflow"] | (valid.sum() > G) | (uniq.sum() > F)
        p, o = src // O, src % O

        # ---- materialize the kept children ----
        kp, sp, vp = k[p], s[p], v[p]
        Up_, tabp = U[p], tab[p]
        is_m = o < OM
        is_ls = (o >= OM) & (o < OM + nt)
        is_lg = (o >= OM + nt) & (o < OM + 2 * nt)
        is_sw = (o >= OM + 2 * nt) & (o < OM + 4 * nt)
        is_jl = (o >= OM + 4 * nt) & (o < OM + 6 * nt)
        is_ps = (o >= OM + 6 * nt) & (o < OM + 6 * nt + 2)
        base = OM + 6 * nt + 2
        is_left, is_give, is_np, is_jp = (o == base), (o == base + 1), (o == base + 2), (o == base + 3)
        swi = jnp.clip(o - OM - 2 * nt, 0, 2 * nt - 1)
        jli = jnp.clip(o - OM - 4 * nt, 0, 2 * nt - 1)
        psi = jnp.clip(o - OM - 6 * nt, 0, 1)
        t = jnp.clip(jnp.where(is_ls, o - OM, jnp.where(is_lg, o - OM - nt,
                                                        jnp.where(is_sw, swi // 2, jli // 2))), 0, nt - 1)
        m = jnp.maximum(_J["ANCH"][kp, jnp.clip(o, 0, OM - 1)], 0)
        oh_j = jax.nn.one_hot(JOKER, K, dtype=jnp.int32)
        cur_t = tabp[jnp.arange(F), t]
        curr0 = jnp.where(cur_t >= 0, cur_t, NM)
        k_sw = _jk.SW2K[curr0, swi % 2]                                              # swapped card
        k_ps = jnp.maximum(jp_kind[psi], 0)
        kp = jnp.where(is_sw, k_sw, jnp.where(is_ps, k_ps, kp))                         # the card it places
        oh_k = jax.nn.one_hot(jnp.minimum(kp, K - 1), K, dtype=jnp.int32)
        ra_t = _J["RUN_START"][jnp.where(cur_t >= 0, cur_t, NM)]
        kinds = jnp.arange(K)
        seg = ((kinds[None, :] // 13 == sp[:, None]) & (kinds[None, :] < JOKER)
               & (kinds[None, :] % 13 + 1 >= vp[:, None]) & (kinds[None, :] % 13 + 1 <= ra_t[:, None] - 1))
        seg = seg.astype(jnp.int32)
        dU = (is_m[:, None] * _MC[m] + (is_ls | is_left | is_give)[:, None] * oh_k
              + is_np[:, None] * 2 * oh_k + is_jp[:, None] * (oh_k + oh_j) + is_lg[:, None] * seg
              + (is_sw | is_ps)[:, None] * (oh_k - oh_j) + is_jl[:, None] * oh_j)
        curr = jnp.where(cur_t >= 0, cur_t, NM)
        new_t = jnp.where(is_ls, _J["LAYP"][curr, kp],
                          jnp.where(is_lg, _J["LOWEXT"][curr, vp],
                                    jnp.where(is_sw, _jk.SW2M[curr, swi % 2], _jk.JLAY[curr, jli % 2])))
        tab_n = jnp.where((is_ls | is_lg | is_sw | is_jl)[:, None] & (jnp.arange(nt)[None, :] == t[:, None]),
                          new_t[:, None], tabp)
        tab_n = jnp.where((is_m & dbl)[:, None] & (jnp.arange(nt)[None, :] == nt - 1), m[:, None], tab_n)
        nmp = nm[p]
        melds_n = jnp.where((is_m & ~dbl)[:, None] & (jnp.arange(4)[None, :] == nmp[:, None]),
                            m[:, None], fr["melds"][p])
        to_table = (is_ls | is_lg | is_sw | is_jl) & (t < nt0)
        n_lay = (is_ls | is_sw | is_jl | is_ps).astype(jnp.int32) + is_lg * jnp.maximum(ra_t - vp, 0)
        an_p = _J["NAT5"][kp, jnp.clip(o, 0, OM - 1)]
        tcr = tcv % 13 + 1
        uses = jnp.where(is_m, (an_p == tcv).any(-1),
                         jnp.where(is_lg, (tcv >= 0) & (tcv // 13 == sp) & (tcr >= vp) & (tcr <= ra_t - 1),
                                   (is_ls | is_sw | is_ps | is_np | is_jp) & (kp == tcv)))
        jm = is_m & (_MC[m, JOKER] > 0)
        new = dict(
            U=Up_ - dU, tab=tab_n, lu=lu[p] | is_left, gu=gu[p] | is_give, tu=tu[p] | uses,
            tm=tm[p] | (uses & (is_m | is_np | is_jp)),
            lo=fr["lo"][p] | to_table | is_ps, nm=nmp + is_m, npairs=npairs[p] + (is_np | is_jp),
            nlay=nlay[p] + n_lay, jpu=jpu[p] | (is_ps[:, None] & (jnp.arange(2)[None, :] == psi[:, None])),
            val=val[p] + is_m * _MV[m], melds=melds_n,
            pairs=fr["pairs"][p] + is_np[:, None] * 2 * oh_k + is_jp[:, None] * (oh_k + oh_j),
            lay=(fr["lay"][p] + (to_table & ~is_jl)[:, None] * jnp.where(is_lg[:, None], seg, oh_k)
                 + (to_table & is_jl)[:, None] * oh_j + is_ps[:, None] * oh_k),
            left=jnp.where(is_left, kp, fr["left"][p]), give=jnp.where(is_give, kp, fr["give"][p]),
            waits=waits_sel,
            h1=h1.reshape(-1)[src], h2=h2.reshape(-1)[src], alive=sel)
        return new, dict(acc, overflow=overflow)

    def cond(c):
        lvl, fr, _ = c
        return (lvl < MAX_LEVELS) & fr["alive"].any()

    def body(c):
        lvl, fr, acc = c
        fr, acc = harvest(fr, acc)
        fr, acc = expand(fr, acc)
        return lvl + 1, fr, acc

    _, fr, acc = jax.lax.while_loop(cond, body, (jnp.int32(0), fr, acc))
    fr, acc = harvest(fr, acc)
    found = acc["score"] >= 0
    own = acc["tab"][nt - 1]
    melds = jnp.where(dbl, jnp.array([0, -1, -1, -1], jnp.int32).at[0].set(jnp.where(acc["nm"] > 0, own, -1)),
                      acc["melds"])
    jleft = found & ~acc["lu"]
    melds = jnp.where(dbl, melds, merge_runs(melds))
    return dict(found=found, jleft=jleft, melds=jnp.where(found, melds, -1), pairs=acc["pairs"],
                lay=acc["lay"], table_after=acc["tab"][:nt0], left=jnp.where(jleft, JOKER, acc["left"]),
                give=acc["give"], val=acc["val"], npairs=acc["npairs"], nm=acc["nm"], uses_tc=acc["tu"] | acc["tm"],
                pair_swaps=acc["jpu"] & found, lays_off=acc["lo"] & found,
                tur=acc["tur"], waits=acc["waits"], overflow=acc["overflow"])
