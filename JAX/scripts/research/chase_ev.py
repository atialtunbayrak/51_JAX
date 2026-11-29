"""Is a hand-written "chase the big hand" rule worth points against the network? (paired test)

    python JAX/scripts/research/chase_ev.py CKPT [--opp REF.pkl] [--batch N] [--reps N] [--only a,b]

Seat A plays CKPT with a rule overlay; the other seats play REF (default: the same network).
Variants: ELDEN CHASE (keep a closed hand that is close to an elden closed and build), DOUBLE
(go double with enough pairs) and a privileged variant that chases only when every opponent is
far from going out. Each variant runs twice on the same deals and seeds, once acting and once
only watching, so the per-hand difference where the rule fired is a low-noise estimate of its
value.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import numpy as np                                             # noqa: E402
import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax import candidates as cand, observation as obs_mod   # noqa: E402
from ellibir_jax.action import (A_ALLOW, A_DECLINE, A_TAKE_DISCARD, A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER,   # noqa: E402
                                PLAY_BASE, LAYOFF_BASE, DISCARD_BASE)
from ellibir_jax.state import K                                 # noqa: E402
from ellibir_jax.train import network as net, checkpoint        # noqa: E402
from ellibir_jax.train.rewards import _stuck                    # noqa: E402

JOKER = K - 1
LAYOFF = jnp.asarray(np.asarray(cand.LAYOFF) > 0)
MELD_SIZE = jnp.asarray(cand.MELD_SIZE)
# parameter vector (see VARIANTS)
P_NAMES = ("elden", "double", "punish", "D", "O", "V", "S", "Pp", "M4", "J", "NM", "veto", "Pv", "vafter")


def hand_info(s, seat):
    """What the overlay knows about `seat`'s hand (public + own cards only)."""
    h = s.hands[seat]
    n = h.sum()
    r = cand._normal(h, jnp.bool_(False), jnp.int32(0), jnp.bool_(False), jnp.int32(-1),
                     jnp.zeros(K, jnp.int32), jnp.bool_(False))
    rem = jnp.where(r["valid"], r["rem"], 99.0)
    best = jnp.argmin(rem - 1e-3 * r["pts"])                      # fewest left, then most points
    has = r["valid"].any()
    # cards short of a go-out (15 in hand after the draw: 1 left = go out now)
    dist = jnp.where(has, rem[best] + (15 - n) - 1, 99.0)
    melds = r["melds"][best]
    ext = (LAYOFF[jnp.maximum(melds, 0)] & (melds >= 0)[:, None]).any(0)          # [K]
    unseen = jnp.clip(2 - h - obs_mod.dead_counts(s, seat), 0, 2)
    outs = jnp.where(has, (ext * unseen).sum(), 0)
    loose = jnp.where(has, r["left"][best], h)                    # cards outside those melds
    best_val = r["best_any"]
    nat = h[:JOKER]
    pairs = (nat == 2).sum() + h[JOKER]
    single = jnp.concatenate([jnp.where(nat == 2, 0, nat), jnp.zeros(1, h.dtype)])
    ids, ok = cand.hand_melds(single)
    meld4 = (ok & (MELD_SIZE[ids] >= 4)).any()
    return dict(dist=dist.astype(jnp.float32), outs=outs.astype(jnp.float32), loose=loose,
                nmelds=jnp.where(has, r["n_melds"][best], 0.0).astype(jnp.float32),
                jokers=h[JOKER].astype(jnp.float32),
                best_val=best_val.astype(jnp.float32), pairs=pairs.astype(jnp.float32), meld4=meld4)


def make_chase(env, num_steps, privileged=False):
    vdeal, vref = jax.vmap(env._deal), env.batch_refresh
    vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
    vf = jax.vmap(net.forward, in_axes=(None, 0))
    vs = jax.vmap(net.sample)
    vinfo = jax.vmap(hand_info)
    P = env.P

    def run(pa, pb, key, batch, prm, act):
        rows = prm.reshape(-1, 14)                       # several elden rules = their union
        e_on, d_on, punish, D, O, V, S, Pp, M4, J, NM, veto, Pv, vafter = [rows[0, i] for i in range(14)]
        key, ik, pk = jax.random.split(key, 3)
        st = vref(vdeal(jax.random.split(ik, batch)))
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        ar = jnp.arange(batch)
        zb, zi, zf = jnp.zeros((batch,), bool), jnp.zeros((batch,), jnp.int32), jnp.zeros((batch,))
        zp = jnp.zeros((batch, P))
        c0 = dict(s=st, key=key, rd=zb, rp=zp, rf=jnp.full((batch,), -2, jnp.int32), rft=zi,
                  trig=zb, chase=zf, ropen=zb, rdbl=zb,
                  decl=zp, d_weak=zp, d_after=zp, d_shape=zp, d_blocked=zp, d_pairs=zp,
                  stock0=st.stock_top.astype(jnp.float32) + 1)

        def body(c, _):
            s, key = c["s"], c["key"]
            actor, mask = s.current_player, s.legal_action_mask
            key, ka, kb = jax.random.split(key, 3)
            o = vobs(s, actor)
            la, _ = vf(pa, o)
            lb, _ = vf(pb, o)
            info = vinfo(s, actor)
            others = jnp.arange(P)[None, :] != actor[:, None]
            opp_open = (s.opened & others).any(-1)
            opp_dbl = (s.is_double & others).any(-1)
            closed = ~s.opened[ar, actor] & ~s.is_double[ar, actor]
            stock = s.stock_top.astype(jnp.float32) + 1
            pending = s.took_discard & ~s.placed_this_turn
            play_m = mask[:, PLAY_BASE:LAYOFF_BASE]
            go = s.cand_feat[:, :, K + 4] > 0.5
            live = ~s.terminated & ~c["rd"]
            is_a = actor == a_seat

            # ---- elden chase -------------------------------------------------------------
            def e_row(r):
                return ((r[0] > 0) & (stock >= r[6]) & (info["dist"] <= r[3]) & (info["outs"] >= r[4])
                        & (info["best_val"] >= r[5]) & (info["jokers"] >= r[9]) & (info["nmelds"] >= r[10])
                        & ((r[2] < 0.5) | opp_dbl))
            e_any = e_row(rows[0])
            for i in range(1, rows.shape[0]):
                e_any = e_any | e_row(rows[i])
            e_cond = closed & ~opp_open & ~pending & live & e_any
            if privileged:
                danger = jnp.min(jnp.stack([jax.vmap(_stuck)(s, (actor + i) % P) for i in range(1, P)]), 0)
                e_cond = e_cond & (danger >= 3)
            m = mask.at[:, PLAY_BASE:LAYOFF_BASE].set(play_m & go)          # openings off, go-outs on
            m = m.at[:, A_DECLARE_DOUBLE].set(False).at[:, A_TAKE_DISCARD].set(False)
            m = m.at[:, A_BLOCK].set(mask[:, A_BLOCK] & ~mask[:, A_ALLOW])  # don't block by going double
            disc = m[:, DISCARD_BASE:DISCARD_BASE + K]
            loose_ok = disc & (info["loose"] > 0) & (jnp.arange(K) != JOKER)[None, :]
            m = m.at[:, DISCARD_BASE:DISCARD_BASE + K].set(jnp.where(loose_ok.any(-1, keepdims=True),
                                                                     loose_ok, disc))
            m_e = jnp.where(m.any(-1, keepdims=True), m, mask)

            # ---- double ------------------------------------------------------------------
            d_cond = (d_on > 0) & closed & ~opp_open & (stock >= S) & live & mask[:, A_DECLARE_DOUBLE] \
                & (info["pairs"] >= Pp) & ((M4 < 0.5) | info["meld4"]) & ~(play_m & go).any(-1)
            m_d = jnp.zeros_like(mask).at[:, A_DECLARE_DOUBLE].set(True)

            # ---- veto weak doubles: no double with <= Pv pairs (optionally only after an opponent's)
            v_cond = (veto > 0) & closed & live & (info["pairs"] <= Pv) & ((vafter < 0.5) | opp_dbl)
            m_v = mask.at[:, A_DECLARE_DOUBLE].set(False)
            m_v = m_v.at[:, A_BLOCK].set(mask[:, A_BLOCK] & ~mask[:, A_ALLOW])
            m_v = m_v.at[:, A_COUNTER].set(mask[:, A_COUNTER] & ~mask[:, A_DECLINE])
            m_v = jnp.where(m_v.any(-1, keepdims=True), m_v, mask)
            vetoed = (mask & ~m_v)[:, jnp.asarray([A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER])].any(-1)

            fire_e = is_a & e_cond
            fire_d = is_a & d_cond & ~fire_e
            fire_v = is_a & v_cond & vetoed & ~fire_e & ~fire_d
            mask_a = jnp.where(act & fire_d[:, None], m_d, jnp.where(act & fire_e[:, None], m_e,
                               jnp.where(act & fire_v[:, None], m_v, mask)))
            # the veto changes nothing unless the network would actually have gone double here
            a_free = vs(jax.random.split(ka, batch), la, mask)
            v_bite = fire_v & ((a_free == A_DECLARE_DOUBLE) | (a_free == A_BLOCK) | (a_free == A_COUNTER))
            a_a = vs(jax.random.split(ka, batch), la, mask_a)
            a_b = vs(jax.random.split(kb, batch), lb, mask)
            a = jnp.where(is_a, a_a, a_b)
            nxt = vtr(s, a)

            # ---- how does everyone go double? (diagnostic, watching run) ------------------
            became = live & ~s.is_double[ar, actor] & nxt.is_double[ar, actor] \
                & ((a == A_DECLARE_DOUBLE) | (a == A_BLOCK) | (a == A_COUNTER))
            oh = jax.nn.one_hot(actor, P) * became[:, None]
            shape = (info["dist"] <= 2) & (info["outs"] >= 6)
            blocked = s.barrier.astype(jnp.float32) > info["best_val"]

            newly = nxt.terminated & ~c["rd"]
            out = dict(c)
            out.update(
                s=vref(nxt), key=key,
                rp=jnp.where(newly[:, None], nxt.score, c["rp"]),
                rf=jnp.where(newly, nxt.finisher, c["rf"]),
                rft=jnp.where(newly, nxt.finish_type, c["rft"]),
                ropen=jnp.where(newly, nxt.opened[ar, a_seat], c["ropen"]),
                rdbl=jnp.where(newly, nxt.is_double[ar, a_seat], c["rdbl"]),
                rd=c["rd"] | nxt.terminated,
                trig=c["trig"] | fire_e | fire_d | v_bite,
                chase=c["chase"] + (fire_e | fire_d | v_bite),
                decl=c["decl"] + oh, d_pairs=c["d_pairs"] + oh * info["pairs"][:, None],
                d_weak=c["d_weak"] + oh * (info["pairs"] <= 3)[:, None],
                d_after=c["d_after"] + oh * opp_dbl[:, None],
                d_shape=c["d_shape"] + oh * shape[:, None],
                d_blocked=c["d_blocked"] + oh * blocked[:, None])
            return out, None

        c, _ = jax.lax.scan(body, c0, None, length=num_steps)
        rp = c["rp"]
        a_pen = rp[ar, a_seat]
        edge = (rp.sum(-1) - a_pen) / (P - 1) - a_pen
        return dict(edge=edge, a_pen=a_pen, done=c["rd"], trig=c["trig"], chase=c["chase"],
                    fin=c["rf"] == a_seat, ft=c["rft"], caught=(c["rf"] >= 0) & (c["rf"] != a_seat) & ~c["ropen"],
                    a_dbl=c["rdbl"], rp=rp, rf=c["rf"], decl=c["decl"], d_pairs=c["d_pairs"],
                    d_weak=c["d_weak"], d_after=c["d_after"], d_shape=c["d_shape"],
                    d_blocked=c["d_blocked"], stock0=c["stock0"])

    return jax.jit(run, static_argnums=(3, 5))


VARIANTS = {
    # name: elden, double, punish, D, O, V, S, Pp, M4, J, NM, veto, Pv, vafter
    #   D = max cards short of elden, O = min live extension cards, V = min best-opening points,
    #   S = min stock (cards; 63 at the deal), J = min jokers held, NM = min melds in the best laydown
    "elden D2 O4 S30":          (1, 0, 0, 2, 4, 0, 30, 0, 0, 0, 0, 0, 0, 0),
    "elden D3 O6 S30":          (1, 0, 0, 3, 6, 0, 30, 0, 0, 0, 0, 0, 0, 0),
    "elden D4 O6 NM2 S35":      (1, 0, 0, 4, 6, 0, 35, 0, 0, 0, 2, 0, 0, 0),
    "elden J1 D5 NM2 S40":      (1, 0, 0, 5, 0, 0, 40, 0, 0, 1, 2, 0, 0, 0),
    "elden J1 D5 NM2 S30":      (1, 0, 0, 5, 0, 0, 30, 0, 0, 1, 2, 0, 0, 0),
    "elden J1 D6 NM2 S40":      (1, 0, 0, 6, 0, 0, 40, 0, 0, 1, 2, 0, 0, 0),
    "elden J1 D5 O6 V60 S35":   (1, 0, 0, 5, 6, 60, 35, 0, 0, 1, 2, 0, 0, 0),
    "punish D5 NM2 S20":        (1, 0, 1, 5, 0, 0, 20, 0, 0, 0, 2, 0, 0, 0),
    "punish J1 D6 NM2 S20":     (1, 0, 1, 6, 0, 0, 20, 0, 0, 1, 2, 0, 0, 0),
    "veto <=3 pairs after dbl": (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 1),
    "veto <=3 pairs always":    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 0),
    "double P5 S30":            (0, 1, 0, 0, 0, 0, 30, 5, 0, 0, 0, 0, 0, 0),
    "double P4+meld4 S30":      (0, 1, 0, 0, 0, 0, 30, 4, 1, 0, 0, 0, 0, 0),
}
PRIVILEGED_OF = "elden J1 D5 NM2 S30"
COMBOS = {
    "COMBO J1D5 | D3O6 | punish": ((1, 0, 0, 5, 0, 0, 30, 0, 0, 1, 2, 0, 0, 0),
                                   (1, 0, 0, 3, 6, 0, 30, 0, 0, 0, 0, 0, 0, 0),
                                   (1, 0, 1, 5, 0, 0, 20, 0, 0, 0, 2, 0, 0, 0)),
    "COMBO + D4O6NM2":            ((1, 0, 0, 5, 0, 0, 30, 0, 0, 1, 2, 0, 0, 0),
                                   (1, 0, 0, 3, 6, 0, 30, 0, 0, 0, 0, 0, 0, 0),
                                   (1, 0, 1, 5, 0, 0, 20, 0, 0, 0, 2, 0, 0, 0),
                                   (1, 0, 0, 4, 6, 0, 35, 0, 0, 0, 2, 0, 0, 0)),
}
VARIANTS.update(COMBOS)


def summarize(name, base, actr, n_all):
    t = base["trig"] & base["done"] & actr["done"]
    nt = int(t.sum())
    d = np.where(base["done"] & actr["done"], actr["edge"] - base["edge"], 0.0)
    over, over_se = d.mean(), d.std() / np.sqrt(len(d))
    if nt:
        dt = d[t]
        on, on_se = dt.mean(), dt.std() / np.sqrt(nt)
    else:
        on = on_se = float("nan")
    f = lambda r, k: r[k][t].mean() if nt else float("nan")
    el = lambda r: ((r["fin"] & (r["ft"] >= 1) & (r["ft"] <= 2))[t]).mean() if nt else float("nan")
    ej = lambda r: ((r["fin"] & (r["ft"] == 2))[t]).mean() if nt else float("nan")
    print(f"  {name:26s} fired {nt / n_all:6.3f} | edge on fired {on:+7.2f} (+-{on_se:5.2f})  overall "
          f"{over:+6.2f} (+-{over_se:4.2f}) | on fired, plain -> rule: pen {f(base, 'a_pen'):5.1f} -> "
          f"{f(actr, 'a_pen'):5.1f}  fin {f(base, 'fin'):.3f} -> {f(actr, 'fin'):.3f}  elden "
          f"{el(base):.3f} -> {el(actr):.3f}  e+j {ej(base):.3f} -> {ej(actr):.3f}  caught "
          f"{f(base, 'caught'):.3f} -> {f(actr, 'caught'):.3f}  dbl {f(base, 'a_dbl'):.3f} -> "
          f"{f(actr, 'a_dbl'):.3f}  rule steps {f(actr, 'chase'):.1f}", flush=True)


def double_report(base):
    done = base["done"]
    decl = base["decl"][done]
    n = decl.sum()
    hands = done.sum()
    P = decl.shape[1]
    rp, rf = base["rp"][done], base["rf"][done]
    pen_d = (rp * (decl > 0)).sum() / max(n, 1)
    fin_d = ((rf[:, None] == np.arange(P)[None, :]) & (decl > 0)).sum() / max(n, 1)
    pen_all = rp.mean()
    print(f"  plain network, all seats: {n / hands / P:.3f} double declarations per seat-hand | "
          f"pairs held (jokers count) {base['d_pairs'][done].sum() / max(n, 1):.2f} | <= 3 pairs "
          f"{base['d_weak'][done].sum() / max(n, 1):.3f} | after an opponent's double "
          f"{base['d_after'][done].sum() / max(n, 1):.3f} | barrier above its best laydown "
          f"{base['d_blocked'][done].sum() / max(n, 1):.3f} | elden-shaped (<= 2 short, >= 6 outs) "
          f"{base['d_shape'][done].sum() / max(n, 1):.3f}")
    print(f"  those doubles: finish {fin_d:.3f}, mean penalty {pen_d:.1f} (all seats: {pen_all:.1f})")


if __name__ == "__main__":
    args = sys.argv[1:]
    flag = lambda k, d: args[args.index(k) + 1] if k in args else d
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    if not pos:
        sys.exit(__doc__)
    ck = pos[0]
    ref = flag("--opp", None)
    batch, reps = int(flag("--batch", 2048)), int(flag("--reps", 2))
    only = flag("--only", None)
    env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
    pa = checkpoint.load_params(ck)
    pb = checkpoint.load_params(ref) if ref else pa
    names = list(VARIANTS) if not only else [v for v in VARIANTS if any(o in v for o in only.split(","))]
    print(f"chase overlay on {os.path.basename(ck)} (1 seat) vs 2 x {os.path.basename(ref) if ref else 'same net'}"
          f": {reps} x {batch} hands per variant, paired (rule acting vs watching, same seeds)")
    fn = make_chase(env, 600)

    def go(fnx, name, prm):
        out = {"base": [], "act": []}
        for r in range(reps):
            k = jax.random.PRNGKey(1100 + r)
            for tag, a in (("base", False), ("act", True)):
                o = fnx(pa, pb, k, batch, jnp.asarray(prm, jnp.float32), a)
                out[tag].append({kk: np.asarray(v) for kk, v in o.items()})
        cat = {tag: {kk: np.concatenate([o[kk] for o in out[tag]]) for kk in out[tag][0]} for tag in out}
        return cat

    first = True
    for name in names:
        cat = go(fn, name, VARIANTS[name])
        if first:
            print(f"  (initial stock {cat['base']['stock0'].mean():.0f} cards)")
            double_report(cat["base"])
            first = False
        summarize(name, cat["base"], cat["act"], len(cat["base"]["edge"]))
    if not only or "privileged" in only:
        fo = make_chase(env, 600, privileged=True)
        cat = go(fo, "privileged", VARIANTS[PRIVILEGED_OF])
        summarize("PRIVILEGED " + PRIVILEGED_OF, cat["base"], cat["act"], len(cat["base"]["edge"]))
