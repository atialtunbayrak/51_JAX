"""Solve stop-or-hold decisions by paired simulation and save samples for the gain model.

    python JAX/scripts/research/stop_solver.py CKPT OUT.npz [--opp REF.pkl | --heur NAME]
                                               [--batch N] [--seeds a,b,...] [--special 0.5]

Seat A plays CKPT, the other seats REF (default: the same network) or a heuristic bot. Each deal
is played several times with the same seeds: A stops at its first decision, or holds with one of
a few hold policies. The score difference is a paired, low-noise sample of what holding is worth
in that state; only public features are saved. Half of the lanes hold until later in the hand to
sample later states, and half use big-finish deals so the rare G and T decisions appear.
NUM_PLAYERS=4 selects 4-player tables.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import numpy as np                                             # noqa: E402
import jax                                                     # noqa: E402
import jax.numpy as jnp                                        # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import network as net, checkpoint, baselines as bl, special_deal   # noqa: E402
from ellibir_jax.train import stopping                          # noqa: E402

# hold policies: (O release stock, O one-step, O release when an opponent opens,
#                 G release stock, G one-step, G release when an opponent opens)
VARIANTS = np.array([[20, 0, 1, 8, 0, 1],
                     [20, 1, 1, 8, 1, 1],
                     [20, 0, 0, 8, 0, 0]], np.float32)


def make_solver(env, num_steps, heur=None, special=0.5):
    vdeal_deck = jax.vmap(lambda k, d, dk: env._deal(k, d, deck=dk))
    vref = env.batch_refresh
    vtr, vobs = jax.vmap(env._transition), jax.vmap(env.observe)
    vf = jax.vmap(net.forward, in_axes=(None, 0))
    vs = jax.vmap(net.sample)
    vdec = jax.vmap(stopping.decision)
    vhold = jax.vmap(stopping.hold_continue_mask)
    vh = jax.vmap(bl.HEURISTICS[heur]) if heur else None
    sdeck = jax.vmap(special_deal.make_special_deck(
        env, frac=special, weights=(0.2, 0.1, 0.2, 0.0, 0.5), dist_p=(0.35, 0.15, 0.1, 0.15, 0.15, 0.1),
        p_learner=1.0, p_hint=0.0, p_hint_free=0.0))       # no planted cards: natural odds
    P = env.P

    def run(pa, pb, key, batch, prm, act):
        S_O, osla_O, rel_O, S_G, osla_G, rel_G = [prm[i] for i in range(6)]
        key, ik, pk, dk, uk, uk2, sk = jax.random.split(key, 7)
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        dealer = jax.random.randint(dk, (batch,), 0, P)
        deck, _, route, _ = sdeck(jax.random.split(sk, batch), dealer, a_seat)
        st = vref(vdeal_deck(jax.random.split(ik, batch), dealer, deck))
        U = jnp.where(jax.random.bernoulli(uk, 0.5, (batch,)), 99.0,
                      jax.random.randint(uk2, (batch,), 20, min(61, env.stock_size - 1)).astype(jnp.float32))
        ar = jnp.arange(batch)
        zb = jnp.zeros((batch,), bool)
        c0 = dict(s=st, key=key, rd=zb, rp=jnp.zeros((batch, P)), rf=jnp.full((batch,), -2, jnp.int32),
                  rft=jnp.zeros((batch,), jnp.int32), trig=zb, ttype=jnp.zeros((batch,), jnp.int32),
                  feat=jnp.zeros((batch, stopping.NF)), held=zb, pre=zb, pmode=jnp.zeros((batch,), jnp.int32),
                  tstep=jnp.zeros((batch,), jnp.int32), step=jnp.zeros((), jnp.int32))

        def body(c, _):
            s, key = c["s"], c["key"]
            actor, mask = s.current_player, s.legal_action_mask
            key, ka, kb = jax.random.split(key, 3)
            o = vobs(s, actor)
            la, _ = vf(pa, o)
            typ, stop_m, hold_m, feats = vdec(s, actor)
            is_a = actor == a_seat
            live = ~s.terminated & ~c["rd"]
            stock = s.stock_top.astype(jnp.float32) + 1
            others = jnp.arange(P)[None, :] != a_seat[:, None]
            opp_open = (s.opened & others).any(-1)
            a_closed = ~s.opened[ar, a_seat] & ~s.is_double[ar, a_seat]
            og = (typ == 1) | (typ == 2)

            # pre-hold (identical in all runs): hold through O / G decisions while stock > U
            pre_enter = is_a & live & ~c["trig"] & og & (stock > U)
            pmode = jnp.where(pre_enter & ~c["pre"], typ, c["pmode"])
            pmode = jnp.where(pre_enter & (typ == 2), 2, pmode)
            pre = (c["pre"] | pre_enter) & a_closed & ~c["trig"] & (stock > U)
            # the decision
            fire = is_a & live & ~c["trig"] & ((og & (stock <= U)) | (typ == 3))
            # act: continue holding after the decision until the hold policy releases
            mode = jnp.where(c["held"], c["ttype"], pmode)
            cont = vhold(s, actor, jnp.maximum(mode, 1))
            hold_now = act & c["held"] & is_a & a_closed
            pre_now = pre & is_a & ~fire
            m_a = jnp.where(fire[:, None], (hold_m if act else stop_m),
                            jnp.where((hold_now | pre_now)[:, None], cont, mask))
            a_a = vs(jax.random.split(ka, batch), la, m_a)
            if vh is not None:
                a_b = vh(s, mask)
            else:
                lb, _ = vf(pb, o)
                a_b = vs(jax.random.split(kb, batch), lb, mask)
            nxt = vtr(s, jnp.where(is_a, a_a, a_b))

            trig = c["trig"] | fire
            ttype = jnp.where(fire, typ, c["ttype"])
            feat = jnp.where(fire[:, None], feats, c["feat"])
            if act:
                one = jnp.where(ttype == 1, osla_O, osla_G) > 0.5
                held = jnp.where(fire, (typ != 3) & ~one, c["held"])
                rel_s = jnp.where(ttype == 1, S_O, S_G)
                rel_o = jnp.where(ttype == 1, rel_O, rel_G) > 0.5
                held = held & ~(stock < rel_s) & ~(rel_o & opp_open)
            else:
                held = c["held"]
            newly = nxt.terminated & ~c["rd"]
            return dict(s=vref(nxt), key=key, rd=c["rd"] | nxt.terminated,
                        rp=jnp.where(newly[:, None], nxt.score, c["rp"]),
                        rf=jnp.where(newly, nxt.finisher, c["rf"]),
                        rft=jnp.where(newly, nxt.finish_type, c["rft"]),
                        trig=trig, ttype=ttype, feat=feat, held=held, pre=pre, pmode=pmode,
                        tstep=jnp.where(fire, c["step"], c["tstep"]), step=c["step"] + 1), None

        c, _ = jax.lax.scan(body, c0, None, length=num_steps)
        rp = c["rp"]
        a_pen = rp[ar, a_seat]
        edge = (rp.sum(-1) - a_pen) / (P - 1) - a_pen
        return dict(edge=edge, a_pen=a_pen, done=c["rd"], trig=c["trig"], ttype=c["ttype"],
                    feat=c["feat"], fin=c["rf"] == a_seat, ft=c["rft"], route=route,
                    prehold=U < 99, a_open=~(~c["s"].opened[ar, a_seat]))

    return jax.jit(run, static_argnums=(3, 5))


def summarize(d):
    t, ty = d["trig"] & d["done"], d["ttype"]
    print(f"  decisions: {t.mean():.3f} of lanes  (O {((ty == 1) & t).sum()}, G {((ty == 2) & t).sum()}, "
          f"T {((ty == 3) & t).sum()})")
    for typ, nm in ((1, "O open-or-build"), (2, "G x2-or-hold"), (3, "T x4-or-tur")):
        m = t & (ty == typ)
        if not m.any():
            continue
        row = []
        for v in range(d["dq"].shape[0]):
            x = d["dq"][v][m]
            row.append(f"v{v} {x.mean():+6.1f}+-{x.std() / np.sqrt(len(x)):4.1f}")
        print(f"  {nm:16s} n {m.sum():6d} | hold - stop: " + "  ".join(row))


if __name__ == "__main__":
    args = sys.argv[1:]
    flag = lambda k, d: args[args.index(k) + 1] if k in args else d
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or not args[i - 1].startswith("--"))]
    ck, out = pos[0], pos[1]
    ref, heur = flag("--opp", None), flag("--heur", None)
    batch = int(flag("--batch", 2048))
    seeds = [int(x) for x in flag("--seeds", "0,1").split(",")]
    special = float(flag("--special", 0.5))
    env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
    pa = checkpoint.load_params(ck)
    pb = checkpoint.load_params(ref) if ref else pa
    fn = make_solver(env, int(flag("--steps", 700)), heur, special)
    opp_name = heur or os.path.basename(ref or ck)
    print(f"stop solver: A = {os.path.basename(ck)}, B = {opp_name}, {len(seeds)} x {batch} lanes, "
          f"{len(VARIANTS)} hold policies", flush=True)
    parts = []
    for sd in seeds:
        k = jax.random.PRNGKey(5000 + sd)
        base = {kk: np.asarray(v) for kk, v in fn(pa, pb, k, batch, jnp.asarray(VARIANTS[0]), False).items()}
        dqs = []
        done = base["done"]
        for v in range(len(VARIANTS)):
            ar = {kk: np.asarray(vv) for kk, vv in fn(pa, pb, k, batch, jnp.asarray(VARIANTS[v]), True).items()}
            assert (ar["ttype"][base["trig"]] == base["ttype"][base["trig"]]).all(), "runs diverged before the decision"
            dqs.append(np.where(done & ar["done"], ar["edge"] - base["edge"], np.nan))
            done = done & ar["done"]
        base["done"] = done
        base["dq"] = np.stack(dqs)
        parts.append(base)
        print(f"  seed {sd} done", flush=True)
    d = {k: np.concatenate([p[k] for p in parts], axis=-1 if k == "dq" else 0) for k in parts[0]}
    d["opp"] = np.array(opp_name)
    np.savez_compressed(out, **d)
    summarize(d)
    print(f"saved {out}")
