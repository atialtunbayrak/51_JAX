"""Evaluate a policy against the baseline bots or a frozen policy.

The policy plays one seat, randomized per game; the other seats play the opponent. Each lane
counts its first finished game, and lanes that do not finish within `num_steps` are dropped.
Reports win rate (ties shared), mean penalty, finish rate and the completed fraction.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from . import network as net, baselines as bl


def _outcome(rec_done, rec_pen, rec_fin, seat):
    is_min = rec_pen == rec_pen.min(axis=1)[:, None]
    pol_min = jnp.take_along_axis(is_min, seat[:, None], 1)[:, 0]
    win = pol_min / is_min.sum(axis=1)
    pol_pen = jnp.take_along_axis(rec_pen, seat[:, None], 1)[:, 0]
    c = rec_done.astype(jnp.float32)
    n = c.sum() + 1e-8
    lost = (rec_fin != seat).astype(jnp.float32) * c                  # someone else went out / stock-out
    return {"win_rate": (win * c).sum() / n, "mean_pen0": (pol_pen * c).sum() / n,
            "loss_pen0": (pol_pen * lost).sum() / (lost.sum() + 1e-8),   # points per lost hand
            "finish_rate0": ((rec_fin == seat).astype(jnp.float32) * c).sum() / n,
            # tally edge per hand: mean opponent penalty minus own (> 0 = gains match points)
            "edge": (((rec_pen.sum(1) - pol_pen) / (rec_pen.shape[1] - 1) - pol_pen) * c).sum() / n,
            "completed_frac": rec_done.mean()}


def _record(stepped, rec_done, rec_pen, rec_fin):
    newly = stepped.terminated & (~rec_done)
    rec_pen = jnp.where(newly[:, None], stepped.score, rec_pen)
    rec_fin = jnp.where(newly, stepped.finisher, rec_fin)
    return rec_done | stepped.terminated, rec_pen, rec_fin


def make_eval(env, num_steps: int):
    vdeal = jax.vmap(env._deal)
    vrefresh = env.batch_refresh
    vtrans = jax.vmap(env._transition)
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vrandom = jax.vmap(bl.random_action)
    vgreedy_bl = jax.vmap(bl.greedy_action)
    vheur = {k.replace("-", "_"): jax.vmap(f) for k, f in bl.HEURISTICS.items()}
    P = env.P

    def run(params, key, batch, opponent):
        key, ik, ps = jax.random.split(key, 3)
        states = vrefresh(vdeal(jax.random.split(ik, batch)))
        pol_seat = jax.random.randint(ps, (batch,), 0, P)
        rec_done = jnp.zeros((batch,), bool)
        rec_pen = jnp.zeros((batch, P))
        rec_fin = jnp.full((batch,), -2, jnp.int32)

        def body(carry, _):
            states, key, rec_done, rec_pen, rec_fin = carry
            actor, mask = states.current_player, states.legal_action_mask
            key, sk, pk = jax.random.split(key, 3)
            logits, _ = vforward(params, vobs(states, actor))
            a_pol = vsample(jax.random.split(pk, batch), logits, mask)
            if opponent == "greedy":
                a_base = vgreedy_bl(mask)
            elif opponent in vheur:
                a_base = vheur[opponent](states, mask)
            else:
                a_base = vrandom(jax.random.split(sk, batch), mask)
            stepped = vtrans(states, jnp.where(actor == pol_seat, a_pol, a_base))
            rec_done, rec_pen, rec_fin = _record(stepped, rec_done, rec_pen, rec_fin)
            return (vrefresh(stepped), key, rec_done, rec_pen, rec_fin), None

        (_, _, rec_done, rec_pen, rec_fin), _ = jax.lax.scan(
            body, (states, key, rec_done, rec_pen, rec_fin), None, length=num_steps)
        return _outcome(rec_done, rec_pen, rec_fin, pol_seat)

    return jax.jit(run, static_argnums=(2, 3))


def make_h2h(env, num_steps: int):
    """Head-to-head, seat-randomized: policy A plays one seat, policy B the others."""
    vdeal = jax.vmap(env._deal)
    vrefresh = env.batch_refresh
    vtrans = jax.vmap(env._transition)
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    P = env.P

    def run(pa, pb, key, batch):
        key, ik, pk = jax.random.split(key, 3)
        states = vrefresh(vdeal(jax.random.split(ik, batch)))
        a_seat = jax.random.randint(pk, (batch,), 0, P)
        rec_done = jnp.zeros((batch,), bool)
        rec_pen = jnp.zeros((batch, P))
        rec_fin = jnp.full((batch,), -2, jnp.int32)

        def body(carry, _):
            states, key, rec_done, rec_pen, rec_fin = carry
            actor, mask = states.current_player, states.legal_action_mask
            obs = vobs(states, actor)
            la, _ = vforward(pa, obs)
            lb, _ = vforward(pb, obs)
            key, ka, kb = jax.random.split(key, 3)
            a_a = vsample(jax.random.split(ka, batch), la, mask)
            a_b = vsample(jax.random.split(kb, batch), lb, mask)
            stepped = vtrans(states, jnp.where(actor == a_seat, a_a, a_b))
            rec_done, rec_pen, rec_fin = _record(stepped, rec_done, rec_pen, rec_fin)
            return (vrefresh(stepped), key, rec_done, rec_pen, rec_fin), None

        (_, _, rec_done, rec_pen, rec_fin), _ = jax.lax.scan(
            body, (states, key, rec_done, rec_pen, rec_fin), None, length=num_steps)
        return _outcome(rec_done, rec_pen, rec_fin, a_seat)

    return jax.jit(run, static_argnums=(3,))


# --------------------------------------------------------------------------- #
# playstyle: self-play games of the current policy, per-hand statistics + reward sources
# --------------------------------------------------------------------------- #
def make_style(env, num_steps: int, shaping: dict | None = None):
    """`run(params, key, batch, shape_mult) -> dict` over each lane's first completed hand, all
    seats played by the policy: finish-type mix, route (opened / double / caught closed),
    deal-ins, events per seat-hand and every reward component per seat-hand."""
    from .rewards import make_reward_fn
    from ..action import (A_DECLARE_DOUBLE, A_DECLARE_TUR, A_REVEAL_GOSTERGE, A_TAKE_DISCARD,
                          A_BLOCK, A_COUNTER, PLAY_BASE, LAYOFF_BASE, DISCARD_BASE, N_SLOTS)
    from ..state import K
    vdeal = jax.vmap(env._deal)
    vrefresh = env.batch_refresh
    vtrans = jax.vmap(env._transition)
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    parts = make_reward_fn(shaping or {}).parts
    P = env.P
    EVENTS = ("double_decl", "objection", "counter", "gosterge_show", "tur_decl", "take", "laydown",
              "skip_win", "declined_goout", "dumb_double")

    def run(params, key, batch, shape_mult):
        key, ik = jax.random.split(key)
        s = vrefresh(vdeal(jax.random.split(ik, batch)))
        ar = jnp.arange(batch)
        z = lambda: jnp.zeros((batch, P))
        bp0, sb0 = jax.eval_shape(lambda st, a: parts(st, st, a, st.legal_action_mask, st.current_player,
                                                      jnp.float32(1.0)), s, jnp.zeros(batch, jnp.int32))
        acc0 = {k: z() for k in list(bp0) + list(sb0)}
        ev0 = {k: z() for k in EVENTS}
        out0 = dict(done=jnp.zeros(batch, bool), ft=jnp.zeros(batch, jnp.int32),
                    fin=jnp.full(batch, -2, jnp.int32), fin_dbl=jnp.zeros(batch, bool),
                    opened=jnp.zeros((batch, P), bool), dbl=jnp.zeros((batch, P), bool),
                    dealin=jnp.full(batch, -1, jnp.int32), took=jnp.zeros(batch, bool),
                    pen=z(), steps=jnp.zeros(batch, jnp.int32))

        def body(carry, _):
            s, key, acc, ev, out = carry
            actor, mask = s.current_player, s.legal_action_mask
            key, pk = jax.random.split(key)
            logits, _ = vforward(params, vobs(s, actor))
            a = vsample(jax.random.split(pk, batch), logits, mask)
            st = vtrans(s, a)
            live = ~out["done"]
            bp, sb = parts(s, st, a, mask, actor, jnp.float32(1.0))          # unscaled (events)
            oh = jax.nn.one_hot(actor, P) * live[:, None]
            scale = lambda k: 1.0 if k in ("hand", "win_bonus", "big_finish", "dumb_double") else shape_mult
            acc = {k: acc[k] + scale(k) * (bp[k] * live[:, None] if k in bp else sb[k][:, None] * oh)
                   for k in acc}
            slot = jnp.clip(a - PLAY_BASE, 0, N_SLOTS - 1)
            is_play = (a >= PLAY_BASE) & (a < LAYOFF_BASE)
            took_win = is_play & (s.cand_feat[ar, slot, K + 4] > 0.5)
            can_go = (s.look[:, 8] > 0.5) & (s.phase == 1) & (s.contest_stage == 0)
            e = dict(double_decl=a == A_DECLARE_DOUBLE, objection=a == A_BLOCK, counter=a == A_COUNTER,
                     gosterge_show=a == A_REVEAL_GOSTERGE, tur_decl=a == A_DECLARE_TUR, take=a == A_TAKE_DISCARD,
                     laydown=is_play, declined_goout=can_go & ~took_win & (a >= DISCARD_BASE),
                     skip_win=sb.get("skip_win", jnp.zeros(batch)) > 0,
                     dumb_double=sb.get("dumb_double", jnp.zeros(batch)) < 0)
            ev = {k: ev[k] + e[k][:, None] * oh for k in ev}
            newly = st.terminated & live
            dealt = newly & (st.finisher >= 0) & st.took_discard & (st.taken_from >= 0) & (st.taken_from != st.finisher)
            nd = lambda x: newly.reshape((-1,) + (1,) * (x.ndim - 1))
            upd = dict(done=out["done"] | st.terminated, ft=st.finish_type, fin=st.finisher,
                       fin_dbl=(st.finisher >= 0) & st.is_double[ar, jnp.maximum(st.finisher, 0)],
                       opened=st.opened, dbl=st.is_double, dealin=jnp.where(dealt, st.taken_from, -1),
                       took=st.took_discard & (st.finisher >= 0), pen=-st.rewards,
                       steps=out["steps"])
            out = {k: (out[k] | st.terminated if k == "done" else jnp.where(nd(out[k]), upd[k], out[k]))
                   for k in out}
            out["steps"] = out["steps"] + live
            return (vrefresh(st), key, acc, ev, out), None

        (_, _, acc, ev, out), _ = jax.lax.scan(body, (s, key, acc0, ev0, out0), None, length=num_steps)
        c = out["done"].astype(jnp.float32)
        n = c.sum() + 1e-8
        hand_mean = lambda x: (x * c).sum() / n
        seat_mean = lambda x: (x * c[:, None]).sum() / (n * P)
        ft, fin = out["ft"], out["fin"]
        finished = fin >= 0
        caught = ~out["opened"] & finished[:, None] & (jnp.arange(P)[None, :] != fin[:, None])
        style = {
            "completed_frac": out["done"].mean(), "hand_steps": hand_mean(out["steps"].astype(jnp.float32)),
            "finish": {"normal": hand_mean(finished & (ft == 0)), "elden": hand_mean(finished & (ft == 1)),
                       "elden_joker": hand_mean(finished & (ft == 2)), "tur": hand_mean(finished & (ft == 3)),
                       "stock_out": hand_mean(~finished),
                       "by_double": hand_mean(out["fin_dbl"]), "by_taking_discard": hand_mean(out["took"])},
            "route": {"opened": seat_mean(out["opened"] & ~out["dbl"]), "double": seat_mean(out["dbl"]),
                      "double_opened": seat_mean(out["opened"] & out["dbl"]), "caught_closed": seat_mean(caught),
                      "dealin": hand_mean(out["dealin"] >= 0) / P},
            "penalty": {"mean": seat_mean(out["pen"]), "loser_mean": (out["pen"] * c[:, None]).sum()
                        / (n * (P - 1) + 1e-8)},
            "events": {k: seat_mean(v) for k, v in ev.items()},
            "reward": {k: seat_mean(v) for k, v in acc.items()},
        }
        return style

    return jax.jit(run, static_argnums=(2,))


# --------------------------------------------------------------------------- #
# full matches: the game's real objective (lowest 11-hand total), seat-randomized
# --------------------------------------------------------------------------- #
def make_match_eval(env, num_steps: int, n_rounds: int = 11, opponent: str | None = None):
    """`run(pa, pb, key, batch)`: `batch` matches of `n_rounds` hands (dealer rotating, the tally
    written into each hand's state as in training). Policy A holds one seat for the whole match;
    the others play net `pb`, or the heuristic `opponent` (a `baselines.HEURISTICS` name, then
    `pb` is ignored). Matches not finished within `num_steps` steps are excluded. Returns A's
    match win rate (lowest total, ties shared), mean placement in [-1, 1], A's mean total and the
    opponents' mean total."""
    from .match import with_match, _placement
    vdeal = jax.vmap(env._deal)
    vrefresh = env.batch_refresh
    vtrans = jax.vmap(env._transition)
    vobs = jax.vmap(env.observe)
    vforward = jax.vmap(net.forward, in_axes=(None, 0))
    vsample = jax.vmap(net.sample)
    vheur = jax.vmap(bl.HEURISTICS[opponent]) if opponent else None
    P = env.P

    def _pick(a, b, cond):
        return jax.tree.map(lambda x, y: jnp.where(cond.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

    def run(pa, pb, key, batch):
        key, ik, sk, dk = jax.random.split(key, 4)
        a_seat = jax.random.randint(sk, (batch,), 0, P)
        dealer = jax.random.randint(dk, (batch,), 0, P)
        ms = jnp.zeros((batch, P))
        hidx = jnp.zeros((batch,), jnp.int32)
        st = vrefresh(with_match(vdeal(jax.random.split(ik, batch), dealer), ms, hidx, n_rounds))

        def body(c, _):
            st, key, ms, hidx, dealer = c
            actor, mask = st.current_player, st.legal_action_mask
            obs = vobs(st, actor)
            key, ka, kb, rk = jax.random.split(key, 4)
            la, _ = vforward(pa, obs)
            a_a = vsample(jax.random.split(ka, batch), la, mask)
            if vheur is None:
                lb, _ = vforward(pb, obs)
                a_b = vsample(jax.random.split(kb, batch), lb, mask)
            else:
                a_b = vheur(st, mask)
            nxt = vtrans(st, jnp.where(actor == a_seat, a_a, a_b))
            done = nxt.terminated
            live = hidx < n_rounds
            ms_n = ms + jnp.where((done & live)[:, None], nxt.score, 0.0)
            hidx_n = hidx + (done & live).astype(jnp.int32)
            dealer_n = jnp.where(done, (dealer + 1) % P, dealer)
            fresh = with_match(vdeal(jax.random.split(rk, batch), dealer_n), ms_n,
                               jnp.minimum(hidx_n, n_rounds - 1), n_rounds)
            return (vrefresh(_pick(fresh, nxt, done)), key, ms_n, hidx_n, dealer_n), None

        (_, _, ms, hidx, _), _ = jax.lax.scan(body, (st, key, ms, hidx, dealer), None, length=num_steps)
        c = (hidx >= n_rounds).astype(jnp.float32)
        n = c.sum() + 1e-8
        is_min = ms == ms.min(axis=1)[:, None]
        ar = jnp.arange(batch)
        win = is_min[ar, a_seat] / is_min.sum(axis=1)
        place = _placement(ms)[ar, a_seat]
        tot_a = ms[ar, a_seat]
        tot_o = (ms.sum(1) - tot_a) / (P - 1)
        return {"match_win": (win * c).sum() / n, "placement": (place * c).sum() / n,
                "total": (tot_a * c).sum() / n, "opp_total": (tot_o * c).sum() / n,
                "completed_frac": c.mean()}

    return jax.jit(run, static_argnums=(3,))
