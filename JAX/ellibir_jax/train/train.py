"""PPO training loop: collect -> update -> eval -> checkpoint.

Collection and updates run on the device (jit + vmap + scan); the Python loop only schedules
iterations, logs and saves checkpoints.
"""

from __future__ import annotations

import json
import os
import time

import jax
import jax.numpy as jnp
import optax

from ..env import EllibirEnv
from ..action import (NUM_ACTIONS, A_DECLARE_DOUBLE, A_DECLARE_TUR, A_BLOCK, A_COUNTER, PLAY_BASE,
                      LAYOFF_BASE, A_TAKE_DISCARD)
from .. import observation as obs_mod
from . import (network as net, selfplay, ppo, evaluate, checkpoint, curriculum,
               league, mixed, gamelog, match, mixed_match, special_deal, chase_rule, stopping,
               baselines)
from .rewards import shaping_from_config
from .config import Config


def _warm_pad(params: dict, target_base: int) -> dict:
    """Init from a checkpoint with a smaller base observation: zero-pad the first actor / critic
    layers (new features start with zero weight, so behaviour is unchanged)."""
    actor, critic = params["actor"], params["critic"]
    wa, ba, ga, bta = actor["trunk"][0]
    old_base = wa.shape[0]
    extra = target_base - old_base
    if extra <= 0:
        return params
    wa = jnp.concatenate([wa, jnp.zeros((extra, wa.shape[1]), wa.dtype)], axis=0)
    wc, bc, gc, btc = critic["trunk"][0]                  # critic input = [base | privileged]
    wc = jnp.concatenate([wc[:old_base], jnp.zeros((extra, wc.shape[1]), wc.dtype), wc[old_base:]], 0)
    actor = {**actor, "trunk": [(wa, ba, ga, bta)] + list(actor["trunk"][1:])}
    critic = {**critic, "trunk": [(wc, bc, gc, btc)] + list(critic["trunk"][1:])}
    return {"actor": actor, "critic": critic}


def _load_opponent(path: str, base_dim: int, P: int):
    """Params of an outside agent, checked against this table size."""
    params = checkpoint.load_params(path)
    got = checkpoint.base_obs_dim(params)
    if got != base_dim:
        raise ValueError(f"{path} does not fit a {P}-player table (its observation has {got} public "
                         f"features, this table needs {base_dim}); use an agent trained for {P} players")
    return params


def shaping_multiplier(cfg: Config, it: int) -> float:
    """`shaping_initial` (1.0) until `shaping_anneal_start` of training, then linear down to
    `shaping_final` (a continued run can start low, e.g. 0.2)."""
    s0 = getattr(cfg, "shaping_initial", 1.0)
    frac = it / max(1, cfg.iterations - 1)
    if frac <= cfg.shaping_anneal_start:
        return float(s0)
    t = (frac - cfg.shaping_anneal_start) / max(1e-8, 1.0 - cfg.shaping_anneal_start)
    return float(s0 + t * (cfg.shaping_final - s0))


def train(cfg: Config, resume: str | None = None):
    if not cfg.ckpt_dir:
        cfg.ckpt_dir = checkpoint.run_dir(cfg.num_players)
    env = EllibirEnv(cfg.num_players)
    dims = obs_mod.obs_dims(env.P)
    cfg.obs_dim = dims["base"] + dims["cand"] + dims["priv"]
    key = jax.random.PRNGKey(cfg.seed)

    key, pk = jax.random.split(key)
    params = net.init_params(pk, dims, cfg.hidden, cfg.critic_hidden, cfg.score_dim)
    if cfg.double_bias_init:
        # the irreversible "go double" actions (declare / object / counter) start unlikely: they
        # are legal at nearly every closed decision (and 50/50 in a contest), so a uniform start
        # floods early self-play with doubles. PPO can still raise them if doubling pays.
        fw, fb = params["actor"]["fixed"]
        fb = fb.at[jnp.array([A_DECLARE_DOUBLE, A_BLOCK, A_COUNTER])].set(cfg.double_bias_init)
        params["actor"]["fixed"] = (fw, fb)
    per_it = cfg.epochs * cfg.num_minibatches
    s0 = int(getattr(cfg, "sched_start", 0))
    # lr: `lr` -> 0 over [sched_start, iterations) (optimizer steps; a continued run restarts it)
    lr = (optax.linear_schedule(cfg.lr, 0.0, max(1, cfg.iterations - s0) * per_it,
                                transition_begin=s0 * per_it) if cfg.anneal_lr else cfg.lr)
    wu = int(getattr(cfg, "lr_warmup_iters", 0))
    if cfg.anneal_lr and wu > 0:
        # a continued run otherwise jumps from lr ~0 (the last run's end) to the peak in one update,
        # with Adam's moments carried over -- a likely cause of the generic restart dip
        lr = optax.join_schedules(
            [optax.linear_schedule(0.0, cfg.lr, wu * per_it, transition_begin=s0 * per_it),
             optax.linear_schedule(cfg.lr, 0.0, max(1, cfg.iterations - s0 - wu) * per_it)],
            [(s0 + wu) * per_it])
    tx = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr))
    opt_state = tx.init(params)
    start = 0
    if resume:
        params, opt_state, start, _ = checkpoint.load(resume)
        print(f"resumed from {resume} @ step {start}")
        if cfg.surgery_step >= 0 and start == cfg.surgery_step and cfg.tur_bias_add:
            fw, fb = params["actor"]["fixed"]
            params["actor"]["fixed"] = (fw, fb.at[A_DECLARE_TUR].add(cfg.tur_bias_add))
            print(f"surgery @ {start}: declare-tur logit bias {cfg.tur_bias_add:+.2f}")
    elif cfg.warm_start:
        params = _warm_pad(checkpoint.load_params(cfg.warm_start), dims["base"])
        opt_state = tx.init(params)
        print(f"warm-started from {cfg.warm_start}")

    cdeal = (curriculum.make_curriculum_deal(env, cfg.curriculum_pairs_frac)
             if cfg.use_curriculum else None)
    sh = shaping_from_config(cfg)
    common = dict(shaping=sh, curriculum_deal=cdeal, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)
    collect = selfplay.make_collect(env, cfg.num_steps, use_gae=cfg.use_gae, **common)
    pool = mixed_collect = match_init = match_collect = league_collect = None
    mm_init = mm_collect = None
    frozen_nets, snaps = [], []
    if cfg.use_mixed_match:                # 11-hand matches vs policy / heuristics / frozen nets
        # frozen seat types: [frozen_opponent] (always, as before) + [frozen_opponent2] + [snapshot]
        p_fr = [cfg.mix_p_frozen]
        frozen_nets.append(_load_opponent(cfg.frozen_opponent, dims["base"], env.P) if cfg.frozen_opponent else params)
        if cfg.frozen_opponent:
            print(f"frozen opponent: {cfg.frozen_opponent} ({cfg.mix_p_frozen:.0%} of seats)")
        if cfg.frozen_opponent2:
            p_fr.append(cfg.mix_p_frozen2)
            frozen_nets.append(_load_opponent(cfg.frozen_opponent2, dims["base"], env.P))
            print(f"frozen opponent 2: {cfg.frozen_opponent2} ({cfg.mix_p_frozen2:.0%} of seats)")
        if cfg.frozen_opponent3:
            p_fr.append(cfg.mix_p_frozen3)
            frozen_nets.append(_load_opponent(cfg.frozen_opponent3, dims["base"], env.P))
            print(f"frozen opponent 3: {cfg.frozen_opponent3} ({cfg.mix_p_frozen3:.0%} of seats)")
        if cfg.mix_p_snap > 0:
            p_fr.append(cfg.mix_p_snap)
            if resume and cfg.snap_seed_from >= 0:
                # the league's history is on disk: refill the pool, oldest first
                for k_ in range(cfg.snap_keep - 1, 0, -1):
                    st_ = start - k_ * cfg.snap_every
                    pth_ = os.path.join(cfg.ckpt_dir, f"{cfg.run_name}_step{st_:06d}.pkl")
                    if st_ >= cfg.snap_seed_from and os.path.exists(pth_):
                        snaps.append(checkpoint.load_params(pth_))
                if snaps:
                    print(f"snapshot pool refilled from disk: {len(snaps)} earlier checkpoints "
                          f"(every {cfg.snap_every} its back to {start - len(snaps) * cfg.snap_every})")
            snaps.append(params)
            frozen_nets.append(params)
            print(f"snapshot opponents: every {cfg.snap_every} its, keep {cfg.snap_keep} "
                  f"({cfg.mix_p_snap:.0%} of seats)")
        sdeck = None
        if cfg.special_frac > 0:
            sdeck = special_deal.make_special_deck(
                env, frac=cfg.special_frac,
                weights=tuple(float(x) for x in cfg.special_weights.split(",")),
                dist_p=tuple(float(x) for x in cfg.special_dist.split(",")),
                p_learner=cfg.special_p_learner, p_hint=cfg.special_p_hint,
                p_hint_free=cfg.special_p_hint_free)
            print(f"big-finish curriculum: {cfg.special_frac:.0%} of hands (routes "
                  f"{cfg.special_weights} = elden, elden+joker, tur, double)")
        mm_init, mm_collect = mixed_match.make_mixed_match_collect(
            env, cfg.num_steps, p_self=cfg.mix_p_self, p_frozen=tuple(p_fr),
            heur_weights=cfg.mix_heur_weights, n_rounds=cfg.match_rounds, match_coef=cfg.match_coef,
            use_gae=True, special_deck=sdeck,
            mc_actions=(A_DECLARE_TUR,) if cfg.tur_mc_return else (),
            match_reward=cfg.match_reward, match_sigma=cfg.match_sigma,
            rule_rows=chase_rule.RULES[cfg.chase_rule] if cfg.chase_rule else None,
            stop_coef=stopping.load_model(cfg.stop_model) if cfg.stop_model else None,
            stop_o_min=cfg.stop_o_min, rand_table=cfg.mix_rand_table,
            deal_k=cfg.fast_deal_k, dec_k=cfg.fast_dec_k,
            dbl_floor=bool(cfg.stop_model) and (cfg.dbl_floor_p > 0 or cfg.dbl_floor_p_final > 0),
            dbl_floor_pairs=cfg.dbl_floor_pairs,
            take_floor=bool(cfg.stop_model) and (cfg.take_floor_p > 0 or cfg.take_floor_p_final > 0),
            **common)
        if cfg.mix_rand_table > 0:
            print(f"fully random tables: {cfg.mix_rand_table:.0%} of matches (every non-learner seat "
                  f"uniform over policy / {len(baselines.HEURISTICS)} heuristics / {len(p_fr)} frozen nets)")
        if cfg.stop_model:
            print(f"stop-or-hold decisions: model {cfg.stop_model}, hint {cfg.stop_hint} -> "
                  f"{cfg.stop_hint_final}, floor P(hold) >= {cfg.stop_floor_p} -> {cfg.stop_floor_p_final} "
                  f"(coef {cfg.stop_floor_coef}, where gain > {cfg.stop_floor_gmin})")
            if cfg.dbl_floor_p > 0 or cfg.dbl_floor_p_final > 0:
                print(f"first-double floor: P(declare double) >= {cfg.dbl_floor_p} -> {cfg.dbl_floor_p_final} "
                      f"where no other seat is double"
                      + (f" and the seat holds >= {cfg.dbl_floor_pairs} pairs" if cfg.dbl_floor_pairs > 0 else "")
                      + f" (coef {cfg.dbl_floor_coef})")
            if cfg.take_floor_p > 0 or cfg.take_floor_p_final > 0:
                print(f"take floor: P(take the discard) >= {cfg.take_floor_p} -> {cfg.take_floor_p_final} "
                      f"where a closed seat can open with it / a double pairs it (coef {cfg.take_floor_coef})")
        # opponent schedule: seat-type probabilities per rollout (heuristics fade out)
        H_ = len(baselines.HEURISTICS)
        w_ = [float(x) for x in cfg.mix_heur_weights.split(",")] if cfg.mix_heur_weights else [1.0] * H_
        pf0 = [float(x) for x in p_fr]
        ph0 = max(0.0, 1.0 - cfg.mix_p_self - sum(pf0))

        def seat_probs(it_):
            if cfg.mix_heur_final < 0:
                ph = ph0
            else:
                span = max(1.0, cfg.mix_sched_frac * (cfg.iterations - s0))
                fr_ = min(1.0, max(0.0, (it_ - s0) / span))
                ph = ph0 + fr_ * (min(cfg.mix_heur_final, ph0) - ph0)
            freed = ph0 - ph
            pf = [x + freed * x / max(sum(pf0), 1e-8) for x in pf0]
            return jnp.asarray([cfg.mix_p_self] + [ph * x / sum(w_) for x in w_] + pf, jnp.float32)
        if cfg.mix_heur_final >= 0:
            print(f"opponent schedule: heuristic seats {ph0:.2f} -> {min(cfg.mix_heur_final, ph0):.2f} over "
                  f"{cfg.mix_sched_frac:.0%} of the run (their share goes to the frozen nets)")
        if cfg.chase_rule:
            print(f"chase-rule kickstart: rule '{cfg.chase_rule}', coef {cfg.kick_coef} -> "
                  f"{cfg.kick_coef_final} over {cfg.kick_iters or 'all'} its")
        if cfg.match_reward != "final":
            print(f"match reward: {cfg.match_reward} (sigma {cfg.match_sigma}, coef {cfg.match_coef})")
    elif cfg.use_match:                      # matches span rollouts -> GAE bootstraps at the boundary
        match_init, match_collect = match.make_match_collect(
            env, cfg.num_steps, use_gae=True, n_rounds=cfg.match_rounds,
            placement=cfg.match_placement, **common)
    elif cfg.use_mixed:
        mixed_collect = mixed.make_mixed_collect(env, cfg.num_steps, p_self=cfg.mix_p_self,
                                                 use_gae=cfg.use_gae, heur_weights=cfg.mix_heur_weights,
                                                 **common)
    elif cfg.use_league:
        league_collect = league.make_league_collect(env, cfg.num_steps, use_gae=cfg.use_gae, **common)
        pool = league.Pool(cfg.league_size, cfg.league_p_self, cfg.seed)
    ref_params = _load_opponent(cfg.h2h_ref, dims["base"], env.P) if cfg.h2h_ref else None
    snap_rng = jax.random.PRNGKey(cfg.seed + 7)
    update = ppo.make_update(tx, cfg.epochs, cfg.num_minibatches, cfg.clip, cfg.vf_coef, cfg.ent_coef,
                             logit_coef=cfg.logit_coef,
                             anchor_coef=cfg.kick_anchor if cfg.chase_rule else 0.0,
                             floor_gmin=cfg.stop_floor_gmin, target_kl=cfg.target_kl,
                             stop_anchor=cfg.stop_anchor if cfg.stop_model else 0.0)
    if cfg.target_kl:
        print(f"target-KL guard: an update stops once KL > {1.5 * cfg.target_kl:g}")
    if cfg.logit_coef:
        print(f"legal-logit variance penalty: {cfg.logit_coef:g}")
    eval_fn = evaluate.make_eval(env, cfg.eval_steps)
    h2h_fn = evaluate.make_h2h(env, cfg.eval_steps)
    style_fn = evaluate.make_style(env, cfg.eval_steps, sh)
    glogger = gamelog.make_logger(env, cfg.log_games, cfg.eval_steps) if cfg.log_every else None
    games_path = os.path.join(cfg.ckpt_dir, f"{cfg.run_name}_games.jsonl")
    frozen0 = params
    first = os.path.join(cfg.ckpt_dir, f"{cfg.run_name}_step000000.pkl")
    if resume and os.path.exists(first):                 # vs-init stays against the real start
        frozen0 = checkpoint.load_params(first)
    frozen_prev = params
    match_carry = None

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    logf = open(os.path.join(cfg.ckpt_dir, f"{cfg.run_name}_log.jsonl"), "a")
    print(f"train {cfg.run_name}: {cfg.iterations} iters x (batch {cfg.batch} x {cfg.num_steps} steps), "
          f"obs {cfg.obs_dim}, actions {NUM_ACTIONS}, params {net.n_params(params):,}")

    @jax.jit
    def traj_stats(traj):
        done, fin, act, v = traj["done"], traj["fin"], traj["action"], traj["valid"]
        n_dec = act.size
        out = {"valid": v.mean(), "hands": done.sum(),
               "finish": (done & (fin >= 0)).sum() / (done.sum() + 1e-8),
               "decl": ((act == A_DECLARE_DOUBLE) | (act == A_BLOCK) | (act == A_COUNTER)).sum() / n_dec * 1000,
               "play": ((act >= PLAY_BASE) & (act < LAYOFF_BASE)).sum() / n_dec * 1000,
               "ret": (traj["returns"] * v).sum() / (v.sum() + 1e-8),
               "matches": traj["match_done"].sum() if "match_done" in traj else jnp.float32(0)}
        if "spec_seat" in traj:
            # big-finish curriculum hands played by the current policy: how they ended, per route
            sp = done & (traj["spec_seat"] >= 0) & traj["spec_type"]
            won = sp & (fin == traj["spec_seat"])
            ft, rt = traj["finish_type"], traj["spec_route"]
            # hit = the route's own finish (upgrade: the x4 joker-last finish it can hold for)
            target = jnp.where(rt == 0, ft == 1, jnp.where((rt == 1) | (rt == 4), ft == 2,
                                                        jnp.where(rt == 2, ft == 3, ft >= 1)))
            out["spec_n"] = sp.sum()
            for r, name in enumerate(special_deal.ROUTES):
                m = sp & (rt == r)
                n = m.sum() + 1e-8
                out[f"spec_{name}_n"] = m.sum()
                out[f"spec_{name}_win"] = (won & m).sum() / n
                out[f"spec_{name}_hit"] = (won & m & target).sum() / n
                out[f"spec_{name}_x4"] = (won & m & (ft >= 2)).sum() / n
            out["spec_tur_decl"] = (sp & (rt == 2) & traj["tur_declared"]).sum() / (out["spec_tur_n"] + 1e-8)
        if "dec_typ" in traj:
            # stop-or-hold decisions of the training seats: how many, how often held, the model's gain
            for t_, nm in ((1, "O"), (2, "G"), (3, "T"), (4, "D"), (5, "K")):
                m = traj["dec_typ"] == t_
                nn = m.sum() + 1e-8
                out[f"dec_{nm}_n"] = m.sum()
                out[f"dec_{nm}_held"] = (traj["dec_held"] & m).sum() / nn
                out[f"dec_{nm}_gain"] = (traj["dec_gain"] * m).sum() / nn
                out[f"dec_{nm}_pos"] = ((traj["dec_gain"] > 0) & m).sum() / nn
            # the floors' own actions: taken at K states, declared at D states (per state)
            mk, md = traj["dec_typ"] == 5, traj["dec_typ"] == 4
            out["dec_K_took"] = ((act == A_TAKE_DISCARD) & mk).sum() / (mk.sum() + 1e-8)
            out["dec_D_decl"] = ((act == A_DECLARE_DOUBLE) & md).sum() / (md.sum() + 1e-8)
        return out

    for it in range(start, cfg.iterations):
        key, ck, uk = jax.random.split(key, 3)
        t0 = time.perf_counter()
        difficulty = min(1.0, it / max(1.0, cfg.iterations * cfg.curriculum_frac))
        smult = shaping_multiplier(cfg, it)
        if mm_collect is not None:
            if match_carry is None:
                key, mk = jax.random.split(key)
                match_carry = mm_init(mk, cfg.batch)
            if snaps:                                   # league slot: one snapshot per rollout
                if it % cfg.snap_every == 0 and it != start:
                    snaps.append(params)
                    del snaps[:-cfg.snap_keep]
                snap_rng, sk_ = jax.random.split(snap_rng)
                frozen_nets[-1] = snaps[int(jax.random.randint(sk_, (), 0, len(snaps)))]
            traj, match_carry = mm_collect(params, tuple(frozen_nets), match_carry, ck, difficulty, smult,
                                           seat_probs(it))
        elif match_collect is not None:
            if match_carry is None:
                key, mk = jax.random.split(key)
                match_carry = match_init(mk, cfg.batch)
            traj, match_carry = match_collect(params, match_carry, ck, difficulty, smult)
        elif mixed_collect is not None:
            traj = mixed_collect(params, ck, cfg.batch, difficulty, smult)
        elif pool is not None:
            if it % cfg.league_refresh == 0:
                pool.add(params)
            traj = league_collect(params, pool.sample(params), ck, cfg.batch, difficulty, smult)
        else:
            traj = collect(params, ck, cfg.batch, difficulty, smult)
        jax.block_until_ready(traj["action"])
        t_col = time.perf_counter() - t0                # rollout (env + every seat's policy)
        # rollout statistics first: the update consumes (donates) the trajectory buffers so XLA
        # can reuse their memory -- the 12 GB card otherwise OOMs after ~90 iterations
        st = traj_stats(traj)
        fr = min(1.0, max(0.0, (it - s0) / max(1, cfg.iterations - 1 - s0)))
        ent = cfg.ent_coef + fr * (getattr(cfg, "ent_coef_final", cfg.ent_coef) - cfg.ent_coef)
        # critic warm-up after a surgery: the policy is frozen for `actor_freeze_iters` iterations
        # so the value net first learns the newly reachable states (e.g. frozen tur hands) --
        # otherwise its early bias decided the new action's fate (tur collapsed in 10 its)
        warm = (bool(resume) and cfg.surgery_step >= 0 and start == cfg.surgery_step
                and it < start + cfg.actor_freeze_iters)          # (a fresh run: resume is None)
        kspan = cfg.kick_iters if cfg.kick_iters > 0 else max(1, cfg.iterations - 1 - s0)
        kfr = min(1.0, max(0.0, (it - s0) / kspan))
        kick = cfg.kick_coef + kfr * (cfg.kick_coef_final - cfg.kick_coef)
        span_ = max(1, cfg.iterations - 1 - s0)
        sfr = min(1.0, max(0.0, (it - s0) / span_))
        hint = cfg.stop_hint + sfr * (cfg.stop_hint_final - cfg.stop_hint)
        floor_p = cfg.stop_floor_p + sfr * (cfg.stop_floor_p_final - cfg.stop_floor_p)
        dfloor_p = cfg.dbl_floor_p + sfr * (cfg.dbl_floor_p_final - cfg.dbl_floor_p)
        tfloor_p = cfg.take_floor_p + sfr * (cfg.take_floor_p_final - cfg.take_floor_p)
        params, opt_state, m = update(params, opt_state, traj, uk, jnp.float32(ent),
                                      jnp.float32(0.0 if warm else 1.0), jnp.float32(kick),
                                      jnp.float32(hint), jnp.float32(floor_p),
                                      jnp.float32(cfg.stop_floor_coef if cfg.stop_model else 0.0),
                                      jnp.float32(dfloor_p),
                                      jnp.float32(cfg.dbl_floor_coef if cfg.stop_model else 0.0),
                                      jnp.float32(tfloor_p),
                                      jnp.float32(cfg.take_floor_coef if cfg.stop_model else 0.0))
        if cfg.stop_model:
            m["stop_hint"], m["floor_p"], m["dbl_floor_p"] = hint, floor_p, dfloor_p
            m["take_floor_p"] = tfloor_p
        if cfg.chase_rule:
            m["kick_coef"] = kick
        m["actor_frozen"] = float(warm)
        jax.block_until_ready(params)
        m["t_collect"] = t_col
        m["t_update"] = time.perf_counter() - t0 - t_col
        del traj
        m = {k: float(v) for k, v in m.items()}
        dt = time.perf_counter() - t0
        st = {k: float(v) for k, v in st.items()}
        valid, sp_hands, sp_finish = st["valid"], int(st["hands"]), st["finish"]
        sp_decl, sp_play, ret = st["decl"], st["play"], st["ret"]
        rec = {"it": it, "time_s": round(dt, 2), "valid": round(valid, 3), "diff": round(difficulty, 3),
               "shape_mult": round(smult, 3), "sp_hands": sp_hands, "sp_finish": round(sp_finish, 3),
               "sp_decl_k": round(sp_decl, 3), "sp_play_k": round(sp_play, 3), "ret": round(ret, 4),
               "sp_matches": int(st["matches"]), "ent_coef": round(ent, 5),
               "steps_per_s": round(cfg.batch * cfg.num_steps / dt), **{k: round(v, 4) for k, v in m.items()}}
        if "spec_n" in st:
            rec["special"] = {k[5:]: round(v, 4) for k, v in st.items() if k.startswith("spec_")}

        if cfg.eval_every and (it % cfg.eval_every == 0 or it == cfg.iterations - 1):
            key, e1, e2, e3, e4, e5 = jax.random.split(key, 6)
            rr = {k: float(v) for k, v in eval_fn(params, e1, cfg.eval_games, "random").items()}
            gn = {k: float(v) for k, v in eval_fn(params, e2, cfg.eval_games, "greedy_normal").items()}
            gd = {k: float(v) for k, v in eval_fn(params, e5, cfg.eval_games, "greedy_double").items()}
            hi = {k: float(v) for k, v in h2h_fn(params, frozen0, e3, cfg.eval_games).items()}
            hp = {k: float(v) for k, v in h2h_fn(params, frozen_prev, e4, cfg.eval_games).items()}
            frozen_prev = params
            key, e6 = jax.random.split(key)
            sty = jax.device_get(style_fn(params, e6, cfg.eval_games, jnp.float32(smult)))
            rec["style"] = jax.tree_util.tree_map(lambda v: round(float(v), 4), sty)
            fm = sty["finish"]
            print(f"       style: finish normal {float(fm['normal']):.2f} elden {float(fm['elden']):.2f} "
                  f"joker {float(fm['elden_joker']):.2f} tur {float(fm['tur']):.3f} stock-out {float(fm['stock_out']):.2f}"
                  f" | double {float(sty['route']['double']):.2f} opened {float(sty['route']['opened']):.2f}"
                  f" | deal-in {float(sty['route']['dealin']):.3f}")
            rec["eval_vs_random"] = {k: round(v, 3) for k, v in rr.items()}
            rec["eval_vs_gnormal"] = {k: round(v, 3) for k, v in gn.items()}
            rec["eval_vs_gdouble"] = {k: round(v, 3) for k, v in gd.items()}
            rec["vs_init"] = {k: round(v, 3) for k, v in hi.items()}
            rec["vs_prev"] = {k: round(v, 3) for k, v in hp.items()}
            ref_s = ""
            if ref_params is not None:
                key, e7 = jax.random.split(key)
                hr = {k: float(v) for k, v in h2h_fn(params, ref_params, e7, cfg.eval_games).items()}
                rec["vs_ref"] = {k: round(v, 3) for k, v in hr.items()}
                ref_s = f" | vs.ref {hr['win_rate']:.2f} edge {hr.get('edge', 0.0):+.1f}"
            print(f"[{it:4d}] {dt:4.1f}s valid {valid:.2f} sp_fin {sp_finish:.3f} | vs.init {hi['win_rate']:.2f}"
                  f"{ref_s} | vs.rand {rr['win_rate']:.2f} | vs.gN {gn['win_rate']:.2f} | vs.gD {gd['win_rate']:.2f}")
            if "spec_n" in st:
                print("       special: " + " | ".join(
                    f"{nm} n{int(st[f'spec_{nm}_n'])} win {st[f'spec_{nm}_win']:.2f} hit {st[f'spec_{nm}_hit']:.2f}"
                    for nm in special_deal.ROUTES) + f" | tur declared {st['spec_tur_decl']:.2f}")
            if "dec_O_n" in st:
                print("       decisions: " + " | ".join(
                    f"{nm} n{int(st[f'dec_{nm}_n'])} held {st[f'dec_{nm}_held']:.3f} gain "
                    f"{st[f'dec_{nm}_gain']:+.1f} (+ {st[f'dec_{nm}_pos']:.2f})" for nm in ("O", "G", "T"))
                      + f" | D n{int(st['dec_D_n'])} declared {st['dec_D_decl']:.3f}"
                      + f" | K n{int(st['dec_K_n'])} took {st['dec_K_took']:.3f}")
        else:
            print(f"[{it:4d}] {dt:4.1f}s valid {valid:.2f} sp_fin {sp_finish:.3f} | "
                  f"pg {m['pg']:+.3f} vf {m['vf']:.3f} ent {m['ent']:.2f} kl {m['kl']:.3f} "
                  f"lvar {m.get('lvar', float('nan')):.0f}" +
                  (f" klstop {m.get('kl_stop', 0.0):.2f}" if cfg.target_kl else "") +
                  (f" | rule {m['kick_frac']:.4f} agree {m['kick_agree']:.3f} nll {m['kick_nll']:.1f}"
                   f" anc {m.get('anchor', 0.0):.4f}"
                   if 'kick_frac' in m else "") +
                  (f" | pHold O {m.get('p_hold_O', float('nan')):.3f} G {m.get('p_hold_G', float('nan')):.3f} "
                   f"T {m.get('p_hold_T', float('nan')):.3f} floor {m.get('floor_on', float('nan')):.2f}"
                   f" | pDbl {m.get('p_dbl_D', float('nan')):.4f}"
                   f" pTake {m.get('p_take_K', float('nan')):.3f}"
                   if 'dec_frac' in m else ""))

        logf.write(json.dumps(rec) + "\n"); logf.flush()
        if glogger and (it % cfg.log_every == 0 or it == cfg.iterations - 1):
            key, gk = jax.random.split(key)
            nw = gamelog.write_games(games_path, it, glogger(params, gk))
            print(f"       logged {nw} games -> {os.path.basename(games_path)}")
        # (a resumed run never overwrites the checkpoint it resumed from: it stays the pristine
        #  start, so a crash-resume re-applies any surgery to the same params)
        if cfg.ckpt_every and (it % cfg.ckpt_every == 0 or it == cfg.iterations - 1) \
                and not (resume and it == start):
            checkpoint.save(cfg.ckpt_dir, cfg.run_name, it, params, opt_state, cfg.to_dict())

    logf.close()
    path = checkpoint.save(cfg.ckpt_dir, cfg.run_name, cfg.iterations, params, opt_state, cfg.to_dict())
    print(f"done. final checkpoint: {path}")
    return params
