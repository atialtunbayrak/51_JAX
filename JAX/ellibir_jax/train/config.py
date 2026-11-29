"""Training hyperparameters (one dataclass, saved inside every checkpoint)."""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class Config:
    # env
    num_players: int = 3
    obs_dim: int = 0                        # filled from the observation at startup

    # networks: a policy trunk over public features plus a shared scorer for the PLAY slots, and a
    # separate value net that also sees the hidden cards
    hidden: tuple = (1024,) * 6
    critic_hidden: tuple = (768,) * 4
    score_dim: int = 256
    double_bias_init: float = -4.5          # starting logit bias of declare-double / object / counter

    # rollout and reward
    batch: int = 512
    num_steps: int = 512
    gamma: float = 1.0
    reward_transform: str = "log"           # "log": -ln(1 + penalty/100) | "clip": linear + clip
    log_scale: float = 100.0                # "log": -c ln(1 + pen/log_scale), c so 100 points = -ln 2
    reward_mode: str = "absolute"           # "absolute" | "zero_sum"
    reward_scale: float = 0.01              # ("clip" transform only)
    reward_clip: float = 2.0                # ("clip" transform only)

    # shaping terms (all scaled by a multiplier that anneals to `shaping_final`)
    shape_scale: float = 0.005              # potential: hand penalty shed
    double_coef: float = 0.1                # declaring double with / without pair material
    double_target: float = 4.0
    dead_coef: float = 0.01                 # potential: dead cards in hand
    pair_grace_turns: int = 6               # a closed seat's lone pair isn't dead for this many turns
    joker_open_coef: float = 0.05           # potential: holding a joker while opened
    layoff_open_coef: float = 0.02          # discarding when a lay-off was available
    double_meld_coef: float = 0.01          # potential: a double's meld grown to 4
    reveal_coef: float = 0.03               # showing the gösterge with >= 1 pair
    unopened_finish_pen: float = 30.0       # extra raw penalty for being caught unopened
    feed_coef: float = 0.1                  # my discard used by an opponent (x their win multiplier)
    feed_cap: float = 0.5
    dealin_coef: float = 0.05               # discarder whose card the finisher went out with
    skip_win_coef: float = 0.15             # passing on a x2 go-out to aim for x4 / x8 when safe
    skip_safe_stuck: int = 3                # "safe": every opponent has >= this many stuck cards
    skip_min_stock: int = 8                 # ... and the stock has at least this many cards
    isler_throw_coef: float = 0.0           # unused (işlek discards are illegal in the engine)
    gosterge_timing_coef: float = 0.1       # swap the gösterge in the turn its pair goes down
    double_unseen_coef: float = 0.02        # discarding an unseen-twin card to a double sitting next
    dist_coef: float = 0.01                 # potential: stuck cards (distance to going out)
    shaping_initial: float = 1.0            # shaping multiplier before the anneal
    shaping_anneal_start: float = 0.5       # fraction of training after which shaping ramps down
    shaping_final: float = 0.0              # shaping multiplier at the end of training

    # objective bonuses (never annealed)
    win_bonus_coef: float = 0.25            # finisher += coef x mean penalty it inflicted
    tur_bonus: float = 0.5                  # going out by tur (x8)
    double_elden_bonus: float = 0.4         # a double going out in its opening turn
    elden_bonus: float = 0.0                # going out elden (x2)
    elden_joker_bonus: float = 0.0          # going out elden with a joker discard (x4)
    dumb_double_pen: float = 0.0            # going double after another seat did, in a turn that ends
                                            # without taking the discard, opening or going out

    # near-finish curriculum for early training (difficulty anneals 0 -> 1)
    use_curriculum: bool = True
    curriculum_frac: float = 0.3
    curriculum_pairs_frac: float = 0.5

    # single-hand training modes (the 3p / 4p recipes use `use_mixed_match` instead)
    use_league: bool = False                # opponents from a pool of past snapshots
    league_size: int = 8
    league_p_self: float = 0.4
    league_refresh: int = 50
    use_mixed: bool = False                 # each seat is the policy or a heuristic bot
    mix_p_self: float = 0.4                 # share of seats played by the learning policy
    # heuristic weights in baselines.HEURISTICS order: greedy-normal, greedy-double, elden-normal,
    # elden-double, opportunistic-double
    mix_heur_weights: str = "1,1,0.25,0.25,1"

    # 11-hand match training: seats are the policy, heuristic bots, frozen nets or snapshots
    use_mixed_match: bool = False
    mix_p_frozen: float = 0.0               # share of seats played by `frozen_opponent`
    frozen_opponent: str = ""               # checkpoint of an outside agent (same player count)
    mix_p_frozen2: float = 0.0
    frozen_opponent2: str = ""
    mix_p_frozen3: float = 0.0
    frozen_opponent3: str = ""
    mix_p_snap: float = 0.0                 # share of seats played by a snapshot of this run
    snap_every: int = 25                    # add the current params to the snapshot pool every N its
    snap_keep: int = 6                      # snapshots kept; one is sampled per rollout
    snap_seed_from: int = -1                # >= 0: on resume, refill the pool from this run's
                                            # checkpoints at or after this step
    mix_rand_table: float = 0.0             # share of matches whose other seats are drawn uniformly
    mix_heur_final: float = -1.0            # heuristic seat share at the end (< 0 = constant)
    mix_sched_frac: float = 0.7             # ... reached after this fraction of the run
    fast_deal_k: int = 0                    # collection speed-ups with identical results:
    fast_dec_k: int = 0                     # tables dealt / analysed per step (0 = all)
    match_coef: float = 0.5                 # placement reward weight
    match_reward: str = "final"             # "final": placement at match end | "potential": each
                                            # hand gets the change of a soft expected placement
    match_sigma: float = 100.0              # potential: score-gap scale per sqrt(hands left)

    # big-finish curriculum: one seat per hand dealt close to an elden / elden+joker / tur /
    # double finish, with probability special_frac (0 = off)
    special_frac: float = 0.0
    special_weights: str = "0.3,0.3,0.25,0.15"   # routes: elden, elden+joker, tur, double
    special_dist: str = "0.45,0.35,0.2"          # P(distance d = 0, 1, 2 extra missing cards)
    special_p_learner: float = 0.5          # the special seat is the learner (else a random seat)
    special_p_hint: float = 0.5             # a missing card is placed where that seat draws it soon
    special_p_hint_free: float = 0.25       # tur: also the card that frees its joker

    # match-level self-play (all seats the policy)
    use_match: bool = False
    match_rounds: int = 11
    match_placement: bool = True            # placement reward

    # ppo
    use_gae: bool = True
    gae_lambda: float = 0.95
    lr: float = 3e-4
    anneal_lr: bool = True
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    ent_coef_final: float = 0.01            # linear anneal of the entropy bonus to this value
    epochs: int = 2
    num_minibatches: int = 16
    max_grad_norm: float = 0.5
    target_kl: float = 0.0                  # > 0: stop an update once KL > 1.5 x this
    logit_coef: float = 0.0                 # penalty on the variance of the legal logits
    tur_mc_return: bool = False             # declare-tur uses the Monte Carlo return, not GAE

    # imitation toward a hand-written "chase the big hand" rule (chase_rule.RULES)
    chase_rule: str = ""
    kick_coef: float = 0.0                  # imitation weight where the rule fires ...
    kick_coef_final: float = 0.0            # ... annealed linearly to this ...
    kick_iters: int = 0                     # ... over this many its (0 = whole run)
    kick_anchor: float = 0.0                # squared log-ratio penalty where the rule is silent

    # stop-or-hold decisions: fitted gain model, advantage hint and exploration floors
    stop_model: str = ""                    # JSON with the gain-model coefficients ("" = off)
    stop_hint: float = 0.0                  # advantage hint weight at a decision ...
    stop_hint_final: float = 0.0            # ... annealed linearly to this
    stop_floor_p: float = 0.0               # min P(hold) at decisions ...
    stop_floor_p_final: float = 0.0         # ... annealed linearly to this
    stop_floor_coef: float = 1.0            # weight of the floor's hinge log-barrier
    stop_floor_gmin: float = -15.0          # no floor where the model says holding loses more
    stop_anchor: float = 0.0                # squared log-ratio anchor on non-decision states
    stop_o_min: float = -1e9                # open-or-build counts as a decision only above this gain
    dbl_floor_p: float = 0.0                # min P(declare double) for a closed seat when nobody
    dbl_floor_p_final: float = 0.0          # else is double yet, annealed to the final value
    dbl_floor_coef: float = 0.1
    dbl_floor_pairs: int = 0                # > 0: only where the seat holds >= this many pairs
    take_floor_p: float = 0.0               # min P(take the discard) where the pickup is useful
    take_floor_p_final: float = 0.0
    take_floor_coef: float = 0.1

    # loop / io
    iterations: int = 300
    ckpt_every: int = 25
    eval_every: int = 25
    log_every: int = 0
    log_games: int = 256
    eval_games: int = 2048
    eval_steps: int = 900
    seed: int = 0
    run_name: str = "ppo_v2"
    ckpt_dir: str = ""                      # "" = JAX/checkpoints/<num_players>p
    warm_start: str = ""                    # checkpoint to initialise params from
    h2h_ref: str = ""                       # extra head-to-head eval against this checkpoint
    # continuing a finished run with a larger `iterations`: lr and entropy schedules restart here
    sched_start: int = 0
    lr_warmup_iters: int = 0                # lr 0 -> `lr` over this many its, then -> 0
    # one-time logit surgery when resuming from exactly `surgery_step`
    surgery_step: int = -1
    tur_bias_add: float = 0.0               # added to the declare-tur logit bias
    actor_freeze_iters: int = 0             # critic-only iterations after the surgery

    def to_dict(self) -> dict:
        return asdict(self)
