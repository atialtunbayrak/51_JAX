#!/usr/bin/env bash
# 4-player recipe: a new agent from scratch, trained on 11-hand matches.
#   JAX/runs/4p/train.sh [ITERATIONS=1500] [extra Config flags; they override the ones below]
# Seats: the learning policy 40%, snapshots of this run 30%, heuristic bots 30% fading to 10%
# over the first 70% of the run; 10% of matches seat every opponent at random.
# Compared with 3 players it adds two exploration floors: taking a useful discard, and going
# double only with at least 4 pairs (at 4 players a double without pairs loses heavily).
# Add an outside 4-player agent to the pool by appending, for example:
#   --frozen_opponent path/to/agent.pkl --mix_p_frozen 0.2 --mix_p_snap 0.1
# RUN_NAME=... changes the run name (default 4p_main).
set -u
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then iters=$1; shift; else iters=1500; fi
cd "$(dirname "$0")/../../.."   # repo root
name=${RUN_NAME:-4p_main}
C=JAX/checkpoints/4p
ref=()
[ -f "$C/${name}_step000300.pkl" ] && ref=(--h2h_ref "$C/${name}_step000300.pkl")
exec JAX/runs/run_resilient.sh "$name" --num_players 4 \
  --hidden 1280 1280 1280 1280 1280 1280 --critic_hidden 960 960 960 960 --score_dim 320 \
  --use_mixed_match true --use_mixed false --use_curriculum false --mix_p_self 0.4 \
  --mix_p_frozen 0.0 --mix_p_snap 0.3 --snap_every 50 --snap_keep 8 --snap_seed_from 400 \
  --mix_heur_weights 1,2,0.25,0.25,1.5 --mix_heur_final 0.1 --mix_sched_frac 0.7 \
  --mix_rand_table 0.1 --fast_deal_k 64 --fast_dec_k 64 \
  --match_rounds 11 --match_coef 1.0 --match_reward potential --match_sigma 100 \
  --special_frac 0.25 --special_weights 0.2,0.15,0.2,0.1,0.35 --special_dist 0.3,0.15,0.15,0.15,0.15,0.1 \
  --special_p_learner 0.5 --special_p_hint 0.0 --special_p_hint_free 0.0 \
  --elden_bonus 0.25 --elden_joker_bonus 0.6 --tur_bonus 2.0 --double_elden_bonus 0.4 \
  --unopened_finish_pen 30.0 --tur_mc_return true --dumb_double_pen 0.4 \
  --stop_model JAX/runs/4p/stop_model.json --stop_hint 0.3 --stop_hint_final 0.0 \
  --stop_floor_p 0.02 --stop_floor_p_final 0.0 --stop_floor_coef 0.02 --stop_floor_gmin 10 \
  --dbl_floor_p 0.1 --dbl_floor_p_final 0.0 --dbl_floor_coef 0.1 --dbl_floor_pairs 4 \
  --take_floor_p 0.2 --take_floor_p_final 0.0 --take_floor_coef 0.1 \
  --stop_anchor 0.0 --stop_o_min 30 --target_kl 0.03 \
  "${ref[@]}" \
  --iterations "$iters" --batch 512 --num_steps 512 --num_minibatches 32 \
  --lr 0.00025 --lr_warmup_iters 10 --ent_coef 0.015 --ent_coef_final 0.003 \
  --shaping_initial 1.0 --shaping_anneal_start 0.5 --shaping_final 0.0 \
  --eval_every 25 --eval_games 1024 --log_every 50 --log_games 64 --ckpt_every 25 "$@"
