#!/usr/bin/env bash
# Start a training run in the foreground (Linux or WSL2 with a CUDA GPU).
#   JAX/runs/run.sh RUN_NAME [--num_players 3|4] [any Config field as --field value]
# Checkpoints, the metrics log and stdout go to JAX/checkpoints/<P>p/.
# PYTHON=path/to/python picks the interpreter.
set -u
cd "$(dirname "$0")/../.."   # repo root
name=$1; shift
players=3; prev=""
for a in "$@"; do [ "$prev" = "--num_players" ] && players=$a; prev=$a; done
dir="JAX/checkpoints/${players}p"
mkdir -p "$dir"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.85}
exec "${PYTHON:-python}" -u JAX/run_train.py --run_name "$name" "$@" > "$dir/$name.out" 2>&1
