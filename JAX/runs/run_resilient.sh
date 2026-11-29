#!/usr/bin/env bash
# Like run.sh, but if the trainer dies (for example a GPU out-of-memory error) it trims the
# metrics log back to the latest checkpoint and resumes from it (up to 10 restarts).
#   JAX/runs/run_resilient.sh RUN_NAME [--num_players 3|4] [any Config field as --field value]
set -u
cd "$(dirname "$0")/../.."   # repo root
name=$1; shift
players=3; prev=""
for a in "$@"; do [ "$prev" = "--num_players" ] && players=$a; prev=$a; done
dir="JAX/checkpoints/${players}p"
mkdir -p "$dir"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${MEMFRAC:-0.85}
py=${PYTHON:-python}
out="$dir/$name.out"
for attempt in $(seq 0 10); do
  ck=$(ls -1 "$dir/${name}"_step*.pkl 2>/dev/null | sort | tail -1)
  resume=()
  if [ -n "$ck" ]; then
    step=$(basename "$ck" .pkl | sed 's/.*_step0*//'); step=${step:-0}
    "$py" - "$dir/${name}_log.jsonl" "$step" <<'PY'
import json, os, sys
path, step = sys.argv[1], int(sys.argv[2])
if os.path.exists(path):
    keep = [l for l in open(path) if l.strip() and json.loads(l)["it"] < step]
    open(path, "w").writelines(keep)
PY
    resume=(--resume "$ck")
    echo "=== attempt $attempt: resuming from $ck ===" >> "$out"
  fi
  "$py" -u JAX/run_train.py --run_name "$name" "$@" "${resume[@]}" >> "$out" 2>&1
  code=$?
  if [ $code -eq 0 ]; then echo "=== finished ===" >> "$out"; exit 0; fi
  echo "=== trainer exited with $code; restarting in 15s ===" >> "$out"
  sleep 15
done
exit 1
