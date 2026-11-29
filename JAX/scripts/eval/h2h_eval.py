"""Head-to-head between checkpoints: policy A plays one (random) seat, policy B the other seats.

    python JAX/scripts/eval/h2h_eval.py REF.pkl CAND1.pkl [CAND2.pkl ...] [--batch N] [--reps N]

For each candidate prints A = candidate vs B = REF win rate (equal skill = 0.333), the mean
penalty of the candidate's seat, its points per lost hand, and the finish rate -- over
`reps` x `batch` games with fixed seeds, so every candidate meets the same deals.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.4")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import checkpoint, evaluate              # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
flag = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
batch, reps = flag("--batch", 2048), flag("--reps", 2)
args = [a for a in args if not a.isdigit()]
ref, cands = args[0], args[1:]
env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
h2h = evaluate.make_h2h(env, 900)
pref = checkpoint.load_params(ref)
print(f"head-to-head vs {os.path.basename(ref)}: {reps} x {batch} games each (equal skill = 0.333)")
for c in cands:
    pc = checkpoint.load_params(c)
    tot = {}
    for r in range(reps):
        m = {k: float(v) for k, v in h2h(pc, pref, jax.random.PRNGKey(500 + r), batch).items()}
        for k, v in m.items():
            tot[k] = tot.get(k, 0.0) + v / reps
    print(f"  {os.path.basename(c):32s} win {tot['win_rate']:.3f}  " +
          "  ".join(f"{k} {v:.3f}" for k, v in tot.items() if k != "win_rate"))
