"""Full 11-hand matches (the real objective): candidate in one seat vs copies of an opponent
in the other seats (NUM_PLAYERS=4 in the environment: 4-player tables, default 3).

    python JAX/scripts/eval/match_eval.py CAND.pkl [CAND2.pkl ...] [--opp REF.pkl | --heur]
                                           [--batch N] [--reps N] [--steps N]

`--opp REF.pkl`: the other seats play that checkpoint (equal strength = 1/P match wins);
`--heur`: one row per heuristic (greedy-normal, greedy-double, ...). Fixed seeds per rep, so every
candidate meets the same deals.
"""
import os
import sys

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import jax                                                     # noqa: E402

from ellibir_jax.env import EllibirEnv                          # noqa: E402
from ellibir_jax.train import checkpoint, evaluate, baselines   # noqa: E402

argv = sys.argv[1:]
flag = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
batch, reps, steps = int(flag("--batch", 2048)), int(flag("--reps", 2)), int(flag("--steps", 1600))
skip = {argv.index(k) + 1 for k in ("--opp", "--batch", "--reps", "--steps") if k in argv}
cands = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
env = EllibirEnv(int(os.environ.get("NUM_PLAYERS", "3")))
opp = flag("--opp", None)
if "--heur" in argv:
    opps = [(n, None, evaluate.make_match_eval(env, steps, opponent=n)) for n in baselines.HEURISTICS]
else:
    opps = [(os.path.basename(opp), checkpoint.load_params(opp), evaluate.make_match_eval(env, steps))]
print(f"11-hand matches, {env.P} players, {reps} x {batch} per row (equal strength: match_win {1 / env.P:.3f}, placement 0)")
for c in cands:
    pc = checkpoint.load_params(c)
    for oname, po, fn in opps:
        tot = {}
        for r in range(reps):
            m = {k: float(v) for k, v in fn(pc, po if po is not None else pc, jax.random.PRNGKey(900 + r), batch).items()}
            for k, v in m.items():
                tot[k] = tot.get(k, 0.0) + v / reps
        print(f"  {os.path.basename(c):28s} vs {oname:24s} match_win {tot['match_win']:.3f}  "
              f"placement {tot['placement']:+.3f}  total {tot['total']:6.1f}  opp {tot['opp_total']:6.1f}  "
              f"done {tot['completed_frac']:.3f}", flush=True)
