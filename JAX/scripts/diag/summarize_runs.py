"""Text summary of training runs (what the dashboard shows).

    python JAX/scripts/diag/summarize_runs.py [3p/RUN ...]      # default: every run with a log
"""
import glob
import json
import os
import sys

CK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints")   # JAX/checkpoints


def load(name):
    with open(os.path.join(CK, f"{name}_log.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(v):
    return "  -  " if v is None else f"{100 * v:5.1f}"


def main():
    names = sys.argv[1:] or sorted(os.path.relpath(p, CK)[:-10].replace(os.sep, "/")
                                   for p in glob.glob(os.path.join(CK, "*p", "*_log.jsonl")))
    for name in names:
        recs = load(name)
        if not recs:
            continue
        last = recs[-1]
        print(f"\n== {name}: iteration {last['it']} | {last['time_s']} s/it | ent {last.get('ent', 0):.2f} "
              f"kl {last.get('kl', 0):.3f} | shape {last['shape_mult']}")
        print("   it   gN%   gD%  rnd%  init%  | fin: norm elden jokr  tur stock | dbl% open% caught% dealin%")
        for r in recs:
            if "eval_vs_gnormal" not in r:
                continue
            s = r.get("style", {})
            f, ro = s.get("finish", {}), s.get("route", {})
            print(f"  {r['it']:4d} {pct(r['eval_vs_gnormal']['win_rate'])} {pct(r['eval_vs_gdouble']['win_rate'])}"
                  f" {pct(r['eval_vs_random']['win_rate'])}  {pct(r['vs_init']['win_rate'])} |"
                  f" {pct(f.get('normal'))} {pct(f.get('elden'))} {pct(f.get('elden_joker'))} {pct(f.get('tur'))}"
                  f" {pct(f.get('stock_out'))} | {pct(ro.get('double'))} {pct(ro.get('opened'))}"
                  f"  {pct(ro.get('caught_closed'))}  {pct(ro.get('dealin'))}")


if __name__ == "__main__":
    main()
