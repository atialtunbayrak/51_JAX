"""Summarize a training log: self-play + double diagnostics + seat-randomized eval trends."""
import json
import sys

if len(sys.argv) < 2:
    sys.exit("usage: python JAX/scripts/diag/analyze_log.py JAX/checkpoints/3p/RUN_log.jsonl")
path = sys.argv[1]
rows = [json.loads(l) for l in open(path)]
hdr = (f"{'it':>5} {'diff':>5} {'valid':>5} {'spfin':>6} {'declk':>6} {'popnk':>6} {'ent':>5} "
       f"|  vinit vrand  vgN  vgD vprev")
print(hdr)
for r in rows:
    if r["it"] % 100 == 0 or r["it"] == rows[-1]["it"]:
        e = r.get("vs_init", {}); rr = r.get("eval_vs_random", {}); vp = r.get("vs_prev", {})
        gn = r.get("eval_vs_gnormal", {}); gd = r.get("eval_vs_gdouble", {})
        ev = (f"  {e.get('win_rate', 0):.2f}  {rr.get('win_rate', 0):.2f}"
              f"  {gn.get('win_rate', 0):.2f} {gd.get('win_rate', 0):.2f}  {vp.get('win_rate', 0):.2f}"
              f"  cf {rr.get('completed_frac', 0):.2f}") if e else ""
        print(f"{r['it']:5d} {r['diff']:5.2f} {r['valid']:5.2f} {r['sp_finish']:6.3f} "
              f"{r['sp_decl_k']:6.2f} {r.get('sp_play_k', r.get('sp_popen_k', 0.0)):6.2f} {r['ent']:5.2f} |{ev}")
# peak declare/popen and where finishing peaked
pk_decl = max(rows, key=lambda r: r["sp_decl_k"])
pk_fin = max(rows, key=lambda r: r["sp_finish"])
print(f"\npeak sp_decl_k {pk_decl['sp_decl_k']:.1f} @ it{pk_decl['it']} (diff {pk_decl['diff']:.2f})"
      f" | peak sp_finish {pk_fin['sp_finish']:.3f} @ it{pk_fin['it']}")
print(f"final sp_decl_k {rows[-1]['sp_decl_k']:.2f}  sp_popen_k {rows[-1].get('sp_play_k', rows[-1].get('sp_popen_k', 0.0)):.2f}")
