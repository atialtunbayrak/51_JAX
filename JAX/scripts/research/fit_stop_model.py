"""Fit the stop-or-hold gain model from stop_solver.py samples.

    python JAX/scripts/research/fit_stop_model.py OUT.json SAMPLES.npz [...]

For each decision type (O, G, T) and hold policy: a cross-validated ridge regression of the
paired gain (score when holding minus score when stopping) on public features. Prints fit
quality and calibration tables and writes {"coef", "feats", ...} to OUT.json.
"""
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # JAX/

import numpy as np                                             # noqa: E402

from ellibir_jax.train import stopping                          # noqa: E402

TYPES = {1: "O open-or-build", 2: "G x2-or-hold-for-x4", 3: "T x4-or-tur"}


def load(paths):
    parts = [dict(np.load(p, allow_pickle=True)) for p in paths]
    keys = ("trig", "done", "ttype", "feat", "dq")
    d = {k: np.concatenate([p[k] for p in parts], axis=1 if k == "dq" else 0) for k in keys}
    d["src"] = np.concatenate([np.full(len(p["trig"]), i) for i, p in enumerate(parts)])
    return d


def ridge(X, y, lam):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-6
    Z = np.concatenate([np.ones((len(X), 1)), (X[:, 1:] - mu) / sd], 1)
    A = Z.T @ Z + lam * np.diag([0.0] + [1.0] * (Z.shape[1] - 1))
    w = np.linalg.solve(A, Z.T @ y)
    # back to raw phi space (phi[:, 0] is the constant 1)
    raw = np.zeros(X.shape[1])
    raw[1:] = w[1:] / sd
    raw[0] = w[0] - (w[1:] * mu / sd).sum()
    return raw


def cv_fit(X, y, lams=(1.0, 10.0, 100.0, 1000.0), k=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(y))
    best = None
    for lam in lams:
        pred = np.zeros_like(y)
        for f in range(k):
            tr, te = fold != f, fold == f
            pred[te] = X[te] @ ridge(X[tr], y[tr], lam)
        r2 = 1 - ((y - pred) ** 2).mean() / y.var()
        if best is None or r2 > best[0]:
            best = (r2, lam, pred)
    r2, lam, pred = best
    return ridge(X, y, lam), r2, lam, pred


def calib(pred, y, nb=10):
    q = np.quantile(pred, np.linspace(0, 1, nb + 1))
    rows = []
    for i in range(nb):
        m = (pred >= q[i]) & (pred <= q[i + 1] if i == nb - 1 else pred < q[i + 1])
        if m.sum():
            rows.append((pred[m].mean(), y[m].mean(), y[m].std() / np.sqrt(m.sum()), m.sum()))
    return rows


def table(f, y, rows, cols, rname, cname):
    out = [f"    {rname:>14s} \\ {cname}: " + "  ".join(f"{c[0]:>14s}" for c in cols)]
    for rl, rm in rows:
        cells = []
        for cl, cm in cols:
            m = rm(f) & cm(f)
            cells.append(f"{y[m].mean():+6.1f} ({m.sum():5d})" if m.sum() >= 30 else f"{'-':>14s}")
        out.append(f"    {rl:>14s}   " + "  ".join(f"{c:>14s}" for c in cells))
    return "\n".join(out)


if __name__ == "__main__":
    out, paths = sys.argv[1], sys.argv[2:]
    d = load(paths)
    import jax.numpy as jnp
    V = d["dq"].shape[0]
    coef = np.zeros((V, 4, stopping.NPHI))
    report = {}
    F = {n: i for i, n in enumerate(stopping.FEATS)}
    for t, name in TYPES.items():
        m = d["trig"] & d["done"] & (d["ttype"] == t) & np.isfinite(d["dq"]).all(0)
        n = int(m.sum())
        print(f"\n== {name}: {n} decisions")
        if n < 200:
            print("   too few samples; gain = 0 for this type")
            continue
        f = d["feat"][m]
        X = np.asarray(stopping.phi(jnp.asarray(f)))
        for v in range(V):
            y = d["dq"][v][m]
            w, r2, lam, pred = cv_fit(X, y)
            coef[v, t] = w
            print(f"   hold policy v{v}: mean gain {y.mean():+6.2f} +- {y.std() / np.sqrt(n):4.2f} | "
                  f"held-out R2 {r2:.3f} (ridge {lam:g}) | share predicted > 0: {(pred > 0).mean():.3f}")
            print("     calibration (predicted -> observed +- se, n):  " + "  ".join(
                f"{p:+.0f}->{o:+.0f}+-{s:.0f}" for p, o, s, c in calib(pred, y)))
            report[f"{name} v{v}"] = dict(n=n, mean=float(y.mean()), r2=float(r2), lam=lam)
        g = np.max(np.stack([X @ coef[v, t] for v in range(V)]), 0)
        best_y = np.stack([d["dq"][v][m] for v in range(V)])[np.argmax(np.stack([X @ coef[v, t] for v in range(V)]), 0), np.arange(n)]
        print(f"   model gain = max over hold policies: share > 0 {(g > 0).mean():.3f}; where > 0 the "
              f"chosen policy's observed gain is {best_y[g > 0].mean() if (g > 0).any() else float('nan'):+.2f}, "
              f"where <= 0 {best_y[g <= 0].mean() if (g <= 0).any() else float('nan'):+.2f}")
        y0 = d["dq"][0][m]
        stock = lambda lo, hi: (lambda ff: (ff[:, F['stock']] >= lo) & (ff[:, F['stock']] < hi))
        scols = [("stock 50+", stock(50, 99)), ("40-49", stock(40, 50)), ("30-39", stock(30, 40)),
                 ("20-29", stock(20, 30)), ("<20", stock(0, 20))]
        if t == 1:
            rows = [(f"{lab}", (lambda lo, hi: (lambda ff: (ff[:, F['dist']] >= lo) & (ff[:, F['dist']] <= hi)))(lo, hi))
                    for lab, lo, hi in (("<=2 short", 0, 2), ("3 short", 3, 3), ("4 short", 4, 4),
                                        ("5 short", 5, 5), ("6-7 short", 6, 7), ("8+ short", 8, 99))]
            for oo, lab in ((0, "nobody opened"), (1, "someone opened")):
                sel = (f[:, F["opp_open"]] == 0) if oo == 0 else (f[:, F["opp_open"]] >= 1)
                print(f"   observed gain of holding (v0), {lab}, by cards short of elden x stock:")
                print(table(f[sel], y0[sel], rows, scols, "hand", "stock"))
            sel = f[:, F["opp_open"]] == 0
            jr = [("no joker", lambda ff: ff[:, F['jokers']] == 0), ("joker", lambda ff: ff[:, F['jokers']] >= 1)]
            print("   observed gain (v0), nobody opened, joker held x stock:")
            print(table(f[sel], y0[sel], jr, scols, "joker", "stock"))
        else:
            key = "up_outs" if t == 2 else "tur_outs"
            rows = [(f"{lab}", (lambda lo, hi: (lambda ff: (ff[:, F[key]] >= lo) & (ff[:, F[key]] <= hi)))(lo, hi))
                    for lab, lo, hi in (("1-2 outs", 1, 2), ("3-4 outs", 3, 4), ("5+ outs", 5, 99))]
            for v in range(V if t == 2 else 1):
                print(f"   observed gain of holding (v{v}) by live upgrade cards x stock:")
                print(table(f, d["dq"][v][m], rows, scols, "outs", "stock"))
    json.dump({"coef": coef.tolist(), "feats": list(stopping.FEATS), "nphi": stopping.NPHI,
               "report": report, "sources": paths}, open(out, "w"), indent=1)
    print(f"\nsaved {out}  (coef shape {coef.shape})")
