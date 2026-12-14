"""
Usage:  pixi run python analyze.py [min_eps_results_v5.csv]
"""

import csv
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "min_eps_results_v5.csv"
rng = np.random.default_rng(0)


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def ranks(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    # average ranks for ties
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, r)
    return (sums / counts)[inv]


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def partial_spearman(a, b, control):
    """Spearman(a, b) after linearly removing the (rank of) control from both."""
    ra, rb, rc = ranks(a), ranks(b), ranks(control)
    A = np.column_stack([np.ones_like(rc), rc])
    res_a = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    res_b = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    denom = np.linalg.norm(res_a) * np.linalg.norm(res_b)
    return float(res_a @ res_b / denom) if denom > 0 else float("nan")


def bootstrap_ci(fn, arrays, n_boot=2000):
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))


def report(name, fn, arrays):
    est = fn(*arrays)
    lo, hi = bootstrap_ci(fn, arrays)
    print(f"{name:<52s} {est:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")


rows = load(path)
unc = [r for r in rows if r["censored"] == "0"]
print(f"\nFile: {path}")
print(f"{len(rows)} logos total, {len(rows) - len(unc)} censored (survive 16/255), {len(unc)} usable\n")
if len(unc) < 10:
    print("Fewer than 10 usable logos: correlations below are not meaningful yet.\n")

m = np.array([float(r["min_eps"]) for r in unc])
el = np.array([float(r["eps_linear"]) for r in unc])
em = np.array([float(r["eps_linear_multi"]) for r in unc])
mg = np.array([float(r["margin"]) for r in unc])
gl = np.array([float(r["grad_l1"]) for r in unc])

print(f"min_eps (x255): min={m.min()*255:.2f}  median={np.median(m)*255:.2f}  max={m.max()*255:.2f}")

report("Spearman(eps_linear,        min_eps)", spearman, (el, m))
report("Spearman(eps_linear_multi,  min_eps)", spearman, (em, m))
report("Spearman(margin,            min_eps)", spearman, (mg, m))
report("Spearman(-grad_l1,          min_eps)", spearman, (-gl, m))

print("(partial Spearman: correlation with min_eps after removing margin's rank effect)")
report("partial(eps_linear_multi, min_eps | margin)", lambda a, b, c: partial_spearman(a, b, c), (em, m, mg))
report("partial(-grad_l1,         min_eps | margin)", lambda a, b, c: partial_spearman(a, b, c), (-gl, m, mg))
report("partial(margin,           min_eps | -grad_l1)", lambda a, b, c: partial_spearman(a, b, c), (mg, m, -gl))

ratio = m / np.maximum(em, 1e-9)
print(f"\nmin_eps / eps_linear_multi: median={np.median(ratio):.2f}  "
      f"IQR=[{np.percentile(ratio, 25):.2f}, {np.percentile(ratio, 75):.2f}]  "
      f"(1.0 = first-order estimate calibrated)")
print(f"correlation of ratio with eps_linear_multi (does calibration change with difficulty?): "
      f"{spearman(ratio, em):+.3f}")

