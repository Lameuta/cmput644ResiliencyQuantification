
import argparse
import csv
import os

import numpy as np
import torch

from estimate import img_to_tensor, norm_embed, device   # runs estimate.py's module-level setup only
from phishintention.modules.logo_matching import ocr_model_config, siamese_model_config
from vals import THRESHOLD, LOGO_FEATS_PATH, FILENAMES_PATH

MIN_EPS_CSV = "min_eps_results_v5.csv"
N_BINS = 24
SIZE = 224

# ------------------------------------------------------------ frequency grid
_f = np.fft.fftfreq(SIZE)                                    # cycles/pixel, [-0.5, 0.5)
RADIUS = np.sqrt(_f[:, None] ** 2 + _f[None, :] ** 2)        # (H, W), 0 .. ~0.707
NONDC = RADIUS > 0
BIN_EDGES = np.linspace(0, 0.5, N_BINS + 1)
BIN_IDX = np.clip(np.digitize(RADIUS, BIN_EDGES) - 1, 0, N_BINS - 1)  # corners (r>0.5) -> last bin


def spectrum_stats(arr, bands):
    """arr: (C,H,W) numpy. Returns dict of band fractions, centroid, radial profile."""
    arr = arr - arr.mean(axis=(1, 2), keepdims=True) * 0   # keep as is; DC handled by mask below
    P = (np.abs(np.fft.fft2(arr, axes=(1, 2))) ** 2).sum(0)  # (H, W)
    total = P[NONDC].sum() + 1e-30
    lo_edge, hi_edge = bands
    out = {
        "dc_frac": P[~NONDC].sum() / (P.sum() + 1e-30),
        "low": P[NONDC & (RADIUS < lo_edge)].sum() / total,
        "mid": P[(RADIUS >= lo_edge) & (RADIUS < hi_edge)].sum() / total,
        "high": P[RADIUS >= hi_edge].sum() / total,
    }
    prof = np.bincount(BIN_IDX[NONDC], weights=P[NONDC], minlength=N_BINS) / total
    return out, prof


# ------------------------------------------------------------------- stats
def ranks(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, r)
    return (sums / counts)[inv]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1]) if len(a) >= 3 else float("nan")


def partial_spearman(a, b, c):
    ra, rb, rc = ranks(a), ranks(b), ranks(c)
    A = np.column_stack([np.ones_like(rc), rc])
    res_a = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    res_b = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    d = np.linalg.norm(res_a) * np.linalg.norm(res_b)
    return float(res_a @ res_b / d) if d > 0 else float("nan")


def bootstrap_ci(fn, arrays, n_boot=2000, seed=57):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = [fn(*[a[i] for a in arrays]) for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    vals = [v for v in vals if not np.isnan(v)]
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"),) * 2


def report(name, fn, arrays):
    est = fn(*arrays)
    lo, hi = bootstrap_ci(fn, arrays)
    print(f"{name:<52s} {est:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")


# --------------------------------------------------------------- extraction
def prefix_fields():
    base = ["path", "brand", "min_eps", "eps_linear_multi", "margin", "grad_l1", "clean_sim"]
    stats = [f"{p}_{k}" for p in ("g", "x") for k in ("dc_frac", "low", "mid", "high")]
    prof = [f"g_prof_{i}" for i in range(N_BINS)]
    return base + stats + prof


def extract(args):
    ocr_model = ocr_model_config("models/ocr_pretrained.pth.tar")
    siamese_model = siamese_model_config(num_classes=277, weights_path="models/ocr_siamese.pth.tar")
    ocr_model.eval(); siamese_model.eval()
    for m in (ocr_model, siamese_model):
        for p in m.parameters():
            p.requires_grad_(False)

    feats = np.load(LOGO_FEATS_PATH)
    feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    BANK = torch.from_numpy(feats).float().to(device)
    with open(FILENAMES_PATH) as f:
        filenames = [l.strip() for l in f]
    brands = [os.path.basename(os.path.dirname(p)) for p in filenames]
    path_to_idx = {p: i for i, p in enumerate(filenames)}

    with open(MIN_EPS_CSV) as f:
        prior = {r["path"]: r for r in csv.DictReader(f) if r["censored"] == "0"}
    fields = prefix_fields()
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {r["path"] for r in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()
    targets = [p for p in prior if p not in done][:args.n]
    

    for k, path in enumerate(targets):
        pr = prior[path]
        i = path_to_idx[path]
        bank = torch.cat([BANK[:i], BANK[i + 1:]])                 # same leave-one-out as v5
        x0 = img_to_tensor(path).to(device)
        with torch.no_grad():
            top = (norm_embed(x0, siamese_model, ocr_model) @ bank.T).argmax().item()
        x = x0.clone().requires_grad_(True)
        sim = (norm_embed(x, siamese_model, ocr_model) @ bank[top]).squeeze()
        sim.backward()
        g = x.grad[0].detach().cpu().numpy()                       # (3, H, W)
        xi = x0[0].detach().cpu().numpy()

        gs, prof = spectrum_stats(g, args.bands)
        xs, _ = spectrum_stats(xi, args.bands)
        row = {"path": path, "brand": brands[i], "min_eps": pr["min_eps"],
               "eps_linear_multi": pr["eps_linear_multi"], "margin": pr["margin"],
               "grad_l1": pr["grad_l1"], "clean_sim": f"{sim.item():.6f}"}
        for p, s in (("g", gs), ("x", xs)):
            for key, v in s.items():
                row[f"{p}_{key}"] = f"{v:.8f}"
        for j, v in enumerate(prof):
            row[f"g_prof_{j}"] = f"{v:.8e}"
        with open(args.out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        print(f"[{k+1}/{len(targets)}] {path}  g: low={gs['low']:.3f} mid={gs['mid']:.3f} "
              f"high={gs['high']:.3f}  "
              f"min_eps*255={float(pr['min_eps'])*255:.2f}")


# ----------------------------------------------------------------- analysis
def analyze(path, bands):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in rows])
    n = len(rows)
    if n < 10:
        print("too few rows"); return

    m = col("min_eps")
    lo, hi = bands
    print(f"\nn={n}   bands (cycles/pixel): low < {lo}, mid {lo}-{hi}, high >= {hi}   (Nyquist = 0.5)")
    print(f"Gradient energy share:   low={np.median(col('g_low')):.3f}  mid={np.median(col('g_mid')):.3f}  "
          f"high={np.median(col('g_high')):.3f}  (medians)\n")

    feats = [("g_low", col("g_low")),
             ("g_mid", col("g_mid")),
             ("g_high", col("g_high"))]

    print("--- Spearman with min_eps (positive = more of it -> harder to attack) ---")
    for name, v in feats:
        report(name, spearman, (v, m))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="freq_results.csv")
    ap.add_argument("--bands", type=float, nargs=2, default=[0.05, 0.2],
                    metavar=("LOW_MID", "MID_HIGH"), help="band edges in cycles/pixel")
    ap.add_argument("--analyze_only", action="store_true")
    args = ap.parse_args()
    if not args.analyze_only:
        extract(args)
    analyze(args.out, args.bands)