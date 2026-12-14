"""
python more_models.py
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageOps
from vals import EPS_MAX, ITERS, MAX_LINEAR_REFS, FILENAMES_PATH


device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


# ----------------------------------------------------------------- models
def load_model(name):
    """Returns embed(x): x in [0,1], shape (B,3,224,224) -> L2-normalized (B,D)."""
    if name == "vit":
        m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads = nn.Identity()  # output = CLS token after final norm
        m = m.to(device).eval()
        raw = m
    elif name == "dino":
        m  = torch.hub.load("facebookresearch/dinov3", "dinov3_vits14").to(device).eval()
        raw = m
    else:
        raise ValueError(name)
    for p in m.parameters():
        p.requires_grad_(False)
    return lambda x: F.normalize(raw((x - MEAN) / STD), dim=1)


def img_to_tensor(path, size=224):
    img = Image.open(path).convert("RGBA").convert("RGB")
    w, h = img.size
    img = ImageOps.expand(img, ((max(w, h) - w) // 2, (max(w, h) - h) // 2,
                                (max(w, h) - w) // 2, (max(w, h) - h) // 2), fill=(255, 255, 255))
    return T.ToTensor()(img.resize((size, size))).unsqueeze(0)


@torch.no_grad()
def embed_all(paths, embed, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.cat([img_to_tensor(p) for p in paths[i:i + bs]]).to(device)
        out.append(embed(x))
    return torch.cat(out)


# ----------------------------------------------------------- the estimator
def linear_estimates(x0, bank, clean_sims, embed, thr):
    sims = clean_sims.squeeze(0)
    idx = (sims > thr).nonzero().reshape(-1)
    idx = idx[sims[idx].argsort(descending=True)][:MAX_LINEAR_REFS]
    per_ref, top_l1 = [], None
    for rank, i in enumerate(idx.tolist()):
        x = x0.clone().requires_grad_(True)
        sim = (embed(x) @ bank[i]).squeeze()
        sim.backward()
        g = x.grad.abs().sum().item()
        per_ref.append((sim.item() - thr) / g)
        if rank == 0:
            top_l1 = g
    return per_ref[0], max(per_ref), top_l1


# --------------------------------------------------------- ground truth PGD
def pgd_single(x0, bank, eps, embed, thr, random_start=False):
    alpha = 2.5 * eps / ITERS
    if random_start:
        delta = torch.clamp(x0 + (torch.rand_like(x0) * 2 - 1) * eps, 0, 1) - x0
    else:
        delta = torch.zeros_like(x0)
    delta.requires_grad_(True)
    for t in range(ITERS):
        x_adv = torch.clamp(x0 + delta, 0, 1)
        sims = embed(x_adv) @ bank.T
        if sims.max().item() < thr:
            return True, t, (x_adv - x0).abs().max().item()
        F.relu(sims - thr).sum().backward()      # only refs still above thr
        with torch.no_grad():
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.grad.zero_()
    with torch.no_grad():
        x_adv = torch.clamp(x0 + delta, 0, 1)
        ok = (embed(x_adv) @ bank.T).max().item() < thr
        return ok, ITERS, (x_adv - x0).abs().max().item()


def try_eps(x0, bank, eps, restarts, embed, thr):
    for _ in range(restarts):
        ok, _, linf = pgd_single(x0, bank, eps, embed, thr)
        if ok:
            return linf
    return None


def min_eps_search(x0, bank, embed, thr, restarts, steps, lo=1e-5):
    hi = try_eps(x0, bank, EPS_MAX, restarts, embed, thr)
    if hi is None:
        return None
    for _ in range(steps):
        mid = (lo * hi) ** 0.5
        r = try_eps(x0, bank, mid, restarts, embed, thr)
        if r is not None:
            hi = min(hi, r)
        else:
            lo = mid
    return hi


# ------------------------------------------------------------ data per model
FIELDS = ["path", "brand", "clean_sim", "margin", "eps_linear",
          "eps_linear_multi", "grad_l1", "min_eps", "censored"]


def run(name, args, paths, brands):
    out = args.out_csv
    embed = load_model(name)
    bank_all = embed_all(paths, embed)  # (N, D), normalized
    print(f"[{name}] embedded {len(paths)} reference logos, dim={bank_all.shape[1]}")

    # Threshold: other models have different similarity scales, so calibrate it
    # as a high quantile of different-brand similarities (~ a false-match rate).
    sims = (bank_all @ bank_all.T).cpu().numpy()
    ids = np.unique(brands, return_inverse=True)[1]
    thr = args.threshold if args.threshold is not None else \
        float(np.quantile(sims[ids[:, None] != ids[None, :]], args.thr_quantile))
    np.fill_diagonal(sims, -np.inf)
    top1 = sims.argmax(1)
    top1_sim = sims[np.arange(len(sims)), top1]
    ok = [i for i in range(len(paths)) if ids[top1[i]] == ids[i] and thr < top1_sim[i] < 0.995]
    random.Random(args.seed).shuffle(ok)
    queries = ok[:args.n]
    print(f"[{name}] threshold={thr:.4f}  eligible queries={len(ok)}  using {len(queries)}")

    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {r["path"] for r in csv.DictReader(f)}
    else:
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    for k, i in enumerate(queries):
        if paths[i] in done:
            continue
        bank = torch.cat([bank_all[:i], bank_all[i + 1:]])  # leave-one-out
        x0 = img_to_tensor(paths[i]).to(device)
        with torch.no_grad():
            clean_sims = embed(x0) @ bank.T
        clean_sim = clean_sims.max().item()
        e_lin, e_multi, g_l1 = linear_estimates(x0, bank, clean_sims, embed, thr)
        hi = min_eps_search(x0, bank, embed, thr, args.restarts, args.steps)
        row = {"path": paths[i], "brand": brands[i], "clean_sim": f"{clean_sim:.4f}",
               "margin": f"{clean_sim - thr:.4f}", "eps_linear": f"{e_lin:.6f}",
               "eps_linear_multi": f"{e_multi:.6f}", "grad_l1": f"{g_l1:.6f}",
               "min_eps": "" if hi is None else f"{hi:.6f}", "censored": int(hi is None)}
        with open(out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        print(f"[{name}] [{k + 1}/{len(queries)}] {paths[i]}  "
              f"lin*255={e_lin * 255:.2f}  min_eps*255={'censored' if hi is None else f'{hi * 255:.2f}'}")
    return out


# ---------------------------------------------------------------- statistics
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
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def partial_spearman(a, b, control):
    ra, rb, rc = ranks(a), ranks(b), ranks(control)
    A = np.column_stack([np.ones_like(rc), rc])
    res_a = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    res_b = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    denom = np.linalg.norm(res_a) * np.linalg.norm(res_b)
    return float(res_a @ res_b / denom) if denom > 0 else float("nan")


def bootstrap_ci(fn, arrays, n_boot, seed=57):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vit", "dino"], choices=["vit", "dino"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="cosine threshold; default = calibrated per model")
    ap.add_argument("--thr_quantile", type=float, default=0.9999,
                    help="quantile of different-brand similarities used as threshold")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out_csv", default="min_eps_vit.csv")
    ap.add_argument("--analyze_only", action="store_true", help="skip attacks, reuse existing CSVs")
    args = ap.parse_args()
    print("device:", device)

    with open(FILENAMES_PATH) as f:
        paths = [line.strip() for line in f]
    brands = [os.path.basename(os.path.dirname(p)) for p in paths]

    for name in args.models:
        csv_path = args.in_csv if args.analyze_only else run(name, args, paths, brands)
        
