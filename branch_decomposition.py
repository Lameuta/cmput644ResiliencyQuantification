import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import torchvision.transforms as T
import warnings
warnings.filterwarnings("ignore")
from phishintention.modules.logo_matching import (
    ocr_model_config,
    siamese_model_config,
    DataInfo,
)

from vals import THRESHOLD, OCR_INPUT_SIZE, EPS_MAX, ITERS
MIN_EPS_CSV = "min_eps_results_v5.csv"
LOGO_FEATS_PATH = "LOGO_FEATS.npy"
FILENAMES_PATH = "reference_image_paths.txt"
OUT_CSV = "branch_decomposition_resultsv2.csv"

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("device:", device)


ocr_model = ocr_model_config("models/ocr_pretrained.pth.tar")
siamese_model = siamese_model_config(num_classes=277, weights_path="models/ocr_siamese.pth.tar")
ocr_model.eval()
siamese_model.eval()
for _m in (ocr_model, siamese_model):
    for _p in _m.parameters():
        _p.requires_grad_(False)


logo_feats = np.load(LOGO_FEATS_PATH)
with open(FILENAMES_PATH) as f:
    filenames = [line.strip() for line in f]
assert logo_feats.shape[0] == len(filenames)

logo_feats_n = logo_feats / (np.linalg.norm(logo_feats, axis=1, keepdims=True) + 1e-8)
BANK = torch.from_numpy(logo_feats_n).float().to(device)
brands = [os.path.basename(os.path.dirname(p)) for p in filenames]
path_to_idx = {p: i for i, p in enumerate(filenames)}
print(f"Loaded {len(filenames)} reference embeddings")

def img_to_tensor(path, size=224):
    img = Image.open(path).convert("RGBA").convert("RGB")
    img = ImageOps.expand(img, ((max(img.size) - img.size[0]) // 2, (max(img.size) - img.size[1]) // 2, (max(img.size) - img.size[0]) // 2, (max(img.size) - img.size[1]) // 2), fill=(255, 255, 255)) 
    img = img.resize((size, size))
    return T.ToTensor()(img).unsqueeze(0)

def norm_vec(x, mean = 0.5, std=0.5):
    return (x - mean) / std


OCR_INPUT_SIZE = (32, 100)

dataset_info = DataInfo('ALLCASES_SYMBOLS')
REC_TARGETS = torch.IntTensor(1, 100).fill_(1)
REC_TARGETS[:, 100 - 1] = dataset_info.char2id[dataset_info.EOS]
REC_TARGETS = REC_TARGETS.to(device)
REC_LENGTHS = [100]

def compute_ocr_emb(x):
    ocr_in = norm_vec(F.interpolate(x, size=OCR_INPUT_SIZE, mode='bilinear', align_corners=True))
    with torch.backends.cudnn.flags(enabled=False):
        features, _ = ocr_model.features({
            'images': ocr_in, 'rec_targets': REC_TARGETS, 'rec_lengths': REC_LENGTHS})
    return torch.mean(features, dim=1)

def embed_normalized(x, ocr_emb):
    return F.normalize(siamese_model.features(norm_vec(x), ocr_emb), dim=1)

def _grad(x0, target_row, detach_vis=False, detach_ocr=False):
    x = x0.clone().requires_grad_(True)
    ocr = compute_ocr_emb(x)
    if detach_ocr:
        ocr = ocr.detach()
    xin = norm_vec(x)
    if detach_vis:
        xin = xin.detach()
    emb = F.normalize(siamese_model.features(xin, ocr), dim=1)
    sim = emb.squeeze() @ target_row
    sim.backward()
    return sim.item(), x.grad.detach().clone()

def branch_gradients(x0, target_row):
    sim, g_vis = _grad(x0, target_row, detach_ocr=True)   # visual path only
    _,   g_ocr = _grad(x0, target_row, detach_vis=True)   # OCR path only
    _,   g_full = _grad(x0, target_row)                   # both paths
    v, o, f = g_vis.abs().sum().item(), g_ocr.abs().sum().item(), g_full.abs().sum().item()
    cos = F.cosine_similarity(g_vis.flatten(), g_ocr.flatten(), dim=0).item()
    resid = (g_full - g_vis - g_ocr).abs().max().item()   # should be ~0 (chain rule)
    return dict(sim=sim, l1_vis=v, l1_ocr=o, l1_full=f, cos=cos, resid=resid,
                l2_vis=g_vis.norm().item(), l2_ocr=g_ocr.norm().item())


def ranks(a_list):
    a_list = np.asarray(a_list, dtype=float)
    order = np.argsort(a_list, kind="mergesort")
    ranks = np.empty(len(a_list))
    ranks[order] = np.arange(len(a_list))
    _, inv, counts = np.unique(a_list, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def spearman(a, b):
    if len(a) < 3:
        return float('nan')
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])

def partial_spearman(a, b, control):
    ra, rb, rc = ranks(a), ranks(b), ranks(control)
    A = np.column_stack([np.ones_like(rc), rc])
    res_a = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    res_b = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    denom = np.linalg.norm(res_a) * np.linalg.norm(res_b)
    return float(res_a @ res_b / denom) if denom > 0 else float('nan')

def bootstrap_ci(fn, arrays, n_boot=2000, seed=57):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (float('nan'), float('nan'))

def report(name, fn, arrays):
    est = fn(*arrays)
    lo, hi = bootstrap_ci(fn, arrays)
    print(f"{name:<58s} {est:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--in_csv", default=MIN_EPS_CSV)
    ap.add_argument("--out", default=OUT_CSV)
    args = ap.parse_args()

    with open(args.in_csv) as f:
        prior_rows = {r["path"]: r for r in csv.DictReader(f) if r["censored"] == "0"}
    print(f"{len(prior_rows)} uncensored logos available from {args.in_csv}")

    fields = ["path", "brand", "min_eps", "eps_linear_multi", "clean_sim", "grad_full_prev",
          "l1_vis", "l1_ocr", "l1_full", "l2_vis", "l2_ocr", "cos_vis_ocr", "resid",
          "eps_vis", "eps_ocr", "eps_full", "ocr_share_l2"]
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {r["path"] for r in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    targets = [p for p in prior_rows if p not in done][:args.n]
    print(f"Processing {len(targets)} logos...")

    for k, path in enumerate(targets):
        prior = prior_rows[path]
        i = path_to_idx[path]
        bank = torch.cat([BANK[:i], BANK[i + 1:]])          # same leave-one-out as before
        brand = brands[i]

        x0 = img_to_tensor(path).to(device)

        with torch.no_grad():
            clean_sims = embed_normalized(x0, compute_ocr_emb(x0)) @ bank.T
        top_sim, top_idx = clean_sims.max(dim=1)
        target_row = bank[top_idx.item()]

        #grad_R, grad_A, grad_full = branch_gradients(x0, target_row)
        #share = grad_A / (grad_R + grad_A) if (grad_R + grad_A) > 0 else float('nan')

        gd = branch_gradients(x0, target_row)
        m = gd["sim"] - THRESHOLD
        row = {"path": path, "brand": brand, "min_eps": prior["min_eps"],
               "eps_linear_multi": prior["eps_linear_multi"], "clean_sim": f"{gd['sim']:.6f}",
               "grad_full_prev": prior["grad_l1"],
               "l1_vis": f"{gd['l1_vis']:.6f}", "l1_ocr": f"{gd['l1_ocr']:.6f}",
               "l1_full": f"{gd['l1_full']:.6f}",
               "l2_vis": f"{gd['l2_vis']:.6f}", "l2_ocr": f"{gd['l2_ocr']:.6f}",
               "cos_vis_ocr": f"{gd['cos']:.4f}", "resid": f"{gd['resid']:.2e}",
               "eps_vis": f"{m / gd['l1_vis']:.6f}", "eps_ocr": f"{m / gd['l1_ocr']:.8f}",
               "eps_full": f"{m / gd['l1_full']:.6f}",
               "ocr_share_l2": f"{gd['l2_ocr'] / (gd['l2_vis'] + gd['l2_ocr']):.6f}"}
        with open(args.out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        print(f"[{k+1}/{len(targets)}] {path}  "
              f"l1_vis={gd['l1_vis']:.3f}  l1_ocr={gd['l1_ocr']:.5f}  "
              f"ocr_share_l2={float(row['ocr_share_l2']):.4f}  cos={gd['cos']:+.3f}  "
              f"eps_vis*255={float(row['eps_vis'])*255:.2f}  eps_ocr*255={float(row['eps_ocr'])*255:.2f}  "
              f"min_eps*255={float(prior['min_eps'])*255:.2f}")

    # quick inline look, full stats via analyse.py-style script once n is large
    with open(args.out) as f:
        rows = list(csv.DictReader(f))
    if len(rows) >= 10:
        col = lambda k: np.array([float(r[k]) for r in rows])
        min_eps, margin = col("min_eps"), col("clean_sim") - THRESHOLD
        ev, eo, ef = col("eps_vis"), col("eps_ocr"), col("eps_full")
        print(f"\nn={len(rows)}")
        print(f"max |g_full - g_vis - g_ocr| = {col('resid').max():.2e}   (sanity, ~0)")
        print(f"max |l1_full - grad_full_prev| = {np.abs(col('l1_full') - col('grad_full_prev')).max():.2e}")
        print(f"median ocr_share_l2 = {np.median(col('ocr_share_l2')):.4f}   "
              f"median cos(vis,ocr) = {np.median(col('cos_vis_ocr')):+.3f}")
        print(f"median eps_vis*255 = {np.median(ev)*255:.2f}   "
              f"median eps_ocr*255 = {np.median(eo)*255:.2f}   "
              f"median min_eps*255 = {np.median(min_eps)*255:.2f}")
        print(f"fraction of logos where visual branch is the more fragile: {(ev < eo).mean():.3f}")

        print("\n--- Spearman with min_eps ---")
        report("eps_vis (visual branch only)", spearman, (ev, min_eps))
        report("eps_ocr (OCR branch only)", spearman, (eo, min_eps))
        report("eps_full", spearman, (ef, min_eps))
        report("margin", spearman, (margin, min_eps))
        print("\n--- Partial Spearman ---")
        report("eps_vis | eps_ocr", partial_spearman, (ev, min_eps, eo))
        report("eps_ocr | eps_vis", partial_spearman, (eo, min_eps, ev))
        report("eps_full | margin", partial_spearman, (ef, min_eps, margin))
