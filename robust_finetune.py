
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from estimate import (img_to_tensor, norm_vec, norm_embed, epsilon_linear, min_eps_search,
                      REC_TARGETS, REC_LENGTHS, device)
from phishintention.modules.logo_matching import ocr_model_config, siamese_model_config
from vals import THRESHOLD as THR, OCR_INPUT_SIZE, LOGO_FEATS_PATH, FILENAMES_PATH, ITERS

V5_CSV = "min_eps_results_v5.csv"
CACHE = "ft_cache.pt"

#caching
def ocr_emb(x, ocr_model):
    ocr_in = norm_vec(F.interpolate(x, size=OCR_INPUT_SIZE, mode="bilinear", align_corners=True))
    with torch.backends.cudnn.flags(enabled=False):
        feats, _ = ocr_model.features({'images': ocr_in, 'rec_targets': REC_TARGETS,
                                       'rec_lengths': REC_LENGTHS})
    return torch.mean(feats, dim=1)


def build_cache(paths, ocr_model):
    if os.path.exists(CACHE):
        d = torch.load(CACHE)
        return d["X"], d["OCR"]
    X, OCR = [], []
    with torch.no_grad():
        for k, p in enumerate(paths):
            x = img_to_tensor(p)
            X.append((x[0] * 255).round().byte())
            OCR.append(ocr_emb(x.to(device), ocr_model).cpu())
            if k % 500 == 0:
                print(f"caching {k}/{len(paths)}", flush=True)
    X, OCR = torch.stack(X), torch.cat(OCR)
    torch.save({"X": X, "OCR": OCR}, CACHE)
    return X, OCR


def siam(s_model, x, ocr):
    return F.normalize(s_model.features(norm_vec(x), ocr), dim=1)


@torch.no_grad()
def embed_bank(s_model, X, OCR, bs=64):
    out = []
    for i in range(0, len(X), bs):
        out.append(siam(s_model, X[i:i + bs].to(device).float() / 255, OCR[i:i + bs].to(device)))
    return torch.cat(out)


#  training
def train(args, s_model, X, OCR, E0, ids_t, anchors, pos_idx):
    for p in s_model.parameters():
        p.requires_grad_(True)
    s_model.eval()                                   
    opt = torch.optim.Adam([p for p in s_model.parameters() if p.requires_grad], lr=args.lr)
    rng = np.random.default_rng(0)
    eps_t = args.eps_target / 255
    t0 = time.time()
    for step in range(1, args.steps + 1):
        idx = torch.from_numpy(rng.choice(anchors, args.bs, replace=False))
        x = (X[idx].to(device).float() / 255).requires_grad_(True)
        ocr = OCR[idx].to(device)
        t = E0[pos_idx[idx]]                        
        s = siam(s_model, x, ocr)
        sim = (s * t).sum(1)
        margin = sim - THR

        g, = torch.autograd.grad(
            sim.sum(), x,
            create_graph=(args.mode in ("dbp", "both")),
            retain_graph=True,
        )
        g1 = g.abs().flatten(1).sum(1)
        L_dbp = F.relu(eps_t * g1 - margin).mean() if args.mode in ("dbp", "both") else 0.0

        if args.mode in ("fgsm", "both"):
            x_adv = (x.detach() - eps_t * g.detach().sign()).clamp(0, 1)
            sim_adv = (siam(s_model, x_adv, ocr) * t).sum(1)
            L_fgsm = F.relu(THR + args.m_pos - sim_adv).mean()
        else:
            L_fgsm = 0.0

        L_rob = L_dbp + args.w_fgsm * L_fgsm

        sims_all = s @ E0.T                          
        sims_all = sims_all.masked_fill(ids_t[idx][:, None] == ids_t[None, :], -1e9)
        L_neg = F.relu(sims_all.max(1).values - (THR - args.m_neg)).mean()
        L_dist = (1 - (s * E0[idx]).sum(1)).mean()   
        loss = args.lam * L_rob + L_neg + args.w_dist * L_dist

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == 1:
            est = (margin / g1.clamp_min(1e-9)).median().item() * 255
            print(f"[{step}/{args.steps}] loss={loss.item():.4f} rob={L_rob.item():.4f} "
                  f"neg={L_neg.item():.4f} dist={L_dist.item():.4f} "
                  f"margin={margin.mean().item():.3f} eps_est*255={est:.2f}  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
    torch.save(s_model.state_dict(), args.out_model)
    print("saved", args.out_model)



def clean_stats(B, ids):
    S = (B @ B.T).cpu().numpy()
    np.fill_diagonal(S, -np.inf)
    same = ids[:, None] == ids[None, :]
    top1 = S.argmax(1)
    top1s = S[np.arange(len(S)), top1]
    match = (ids[top1] == ids) & (top1s > THR)
    cross_max = np.where(~same, S, -np.inf).max(1)
    return match.mean(), (cross_max > THR).mean()

def attack_image(x0, bank, eps, s_model, o_model):
    """Same zero-init PGD as estimate.pgd_single, but returns the adversarial image (or None)."""
    alpha = 2.5 * eps / ITERS
    delta = torch.zeros_like(x0, requires_grad=True)
    for _ in range(ITERS):
        x_adv = torch.clamp(x0 + delta, 0, 1)
        sims = norm_embed(x_adv, s_model, o_model) @ bank.T
        if sims.max().item() < THR:
            return x_adv.detach()
        F.relu(sims - THR).sum().backward()
        with torch.no_grad():
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.grad.zero_()
    with torch.no_grad():
        x_adv = torch.clamp(x0 + delta, 0, 1)
        if (norm_embed(x_adv, s_model, o_model) @ bank.T).max().item() < THR:
            return x_adv
    return None


def adv_at_min(x0, bank, eps, s_model, o_model):
    """Replay the attack at the recorded min_eps. The step size depends on eps, so an exact replay
    can fall just short; retry with slightly larger budgets."""
    for mult in (1.0, 1.05, 1.1, 1.25, 1.5, 2.0):
        xa = attack_image(x0, bank, eps * mult, s_model, o_model)
        if xa is not None:
            return xa
    return None


def save_triptych(png, x0, xb, xa, info, amp):
    im = lambda t: t[0].detach().permute(1, 2, 0).cpu().numpy().clip(0, 1)
    df = lambda t: ((t - x0)[0].detach().permute(1, 2, 0).cpu().numpy() * amp + 0.5).clip(0, 1)
    lb, la = (xb - x0).abs().max().item() * 255, (xa - x0).abs().max().item() * 255
    fig, ax = plt.subplots(2, 3, figsize=(9, 6.4))
    ax[0, 0].imshow(im(x0)); ax[0, 0].set_title(f"original\n{info}", fontsize=9)
    ax[0, 1].imshow(im(xb)); ax[0, 1].set_title(f"before fine-tune\nmax change {lb:.2f}/255", fontsize=9)
    ax[0, 2].imshow(im(xa)); ax[0, 2].set_title(f"after fine-tune\nmax change {la:.2f}/255", fontsize=9)
    ax[1, 0].axis("off")
    ax[1, 1].imshow(df(xb)); ax[1, 1].set_title(f"perturbation x{amp:g}", fontsize=9)
    ax[1, 2].imshow(df(xa)); ax[1, 2].set_title(f"perturbation x{amp:g}", fontsize=9)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(png, dpi=130); plt.close(fig)

def evaluate(args, paths, ids, held, s_model, o_model, X, OCR, E0, s_orig=None):
    for m in (s_model, o_model):
        for p in m.parameters():
            p.requires_grad_(False)
    s_model.eval()
    Bs = embed_bank(s_model, X, OCR)
    for name, B in (("original", E0), ("fine-tuned", Bs)):
        m, fm = clean_stats(B, ids)
        print(f"clean [{name:10s}] same-brand top-1 above thr: {m:.3f}   "
              f"logos with a cross-brand sim above thr: {fm:.3f}")

    p2i = {p: i for i, p in enumerate(paths)}
    out = args.out_csv
    fields = ["path", "brand", "clean_after", "eps_lin_before", "eps_lin_after",
              "min_eps_before", "min_eps_after", "censored_after"]
    res = []
    if os.path.exists(out) and os.path.getsize(out) > 0:
        with open(out, newline="") as f:
            for r in csv.DictReader(f):
                if r["censored_after"] != "":
                    r["censored_after"] = int(r["censored_after"])
                res.append(r)
    else:
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    done = {r["path"] for r in res}
    with open(V5_CSV) as f:
        rows = [r for r in csv.DictReader(f)
                if r["censored"] == "0" and ids[p2i[r["path"]]] in held and r["path"] not in done]
    rows = rows[:max(0, args.n_eval - len(res))]
    print(f"{len(res)} already in {out}; running {len(rows)} more (target {args.n_eval})")
    for k, r in enumerate(rows):
        i = p2i[r["path"]]
        bank = torch.cat([Bs[:i], Bs[i + 1:]])
        x0 = (X[i:i + 1].to(device).float() / 255)
        with torch.no_grad():
            cs = norm_embed(x0, s_model, o_model) @ bank.T
        clean = cs.max().item()
        row = {"path": r["path"], "brand": r["brand"], "clean_after": f"{clean:.4f}",
               "eps_lin_before": r["eps_linear"], "eps_lin_after": "", "min_eps_before": r["min_eps"],
               "min_eps_after": "", "censored_after": ""}
        if clean > THR:
            el, _, _, _ = epsilon_linear(x0, bank, cs, s_model, o_model)
            row["eps_lin_after"] = f"{el:.6f}"
            if not args.no_attack:
                hi, lo, cens = min_eps_search(x0, bank, s_model, o_model, 1, args.steps_bisect)
                row["min_eps_after"] = "" if cens else f"{hi:.6f}"
                row["censored_after"] = int(cens)
        res.append(row)
        with open(out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        if args.plot and s_orig is not None and row["min_eps_after"] != "":
            os.makedirs(args.plot_dir, exist_ok=True)
            bank_o = torch.cat([E0[:i], E0[i + 1:]])          # original model's bank, as in v5
            xb = adv_at_min(x0, bank_o, float(r["min_eps"]), s_orig, o_model)
            xa = adv_at_min(x0, bank, float(row["min_eps_after"]), s_model, o_model)
            if xb is not None and xa is not None:
                name = re.sub(r"[^A-Za-z0-9_-]+", "_", r["brand"])
                save_triptych(f"{args.plot_dir}/{len(res)-1:03d}_{name}.png", x0, xb, xa,
                              f"clean sim {float(r['clean_sim']):.3f} -> {clean:.3f}", args.amp)
        
        after = (f"{float(row['min_eps_after'])*255:.2f}" if row["min_eps_after"] != "" else ("censored" if row["censored_after"] == 1 else "not run"))
        print(f"[{k+1}/{len(rows)}] clean={clean:.3f} lin*255 {float(r['eps_linear'])*255:.2f} -> "
              f"{(float(row['eps_lin_after'])*255 if row['eps_lin_after'] else float('nan')):.2f}  "
              f"min_eps*255 {float(r['min_eps'])*255:.2f} -> {after}", flush=True)
    summarize(res, args)


def summarize(res, args):
    n = len(res)
    kept = [r for r in res if r["eps_lin_after"] != ""]
    print(f"\n=== held-out brands, n={n} ===")
    print(f"queries still matched (clean sim > thr): {len(kept)}/{n}")
    lb = np.array([float(r["eps_lin_before"]) for r in kept]) * 255
    la = np.array([float(r["eps_lin_after"]) for r in kept]) * 255
    print(f"first-order estimate (x255): median {np.median(lb):.2f} -> {np.median(la):.2f}")
    if args.no_attack:
        return
    cens = [r for r in kept if r["censored_after"] == 1]
    unc = [r for r in kept if r["censored_after"] == 0]
    print(f"survive the 16/255 attack budget: {len(cens)}/{len(kept)}   (before: 0)")
    if unc:
        mb = np.array([float(r["min_eps_before"]) for r in unc]) * 255
        ma = np.array([float(r["min_eps_after"]) for r in unc]) * 255
        ea = np.array([float(r["eps_lin_after"]) for r in unc]) * 255
        print(f"true min_eps (x255), uncensored: median {np.median(mb):.2f} -> {np.median(ma):.2f}   "
              f"improved for {(ma > mb).mean():.2f} of queries")
        if len(unc) >= 10:
            print(f"Spearman(eps_linear_after, min_eps_after) = {spearmanr(ea, ma)[0]:+.3f}  "
                  f"(before fine-tuning: ~+0.89)")


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dbp", "fgsm", "both"], default="both")
    ap.add_argument("--w_fgsm", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--eps_target", type=float, default=6.0, help="in /255 units")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--m_neg", type=float, default=0.02)
    ap.add_argument("--m_pos", type=float, default=0.02)
    ap.add_argument("--w_dist", type=float, default=1.0)
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--n_eval", type=int, default=60)
    ap.add_argument("--steps_bisect", type=int, default=5)
    ap.add_argument("--no_attack", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--out_model", default="ft_siamese.pt")
    ap.add_argument("--out_csv", default="ft_eval.csv")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--plot_dir", default="ft_plots")
    ap.add_argument("--amp", type=float, default=20, help="amplification of the perturbation panels")
    args = ap.parse_args()

    ocr_model = ocr_model_config("models/ocr_pretrained.pth.tar")
    siamese_model = siamese_model_config(num_classes=277, weights_path="models/ocr_siamese.pth.tar")
    ocr_model.eval()
    siamese_model.eval()

    with open(FILENAMES_PATH) as f:
        paths = [l.strip() for l in f]
    brands = [os.path.basename(os.path.dirname(p)) for p in paths]
    uniq, ids = np.unique(brands, return_inverse=True)
    rng = np.random.default_rng(0)
    held = set(rng.permutation(len(uniq))[:int(args.holdout * len(uniq))].tolist())
    print(f"{len(uniq)} brands, {len(held)} held out for evaluation")

    X, OCR = build_cache(paths, ocr_model)
    E0 = np.load(LOGO_FEATS_PATH)
    E0 = torch.from_numpy(E0 / (np.linalg.norm(E0, axis=1, keepdims=True) + 1e-8)).float().to(device)
    ids_t = torch.from_numpy(ids).to(device)

    # same eligibility as v5: nearest other logo is same brand, thr < sim < 0.995
    S = (E0 @ E0.T).cpu().numpy()
    np.fill_diagonal(S, -np.inf)
    top1 = S.argmax(1)
    top1s = S[np.arange(len(S)), top1]
    elig = (ids[top1] == ids) & (top1s > THR) & (top1s < 0.995)
    anchors = np.array([i for i in np.where(elig)[0] if ids[i] not in held])
    pos_idx = torch.from_numpy(top1).to(device)
    print(f"{len(anchors)} training anchors")

    s_orig = None
    if args.plot:
        s_orig = siamese_model_config(num_classes=277, weights_path="models/ocr_siamese.pth.tar")
        s_orig.eval()
        for p in s_orig.parameters():
            p.requires_grad_(False)

    if args.eval_only:
        siamese_model.load_state_dict(torch.load(args.out_model, map_location=device))
    else:
        train(args, siamese_model, X, OCR, E0, ids_t, anchors, pos_idx)
    evaluate(args, paths, ids, held, siamese_model, ocr_model, X, OCR, E0, s_orig=s_orig)