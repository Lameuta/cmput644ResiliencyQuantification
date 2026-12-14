import argparse
import csv
import os
import random
import time
from vals import EPS_MAX, ITERS, THRESHOLD, MAX_LINEAR_REFS, OCR_INPUT_SIZE, LOGO_FEATS_PATH, FILENAMES_PATH
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
import torchvision.transforms as T

from phishintention.modules.logo_matching import (
    ocr_model_config,
    siamese_model_config,
    DataInfo,
)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("device:", device)
import warnings
warnings.filterwarnings("ignore")
dataset_info = DataInfo('ALLCASES_SYMBOLS')
REC_TARGETS = torch.IntTensor(1, 100).fill_(1)
REC_TARGETS[:, 100 - 1] = dataset_info.char2id[dataset_info.EOS]
REC_TARGETS = REC_TARGETS.to(device)
REC_LENGTHS = [100]


def img_to_tensor(path, size=224):
    img = Image.open(path).convert("RGBA").convert("RGB")
    img = ImageOps.expand(img, ((max(img.size) - img.size[0]) // 2, (max(img.size) - img.size[1]) // 2, (max(img.size) - img.size[0]) // 2, (max(img.size) - img.size[1]) // 2), fill=(255, 255, 255)) 
    img = img.resize((size, size))
    return T.ToTensor()(img).unsqueeze(0)

def norm_vec(x, mean = 0.5, std=0.5):
    return (x - mean) / std

def diff_embed(x,s_model, o_model):
    ocr_in = norm_vec(F.interpolate(x, size=OCR_INPUT_SIZE, mode="bilinear", align_corners=True))
    with torch.backends.cudnn.flags(enabled=False):#weird LSTM thingy
        feats,_ = o_model.features({'images':ocr_in, 'rec_targets':REC_TARGETS,'rec_lengths':REC_LENGTHS})
    ocr_embeds = torch.mean(feats,dim=1)
    return s_model.features(norm_vec(x), ocr_embeds)

def norm_embed(x,s_model, o_model):
    return F.normalize(diff_embed(x, s_model, o_model),dim=1)

def epsilon_linear(x0,bank,sims,s_model,o_model):
    sims = sims.squeeze(0)
    above_thresh = (sims > THRESHOLD).nonzero().reshape(-1)
    #print("above_thresh:", str(above_thresh.numel()))
    num_above = int(above_thresh.numel())
    order= sims[above_thresh].argsort(descending=True)
    above_thresh = above_thresh[order][:MAX_LINEAR_REFS]
    per_ref = []
    top_l1 = None
    for rank,i in enumerate(above_thresh.tolist()):
        x = x0.clone().requires_grad_(True)
        sim = (norm_embed(x, s_model, o_model)@bank[i]).squeeze()
        #print(sim)
        sim.backward()
        #print(x)
        grad = x.grad.abs().sum().item()
        per_ref.append((sim.item()-THRESHOLD)/grad)
        if rank==0:
            top_l1 = grad
    return per_ref[0], max(per_ref), top_l1,num_above

def pgd_single(x0,bank,eps,s_model,o_model, random_start = True):
    alpha = 2.5*eps/ITERS
    if random_start:
        delta = (torch.rand_like(x0)*2-1)*eps
        delta = torch.clamp(x0+delta,0,1)-x0
    else:
        delta = torch.zeros_like(x0)
    delta.requires_grad_(True)
    for t in range(ITERS):
        x_perturbed = torch.clamp(x0+delta,0,1)
        sims = norm_embed(x_perturbed, s_model, o_model)@bank.T
        if sims.max().item() < THRESHOLD:
            return True, t, (x_perturbed-x0).abs().max().item()
        sims.sum().backward()
        with torch.no_grad():
            delta -= alpha*delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.grad.zero_()
    with torch.no_grad():
        x_final= torch.clamp(x0+delta,0,1)
        res =(norm_embed(x_final, s_model, o_model)@bank.T).max().item() < THRESHOLD
        return res, ITERS, (x_final-x0).abs().max().item()

def pgd_single(x0, bank, eps, s_model, o_model, random_start=False):
    alpha = 2.5 * eps / ITERS
    if random_start:
        delta = torch.clamp(x0 + (torch.rand_like(x0) * 2 - 1) * eps, 0, 1) - x0
    else:
        delta = torch.zeros_like(x0)
    delta.requires_grad_(True)
    for t in range(ITERS):
        x_perturbed = torch.clamp(x0 + delta, 0, 1)
        sims = norm_embed(x_perturbed, s_model, o_model) @ bank.T
        if sims.max().item() < THRESHOLD:
            return True, t, (x_perturbed - x0).abs().max().item()
        F.relu(sims - THRESHOLD).sum().backward()
        with torch.no_grad():
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.grad.zero_()
    with torch.no_grad():
        x_final = torch.clamp(x0 + delta, 0, 1)
        res = (norm_embed(x_final, s_model, o_model) @ bank.T).max().item() < THRESHOLD
        return res, ITERS, (x_final - x0).abs().max().item()

def try_epsisons(x0,bank, eps, restarts, s_model, o_model):
    for _ in range(restarts):
        success, _, l_inf = pgd_single(x0, bank, eps, s_model, o_model)
        if success:
            return l_inf
    return None

def min_eps_search(x0,bank,s_model,o_model,restarts,steps):
    hi = try_epsisons(x0,bank,EPS_MAX,restarts,s_model,o_model)
    if hi is None:
        return None, EPS_MAX, True
    lo = 0
    for _ in range(steps):
        mid = (lo+hi)/2
        r = try_epsisons(x0,bank,mid,restarts,s_model,o_model)
        if r is not None:
            hi=min(hi,r)
        else:
            lo=mid
    return hi, lo, False

def select_query(n,seed,logo_feat,filenames):
    sims = logo_feat@logo_feat.T
    np.fill_diagonal(sims,-np.inf)
    top1 = sims.argmax(axis=1)
    top1_sim = sims[np.arange(len(sims)),top1]
    sucess = [i for i in range(len(filenames)) if brands[top1[i]] == brands[i] and THRESHOLD < top1_sim[i]<0.995]
    random.Random(seed).shuffle(sucess)
    return sucess[:n]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero-init", action="store_true")
    ap.add_argument("--out", default="min_eps_results_v6.csv")
    args = ap.parse_args()
    fields = ["path", "brand", "clean_sim", "margin", "n_above", "eps_linear",
                  "eps_linear_multi", "grad_l1", "linf_first_success", "first_success_iter",
                  "min_eps", "min_eps_lo", "censored", "seconds"]
    ocr_model = ocr_model_config("models/ocr_pretrained.pth.tar")
    siamese_model = siamese_model_config(num_classes=277, weights_path="models/ocr_siamese.pth.tar")
    ocr_model.eval()
    siamese_model.eval()
    logo_feats = np.load(LOGO_FEATS_PATH)
    with open(FILENAMES_PATH) as f:
        filenames = [line.strip() for line in f]
    assert logo_feats.shape[0] == len(filenames)

    logo_feats_n = logo_feats / (np.linalg.norm(logo_feats, axis=1, keepdims=True) + 1e-8)
    BANK = torch.from_numpy(logo_feats_n).float().to(device)      # (N, 2560)
    brands = [os.path.basename(os.path.dirname(p)) for p in filenames]
    print(f"Loaded {len(filenames)} reference embeddings, {len(set(brands))} brands")

    for _m in (ocr_model, siamese_model):
        for _p in _m.parameters():
            _p.requires_grad_(False)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {r["path"] for r in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    queries = select_query(args.n, args.seed, logo_feats_n, filenames)
    for k,i in enumerate(queries):
        path = filenames[i]
        if path in done:
            continue
        bank = torch.cat([BANK[:i], BANK[i + 1:]])        
        x0 = img_to_tensor(path).to(device)
        with torch.no_grad():
            clean_sims = norm_embed(x0, siamese_model, ocr_model)@bank.T
        clean_sim = clean_sims.max().item()
        eps_linear, eps_linear_multi, grad_l1, n_above = epsilon_linear(x0, bank, clean_sims, siamese_model, ocr_model)
        sucess,it_0,l_inf = False, "", 0.0
        if args.zero_init:
            sucess, it_0, l_inf = pgd_single(x0, bank, EPS_MAX, siamese_model, ocr_model,random_start = False)
        hi, lo, censored = min_eps_search(x0, bank, siamese_model, ocr_model, args.restarts, args.steps)
        row = {"path":path,
               "brand":brands[i],
               "clean_sim":f"{clean_sim:.4f}",
               "margin":f"{clean_sim-THRESHOLD:.4f}",
               "n_above":n_above,
               "eps_linear":f"{eps_linear:.6f}",
               "eps_linear_multi":f"{eps_linear_multi:.6f}",
               "grad_l1":f"{grad_l1:.6f}",
               "linf_first_success":f"{l_inf:.6f}" if sucess else "",
               "first_success_iter":it_0 if sucess else "",
               "min_eps":"" if censored else f"{hi:.6f}",
               "min_eps_lo":f"{lo:.6f}",
               "censored":int(censored),
               "seconds":f"{0.0:.2f}"}
        with open(args.out, "a", newline="") as f:
                    csv.DictWriter(f, fieldnames=fields).writerow(row)
        span = "> 16 (censored)" if censored else f"[{lo*255:.2f}, {hi*255:.2f}]"
        print(f"[{k+1}/{len(queries)}] {path}  clean={clean_sim:.3f}  n_above={n_above}  "
              f"lin*255={eps_linear*255:.2f}  lin_multi*255={eps_linear_multi*255:.2f}  "
              f"min_eps*255 bracket={span} ")