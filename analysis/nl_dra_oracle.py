"""Upper bound of screen-space candidate selection (12/9): per P x P patch, pick the candidate colour closest to GT.

Candidates: MVSplat, ULR, the surface lookups F1 and F2, the virtual-layer lookups (m = 1.5, 2.5, 4) and the depth-search
colour of feats S (invalid pixels of a lookup fall back to ULR). If even this oracle is not clearly closer to GT than
MVSplat, the two context images do not hold the missing colour at any of these positions, and no selector can fix it.

Usage (from MVSplat/, PYTHONPATH=../analysis): python ../analysis/nl_dra_oracle.py [--patch 16] [--limit 60]
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

import nl_dra as D
from nl_common import blend_buffers, load_model, psnr_t, reweight

ap = argparse.ArgumentParser()
ap.add_argument("--patch", type=int, default=16)
ap.add_argument("--limit", type=int, default=60)
a = ap.parse_args()
enc, _ = load_model()


def oracle(stack, gt, p):
    se = F.avg_pool2d(((stack - gt[None]) ** 2).mean(1, keepdim=True), p, p)
    idx = F.interpolate(se.argmin(0, keepdim=True).float(), scale_factor=p, mode="nearest").long()
    return torch.gather(stack, 0, idx.expand(1, 3, -1, -1))[0], idx


def run(it, tag, pick=None):
    acc = {k: [] for k in ("base", "ulr", "or_base_ulr", "or_surface", "or_all", "or_all_px")}
    with torch.no_grad():
        for key, ctx, tgt, e in it:
            b = blend_buffers(enc(ctx, 0, deterministic=False), ctx, tgt)
            _, c, oks, _ = D.gbuffer(b, ctx, tgt, "S")
            ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
            gt = tgt["image"][0]
            vs = range(gt.shape[0]) if pick is None else [[int(q) for q in e["target"]].index(pick[key])]
            for v in vs:
                st = torch.stack([b["base"][v], ulr[v]] + [torch.where(oks[v, i + 1:i + 2] > 0.5, c[i][v], ulr[v]) for i in range(len(c))]).clamp(0, 1)
                g = gt[v]
                ps = lambda im: psnr_t(g[None], im[None]).item()  # noqa: E731
                acc["base"].append(ps(st[0]))
                acc["ulr"].append(ps(st[1]))
                acc["or_base_ulr"].append(ps(oracle(st[:2], g, a.patch)[0]))
                acc["or_surface"].append(ps(oracle(st[:4], g, a.patch)[0]))
                o, idx = oracle(st, g, a.patch)
                acc["or_all"].append(ps(o))
                acc["or_all_px"].append(ps(oracle(st, g, 1)[0]))
                if pick:
                    sh = np.bincount(idx.flatten().cpu().numpy(), minlength=len(st)) / idx.numel()
                    print(f"  {key[:8]}: " + "  ".join(f"{k} {acc[k][-1]:.2f}" for k in acc)
                          + f"  | picks base {sh[0]:.2f} ulr {sh[1]:.2f} F1 {sh[2]:.2f} F2 {sh[3]:.2f} virt {sh[4:-1].sum():.2f} ps {sh[-1]:.2f}", flush=True)
    print(f"{tag} ({len(acc['base'])} targets, patch {a.patch}): " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in acc.items()), flush=True)


pick = {c.split(":")[0]: int(c.split(":")[1]) for c in D.CASES}
run(D.heldout_iter(enc, 0, keys=set(pick), root=str(D.PROJ / "datasets/re10k_cases/test"), any_parity=True), "CASES", pick)
run(D.heldout_iter(enc, a.limit), "HELDOUT")
