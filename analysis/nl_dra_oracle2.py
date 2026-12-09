"""Does the two-layer decomposition add usable colour? (12/9) Patch oracle (per P x P patch, the candidate closest to GT) over
  R   : MVSplat, ULR, the surface lookups F1 / F2, the full-colour virtual-layer lookups (DRA-R candidates)
  R+D : R plus the two-layer candidates of feats D (view-independent layer on the surface + view-dependent layer at a
        virtual depth ratio, and the view-independent layer alone)
PSNR on the whole target and on the covered non-Lambertian region (Marigold residual >= 0.1, not bright, coverage >= 0.95).
Also writes panels of the context decomposition (image, D, S x 4) for the first cases.

Usage (from MVSplat/, PYTHONPATH=../analysis): python ../analysis/nl_dra_oracle2.py OUT_DIR [--patch 16] [--limit 60]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import nl_dra as D
from nl_common import blend_buffers, load_model, reweight

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--patch", type=int, default=16)
ap.add_argument("--limit", type=int, default=60)
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
enc, _ = load_model()


def oracle(stack, gt, p):
    se = F.avg_pool2d(((stack - gt[None]) ** 2).mean(1, keepdim=True), p, p)
    idx = F.interpolate(se.argmin(0, keepdim=True).float(), scale_factor=p, mode="nearest").long()
    return torch.gather(stack, 0, idx.expand(1, 3, -1, -1))[0], idx


def psnr_m(img, gt, m):
    se = ((img - gt) ** 2).mean(0)[m]
    return float(-10 * torch.log10(se.mean().clamp(min=1e-10))) if m.sum() >= 300 else np.nan


def panel(key, ctx, b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Dc, Sc, Cs = D.two_layer(b, ctx)
    im = lambda x: x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # noqa: E731
    fig, axs = plt.subplots(2, 4, figsize=(10, 5))
    for v in (0, 1):
        for j, (t, arr) in enumerate([("context", im(ctx["image"][0][v])), ("view-independent D", im(Dc[v])),
                                      ("view-dependent S x4", im(Sc[v] * 4)), ("2nd view consistent", Cs[v, 0].cpu().numpy())]):
            axs[v, j].imshow(arr, cmap="gray" if arr.ndim == 2 else None, vmin=0, vmax=1)
            axs[v, j].set_title(f"{t} ({v + 1})", fontsize=8)
            axs[v, j].axis("off")
    fig.tight_layout()
    fig.savefig(out / f"decomp_{key}.png", dpi=120)
    plt.close(fig)


def run(it, tag, pick=None):
    acc = {}
    with torch.no_grad():
        for key, ctx, tgt, e in it:
            b = blend_buffers(enc(ctx, 0, deterministic=False), ctx, tgt)
            _, c, oks, _ = D.gbuffer(b, ctx, tgt, "D")
            nR = 2 + 2 * len(D.RATIOS_V)  # F1, F2 and the full-colour virtual lookups come first
            ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
            gt = tgt["image"][0]
            regions, _ = D.scene_regions(key, gt)
            cov = b["A"][:, 0] >= 0.95
            vs = range(gt.shape[0]) if pick is None else [[int(q) for q in e["target"]].index(pick[key])]
            if pick and len(acc.get("base", [])) < 4:
                panel(key, ctx, b)
            for v in vs:
                lk = [torch.where(oks[v, i + 1:i + 2] > 0.5, c[i][v], ulr[v]) for i in range(len(c))]
                st = torch.stack([b["base"][v], ulr[v]] + lk).clamp(0, 1)
                m = torch.from_numpy(regions[v]["nlnew"]).to(cov.device) & cov[v]
                res = {"base": st[0], "ulr": st[1], "or_R": oracle(st[:2 + nR], gt[v], a.patch)[0]}
                o, idx = oracle(st, gt[v], a.patch)
                res["or_RD"] = o
                for n, img in res.items():
                    acc.setdefault(n, []).append(psnr_m(img, gt[v], torch.ones_like(m)))
                    acc.setdefault(n + "_nlcov", []).append(psnr_m(img, gt[v], m))
                if pick:
                    sh = np.bincount(idx.flatten().cpu().numpy(), minlength=len(st)) / idx.numel()
                    print(f"  {key[:8]}: " + "  ".join(f"{k} {acc[k][-1]:.2f}" for k in acc)
                          + f" | patches won by D candidates {sh[2 + nR:].sum():.2f}", flush=True)
    base = np.array(acc["base"])
    line = f"{tag} ({len(base)} targets, patch {a.patch}): " + "  ".join(f"{k} {np.nanmean(v):.3f}" for k, v in acc.items())
    for k in ("or_R", "or_RD"):
        d = np.array(acc[k + "_nlcov"]) - np.array(acc["base_nlcov"])
        line += f"\n   {k} - base on nlcov: {np.nanmean(d):+.3f} dB ({np.sum(~np.isnan(d))} targets)"
    print(line, flush=True)
    with open(out / "oracle2.txt", "a") as f:
        f.write(line + "\n")


pick = {c.split(":")[0]: int(c.split(":")[1]) for c in D.CASES}
run(D.heldout_iter(enc, 0, keys=set(pick), root=str(D.PROJ / "datasets/re10k_cases/test"), any_parity=True), "CASES", pick)
run(D.heldout_iter(enc, a.limit), "HELDOUT")
