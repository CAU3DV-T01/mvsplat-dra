"""Qualitative panels for the target-aware weighting rule.

One row per (scene, target): context 1, context 2, real target with the unsaturated non-Lambertian region outlined,
released model, angular + exposure rule, the weight of view 1 (blue = view 2, red = view 1, grey = one view only),
absolute error of the released model, absolute error of the rule (same colour scale, 0 to 0.3).

Rows are chosen by a fixed rule from OUT_DIR/../loop4_final_eval/targets.csv unless --rows is given:
  the 3 targets with the largest PSNR gain and the 2 with the largest loss among targets whose unsaturated
  non-Lambertian region covers at least 10 % of the image, then the two team anchors (5206d9e5172df68f:56,
  eaa1d6038da0dcd2:242).

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_panels.py OUT_PNG [--rows scene:target ...]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nl_common import O, blend_buffers, load_model, load_scene, psnr_t, target_regions, ulr_gain  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_png")
ap.add_argument("--rows", nargs="*", default=None)
args = ap.parse_args()

if args.rows:
    rows = [(r.split(":")[0], int(r.split(":")[1]), "") for r in args.rows]
else:
    t = list(csv.DictReader(open(O / "nl_methods/loop4_final_eval/targets.csv")))
    cand = [r for r in t if int(r["n_nlnew"] if "n_nlnew" in r else r["n_new"]) >= 0.1 * 65536]
    gain = lambda r: float(r["psnr_ulr_gain"]) - float(r["psnr_base"])  # noqa: E731
    cand.sort(key=gain)
    rows = [(r["scene"], int(r["target"]), "largest gain") for r in cand[::-1][:3]] + [(r["scene"], int(r["target"]), "largest loss") for r in cand[:2]]
    rows += [("5206d9e5172df68f", 56, "team anchor"), ("eaa1d6038da0dcd2", 242, "team anchor")]

encoder, _ = load_model()
fig, axes = plt.subplots(len(rows), 8, figsize=(8 * 2.3, len(rows) * 2.5))
titles = ["context 1", "context 2", "real target", "released model", "angular + exposure rule", "weight of view 1", "|error| released", "|error| rule"]
with torch.no_grad():
    for i, (scene, tf, tag) in enumerate(rows):
        ctx, tgt, meta = load_scene(scene)
        v = meta["target_index"].index(tf)
        b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
        gt = tgt["image"][0]
        rule = ulr_gain(b).clamp(0, 1)
        base = b["base"].clamp(0, 1)
        both = ((b["W1"] > 0.2 * b["A"]) & (b["W2"] > 0.2 * b["A"]))[v, 0].cpu().numpy()
        w = np.where(both, b["w_ulr"][v, 0].cpu().numpy(), np.nan)
        nl = target_regions(scene, meta)[v]["nlnew"]
        im = lambda x: x.permute(1, 2, 0).cpu().numpy()  # noqa: E731
        e0, e1 = (base[v] - gt[v]).abs().mean(0).cpu().numpy(), (rule[v] - gt[v]).abs().mean(0).cpu().numpy()
        p0, p1 = float(psnr_t(gt[v][None], base[v][None])), float(psnr_t(gt[v][None], rule[v][None]))
        shows = [im(ctx["image"][0, 0]), im(ctx["image"][0, 1]), im(gt[v]), im(base[v]), im(rule[v]), w, e0, e1]
        for j, a in enumerate(shows):
            ax = axes[i, j]
            if j == 5:
                ax.set_facecolor("0.6")
                ax.imshow(a, cmap="coolwarm", vmin=0, vmax=1)
            elif j >= 6:
                ax.imshow(a, cmap="magma", vmin=0, vmax=0.3)
            else:
                ax.imshow(a)
            if j == 2:
                ax.contour(nl.astype(float), levels=[0.5], colors="yellow", linewidths=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j], fontsize=9)
        axes[i, 0].set_ylabel(f"{scene[:8]}:{tf}\n{tag}", fontsize=8)
        axes[i, 3].set_xlabel(f"PSNR {p0:.2f} dB", fontsize=8)
        axes[i, 4].set_xlabel(f"PSNR {p1:.2f} dB ({p1 - p0:+.2f})", fontsize=8)
        axes[i, 5].set_xlabel(f"camera weight {float(b['w_pos'][v]):.2f}", fontsize=8)
plt.tight_layout()
Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(args.out_png, dpi=130)
print("saved", args.out_png)
