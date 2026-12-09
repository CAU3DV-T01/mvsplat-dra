"""Figures for the failure-criteria discussion (reads outputs of calib_pairs.py and calib_model_pass.py).

Usage (from MVSplat/):  python ../analysis/calib_figures.py OUT_DIR
"""

import csv
import io
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, ".")
from src.dataset.shims.crop_shim import rescale_and_crop  # noqa: E402

OUT = Path(sys.argv[1])
# Reference palette (dataviz skill): first three categorical slots validate all-pairs for scatter.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})


def load(name):
    return list(csv.DictReader(open(OUT / name)))


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


test, train = load("pairs_test.csv"), load("pairs_train.csv")
tr45 = [r for r in train if r["source"] == "train_gap45"]
tr25 = [r for r in train if r["source"] == "train_gap25"]
rot_p90 = np.percentile(col(tr45, "rotation_deg"), 90)
ov_p10 = np.percentile(col(tr45, "overlap"), 10)
rng = np.random.default_rng(0)

# 1. Frame gap versus geometry.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, key, label, ref, ref_label in (
    (axes[0], "rotation_deg", "rotation between context cameras (deg)", rot_p90, f"training gap 45, p90 = {rot_p90:.1f}°"),
    (axes[1], "overlap", "image overlap (generator definition)", ov_p10, f"training gap 45, p10 = {ov_p10:.2f}"),
):
    ax.axvspan(25, 45, color=GRID, alpha=0.6, lw=0)
    ax.text(35, -0.13, "training gaps 25 → 45", transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK2, fontsize=8.5)
    for rows, x0, name in ((tr25, 25, "training pairs"), (tr45, 45, None)):
        ax.scatter(x0 + rng.uniform(-1.2, 1.2, len(rows)), col(rows, key), s=10, color=ORANGE, alpha=0.55, lw=0, label=name)
    ax.scatter(col(test, "gap"), col(test, key), s=10, color=BLUE, alpha=0.45, lw=0, label="test pairs (official index)")
    ax.axhline(ref, color=INK2, lw=1, ls="--")
    ax.text(137, ref, ref_label, ha="right", va="bottom", color=INK2, fontsize=8.5)
    r, _ = spearmanr(col(test, "gap"), col(test, key))
    ax.set_title(f"{label}\nSpearman with gap on test pairs: {r:+.2f}", fontsize=10, loc="left")
    ax.set_xlabel("context frame gap (30 fps: 45 frames = 1.5 s)")
axes[0].legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1.0, 0.85))
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(OUT / "fig1_gap_vs_geometry.png", dpi=110)
plt.close(fig)


# 2. Example context pairs: same gap, different motion; large gap, small motion.
SUBSET_INDEX = json.load(open("datasets/re10k_subset/test/index.json"))


def frames(scene, chunk, ids):
    # Subset and full test set reuse chunk file names for different contents, so resolve per folder.
    path = Path("datasets/re10k_subset/test") / SUBSET_INDEX[scene] if scene in SUBSET_INDEX else Path("datasets/re10k/test") / chunk
    ex = next(e for e in torch.load(path) if e["key"] == scene)
    ims = torch.stack([torch.from_numpy(np.asarray(Image.open(io.BytesIO(ex["images"][i].numpy().tobytes())))).permute(2, 0, 1).float() / 255 for i in ids])
    return rescale_and_crop(ims, torch.eye(3).repeat(len(ids), 1, 1), (256, 256))[0]


def pick(rows, q):
    rot = col(rows, "rotation_deg")
    return rows[int(np.argmin(np.abs(rot - np.percentile(rot, q))))]


small_gap = [r for r in test if int(r["gap"]) <= 50]
large_gap = [r for r in test if int(r["gap"]) >= 110]
grid = [[pick(small_gap, q) for q in (10, 50, 95)], [pick(large_gap, q) for q in (10, 50, 95)]]
fig, axes = plt.subplots(2, 3, figsize=(15, 6.2))
for row_axes, row in zip(axes, grid):
    for ax, r in zip(row_axes, row):
        im = frames(r["scene"], r["chunk"], [int(r["left"]), int(r["right"])])
        ax.imshow(np.concatenate([im[0].permute(1, 2, 0).numpy(), np.ones((256, 6, 3)), im[1].permute(1, 2, 0).numpy()], 1))
        ax.set_title(f"gap {r['gap']} ({float(r['dt_s']):.1f} s)  rotation {float(r['rotation_deg']):.1f}°  overlap {float(r['overlap']):.2f}", fontsize=10)
        ax.axis("off")
axes[0, 0].text(-0.04, 0.5, "gap 45–50", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11)
axes[1, 0].text(-0.04, 0.5, "gap ≥ 110", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=11)
fig.suptitle("Context pairs (left | right) chosen at the 10th, 50th and 95th percentile of rotation within each gap range", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig2_gap_examples.png", dpi=90)
plt.close(fig)

# 3. Alpha: how much of the image is low alpha, and how wrong those pixels are.
bins = json.load(open(OUT / "alpha_bins.json"))
e = bins["edges"]
labels = [f"{e[i]:.2f}–{min(e[i+1], 1):.2f}" for i in range(len(e) - 1)]
count = np.array(bins["count"])
share = count / count.sum() * 100
mean_err = np.array(bins["abs_err"]) / np.maximum(count, 1)
signed = np.array(bins["signed_luma"]) / np.maximum(count, 1)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
x = np.arange(len(labels))
axes[0].bar(x, share, color=BLUE, width=0.7)
axes[0].set_yscale("log")
axes[0].set_title("share of all target pixels (%), log scale", loc="left", fontsize=10)
for i, s in enumerate(share):
    axes[0].text(i, s * 1.15, f"{s:.2g}%", ha="center", fontsize=8.5, color=INK2)
axes[1].bar(x, mean_err, color=BLUE, width=0.7)
axes[1].set_title("mean |error| per pixel (RGB, 0–1)", loc="left", fontsize=10)
for i, s in enumerate(mean_err):
    axes[1].text(i, s, f"{s:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
axes[2].bar(x, signed, color=[ORANGE if s < 0 else BLUE for s in signed], width=0.7)
axes[2].axhline(0, color=INK2, lw=0.8)
axes[2].set_title("mean signed luminance error (prediction − GT)\nnegative = prediction darker", loc="left", fontsize=10)
for i, s in enumerate(signed):
    axes[2].text(i, s, f"{s:+.3f}", ha="center", va="bottom" if s >= 0 else "top", fontsize=8.5, color=INK2)
for ax in axes:
    ax.set_xticks(x, labels, rotation=30)
    ax.set_xlabel("accumulated opacity (alpha) bin")
fig.tight_layout()
fig.savefig(OUT / "fig3_alpha_bins.png", dpi=110)
plt.close(fig)

# 4. Alpha examples: what low alpha looks like.
per_target = load("per_target.csv")
saved = {p.stem for p in (OUT / "maps").glob("*.npz")}
cands = sorted((r for r in per_target if f"{r['scene']}_{int(r['target']):04d}" in saved), key=lambda r: -float(r["alpha_lt_0.5_frac"]))
chosen = cands[:2] + [min(cands, key=lambda r: abs(float(r["alpha_lt_0.5_frac"]) - 0.02))]
fig, axes = plt.subplots(len(chosen), 6, figsize=(17, 3.1 * len(chosen)))
for row, r in zip(axes, chosen):
    z = np.load(OUT / "maps" / f"{r['scene']}_{int(r['target']):04d}.npz")
    alpha = z["alpha"].astype(float)
    pred = z["pred"].transpose(1, 2, 0) / 255
    on_white = np.clip(pred + (1 - alpha)[..., None], 0, 1)  # exactly a render on a white background
    panels = [(z["gt"].transpose(1, 2, 0), "GT"), (pred, "prediction (black background, as evaluated)"),
              (on_white, "same Gaussians on white background"), (alpha, "alpha (contour at 0.5)"),
              (z["err"].astype(float), "|error| (0–0.5)"), (np.concatenate([z["context"][0], z["context"][1]], 2).transpose(1, 2, 0), "contexts")]
    for ax, (im, title) in zip(row, panels):
        if im.ndim == 3:
            ax.imshow(im)
        else:
            ax.imshow(im, cmap="magma", vmin=0, vmax=1 if "alpha" in title else 0.5)
        if "alpha" in title:
            ax.contour(alpha, levels=[0.5], colors=[AQUA], linewidths=1.2)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    row[0].text(-0.05, 0.5, f"{r['scene'][:8]} t{r['target']}\nPSNR {float(r['psnr']):.1f}\nalpha<0.5: {float(r['alpha_lt_0.5_frac'])*100:.1f}%",
                transform=row[0].transAxes, ha="right", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig4_alpha_examples.png", dpi=80)
plt.close(fig)

# 5. Which candidate criteria actually track target-level failure?
scene_geo = {r["scene"]: r for r in test}
rows = [r for r in per_target if r["scene"] in scene_geo and r["target_is_context"] == "0"]
psnr = col(rows, "psnr")
scene_depth = {}
for r in rows:
    scene_depth.setdefault(r["scene"], []).append(float(r["depth_median"]))
cands = [
    ("gap (frames)", np.array([float(scene_geo[r["scene"]]["gap"]) for r in rows])),
    ("context baseline / scene depth", np.array([float(scene_geo[r["scene"]]["translation"]) / np.nanmedian(scene_depth[r["scene"]]) for r in rows])),
    ("frames from target to nearest context", np.array([min(abs(int(r["target"]) - int(r["ctx_left"])), abs(int(r["target"]) - int(r["ctx_right"]))) for r in rows], dtype=float)),
    ("rotation between contexts (deg)", np.array([float(scene_geo[r["scene"]]["rotation_deg"]) for r in rows])),
    ("overlap between contexts", np.array([float(scene_geo[r["scene"]]["overlap"]) for r in rows])),
    ("pixels with alpha < 0.5 (fraction)", col(rows, "alpha_lt_0.5_frac")),
    ("pixels outside both context views (fraction)", col(rows, "outside_frusta_frac")),
    ("PSNR gain from colour correction (dB)", col(rows, "psnr_color_corrected") - psnr),
]
fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
for ax, (name, xv) in zip(axes.flat, cands):
    ax.scatter(xv, psnr, s=7, color=BLUE, alpha=0.35, lw=0)
    if name.startswith("context baseline"):
        ax.set_xlim(0, np.percentile(xv, 99.5))
    r, _ = spearmanr(xv, psnr)
    ax.set_title(f"{name}\nSpearman with PSNR: {r:+.2f}", loc="left", fontsize=10)
    ax.set_ylabel("target PSNR (dB)")
fig.tight_layout()
fig.savefig(OUT / "fig5_criteria_vs_psnr.png", dpi=100)
plt.close(fig)
print("figures written to", OUT)
