"""Figures for the revised proposal slides (2026-10-15).

  failure_examples.png  observed failures: our light-shape example and the two reflective-surface
                        failures of the MVSplat paper (scenes located by find_paper_scenes.py);
                        real target, prediction, |error|.
  contrast_control.png  extra target error near a region relative to the rest of the image, raw and
                        after matching edge contrast x brightness (ring_contrast_check.py): light
                        regions in random scenes vs the paper's reflection boxes; optionally the
                        detected reflections at scale (specular_detectors_analysis.py, if present).

Usage (mvsplat env):  python proposal_figures_v2.py OUTPUTS_DIR
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import sobel  # noqa: E402
from skimage import measure  # noqa: E402

OUT = Path(sys.argv[1])
FIG = OUT / "proposal_figs"
INK, MUTED, ACCENT, LIGHT, RED = "#1A1A1A", "#5B6470", "#1A56DB", "#F2B705", "#C00000"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#C9CED6"})
LUMA = np.array([0.299, 0.587, 0.114])
PAPER = [("5fc4fbe044a044a1", 103, (115, 151, 58, 75), "MVSplat paper: granite countertop"),
         ("d71d8269b397199e", 137, (1, 10, 54, 121), "MVSplat paper: stainless steel microwave")]
psnr = {(r["scene"], int(r["target"])): float(r["psnr"]) for r in csv.DictReader(open(OUT / "stage1_re10k" / "per_target.csv"))}


def internals(scene):
    p = OUT / "stage3_lighting" / "internals" / f"{scene}.npz"
    return np.load(p if p.exists() else OUT / "paper_fig_scenes" / "internals" / f"{scene}.npz")


def matched_excess(err, gt, region):
    lum = (gt.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
    g = np.hypot(sobel(lum, 0), sobel(lum, 1))
    st = np.digitize(g, np.quantile(g, np.linspace(0, 1, 11)[1:-1])) * 3 + np.digitize(lum, np.quantile(lum, [1 / 3, 2 / 3]))
    d, w = [], []
    for k in range(30):
        a, c = region & (st == k), ~region & (st == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(err[a].mean() - err[c].mean())
            w.append(a.sum())
    return float(np.average(d, weights=w))


# 1. Failure examples ------------------------------------------------------------------------
rows = [("5206d9e5172df68f", 56, None, "Our viewer: light seen in both views, different shape (IoU 0.26)")] + PAPER
fig, ax = plt.subplots(3, 3, figsize=(7.2, 7.6), gridspec_kw=dict(hspace=0.34, wspace=0.04))
box_stats = []
for r, (scene, t, box, label) in enumerate(rows):
    z = internals(scene)
    ti = list(z["target_index"]).index(t)
    gt, pred, err = z["target_gt"][ti], z["target_pred"][ti], z["target_err"][ti].astype(np.float32)
    for c, (im, title) in enumerate(((gt.transpose(1, 2, 0), "real target frame"), (pred.transpose(1, 2, 0), "MVSplat prediction"), (None, "|error|"))):
        a = ax[r, c]
        if im is None:
            a.imshow(err, cmap="magma", vmin=0, vmax=0.5)
        else:
            a.imshow(im)
        if box is not None:
            x, y, w, h = box
            a.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=RED if c < 2 else "white", lw=2))
        elif c == 0:
            m = np.load(OUT / "stage5_lighting" / "light_shape" / f"{scene}.npz")[f"t{t}_bright"]
            for ct in measure.find_contours(m.astype(float), 0.5):
                a.plot(ct[:, 1], ct[:, 0], color=LIGHT, lw=1.4)
        a.set_title(title, fontsize=9.5, color=MUTED)
        a.axis("off")
    if box is not None:
        x, y, w, h = box
        reg = np.zeros_like(err, bool)
        reg[y:y + h, x:x + w] = True
        box_stats.append((label.split(": ")[1], err[reg].mean() - err[~reg].mean(), matched_excess(err, gt, reg), err[reg].mean() / err[~reg].mean()))
        extra = f"; error in box {err[reg].mean() / err[~reg].mean():.1f}× the rest"
    else:
        extra = ""
    ax[r, 0].text(0, 1.2, f"{label}   (PSNR {psnr[(scene, t)]:.1f} dB{extra})", transform=ax[r, 0].transAxes, ha="left", va="bottom", fontsize=10, weight="bold")
fig.savefig(FIG / "failure_examples.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# 2. Contrast control --------------------------------------------------------------------------
rec = [r for r in csv.DictReader(open(OUT / "stage5_lighting" / "ring_contrast_check.csv")) if r["origin"] == "random"]
raw, mat = np.array([float(r["raw"]) for r in rec]), np.array([float(r["matched"]) for r in rec])
cats = [("Near light regions\n(raw)", raw, ACCENT), ("Near light regions\n(same edge contrast\n& brightness elsewhere)", mat, ACCENT)]
det = OUT / "specular_detectors" / "scene_summary.csv"
det_vals = {}
if det.exists():
    for d, name in (("ura", "UnReflectAnything"), ("intrinsic", "Careaga & Aksoy")):
        v = [float(r[f"{d}_new"]) for r in csv.DictReader(open(det)) if r["origin"] == "random" and r.get(f"{d}_new", "") not in ("", "nan")]
        if v:
            det_vals[name] = np.array(v)
ylim = (-0.05, 0.10)
fig, a = plt.subplots(figsize=(11.5, 3.6))
rng = np.random.default_rng(0)
xs = []
for i, (lab, v, col) in enumerate(cats):
    c = np.clip(v, *ylim)
    x = i + rng.uniform(-0.2, 0.2, len(v))
    inside = v == c
    a.scatter(x[inside], c[inside], s=12, color=col, alpha=0.35, linewidths=0)
    for side, mk in ((v > ylim[1], "^"), (v < ylim[0], "v")):
        a.scatter(x[side], c[side], s=22, color=col, alpha=0.5, marker=mk, linewidths=0)
    med = np.median(v)
    a.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2.5)
    a.text(i + 0.33, med, f"median {med:+.3f}", va="center", fontsize=10, weight="bold")
    xs.append(lab)
base = len(cats)
for j, (name, v) in enumerate(det_vals.items()):
    i = base + j
    c = np.clip(v, *ylim)
    a.scatter(i + rng.uniform(-0.2, 0.2, len(v)), c, s=12, color="#7A5AF8", alpha=0.35, linewidths=0)
    med = np.median(v)
    a.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2.5)
    a.text(i + 0.33, med, f"median {med:+.3f}", va="center", fontsize=10, weight="bold")
    xs.append(f"Detected reflections\n({name}, same edge\ncontrast & brightness)")
i = len(xs)
for k, (name, rw, mt, ratio) in enumerate(box_stats):
    a.scatter([i - 0.12 + 0.24 * k], [mt], s=90, color=RED, zorder=3, marker="D")
    a.text(i - 0.12 + 0.24 * k + 0.1, mt, name.split()[-1], va="center", fontsize=9.5)
xs.append("MVSplat paper's\nreflection boxes\n(same edge contrast\n& brightness)")
a.axhline(0, color="#C9CED6", lw=1, zorder=0)
a.set_xticks(range(len(xs)))
a.set_xticklabels(xs, fontsize=10)
a.set_xlim(-0.6, len(xs) - 0.2)
a.set_ylim(*ylim)
a.set_ylabel("extra |error| vs.\nrest of the image", fontsize=10.5)
for s in ("top", "right"):
    a.spines[s].set_visible(False)
a.set_title(f"Each dot = one random scene with a light region in a target (n = {len(rec)}); bar = median; triangles = beyond the axis",
            fontsize=10, color=MUTED, loc="left")
fig.tight_layout()
fig.savefig(FIG / "contrast_control.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("paper boxes (name, raw excess, matched excess, ratio):", [(n, round(r, 4), round(m, 4), round(q, 2)) for n, r, m, q in box_stats])
print("random light regions: n", len(rec), "raw median", round(float(np.median(raw)), 4), "matched median", round(float(np.median(mat)), 4))
print("detectors included:", {k: (len(v), round(float(np.median(v)), 4)) for k, v in det_vals.items()})
