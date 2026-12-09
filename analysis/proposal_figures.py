"""Figures for the Week 7 proposal deck (2026-10-15).

  task_example.png   what the task is: two context views -> MVSplat -> predicted depth of the
                     3D Gaussians -> rendered target next to the real held-out frame. Scene chosen
                     from the random sample with PSNR close to the RE10K test median.
  failure_pair.png   observed failure: a light region with the same shape in both views (renders
                     cleanly) next to one whose shape differs (breaks). Yellow = detected light.
  at_scale.png       483-scene test, random scenes only: scene-level PSNR residual and ring/rest
                     error ratio by light-shape group (numbers from stage5_analysis.py).

Usage (mvsplat env):  python proposal_figures.py OUTPUTS_DIR
"""

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from skimage import measure  # noqa: E402

OUT = Path(sys.argv[1])
FIG = OUT / "proposal_figs"
FIG.mkdir(exist_ok=True)
INK, MUTED, ACCENT, LIGHT = "#1A1A1A", "#5B6470", "#1A56DB", "#F2B705"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#C9CED6"})


def load(scene):
    return np.load(OUT / "stage3_lighting" / "internals" / f"{scene}.npz")


def img(a):
    return a.transpose(1, 2, 0)


def psnr_of(scene, target):
    for r in csv.DictReader(open(OUT / "stage1_re10k" / "per_target.csv")):
        if r["scene"] == scene and int(r["target"]) == target:
            return float(r["psnr"])


# 1. Task example ---------------------------------------------------------------------------
scene, t = "967060f45b2e8e79", 80
z = load(scene)
ti = list(z["target_index"]).index(t)
fig = plt.figure(figsize=(14, 3.9))
gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 0.5, 1, 0.5, 1, 1], wspace=0.06, top=0.78)
panels = [(0, img(z["context"][0]), "context\nview 1"), (1, img(z["context"][1]), "context\nview 2"),
          (5, img(z["target_pred"][ti]), f"rendered\n(PSNR {psnr_of(scene, t):.1f} dB)"), (6, img(z["target_gt"][ti]), "real frame\n(held out)")]
for col, im, title in panels:
    a = fig.add_subplot(gs[0, col]); a.imshow(im); a.set_title(title, fontsize=12); a.axis("off")
a = fig.add_subplot(gs[0, 3])
a.imshow(1.0 / np.clip(z["depth"][0].astype(np.float32), 1e-3, None), cmap="magma")
a.set_title("3D Gaussians\n(depth, view 1)", fontsize=12); a.axis("off")
for col, text in ((2, "MVSplat\none forward\npass"), (4, "render at\nthe target\npose")):
    a = fig.add_subplot(gs[0, col]); a.axis("off")
    a.annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=2.2, color=ACCENT))
    a.text(0.5, 0.6, text, ha="center", va="bottom", fontsize=10.5, color=ACCENT, transform=a.transAxes)
axes = fig.axes
def group_label(first, last, text):
    x0, x1 = axes[first].get_position().x0, axes[last].get_position().x1
    fig.text((x0 + x1) / 2, 0.86, text, ha="center", fontsize=12.5, weight="bold")
group_label(0, 1, "INPUT: two posed images (context views)")
group_label(4, 4, "OUTPUT: 3D scene")
group_label(2, 3, "EVALUATION: compare with real frame")
fig.savefig(FIG / "task_example.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 2. Failure pair ---------------------------------------------------------------------------
rows = [("26245c3bf975cb44", 123, "SAME light shape in both views (IoU 0.87): the window renders cleanly"),
        ("5206d9e5172df68f", 56, "DIFFERENT light shape (IoU 0.26): chairs and table in front of the window break")]
fig, ax = plt.subplots(2, 5, figsize=(14, 6.6), gridspec_kw=dict(hspace=0.32, wspace=0.04))
for r, (scene, t, label) in enumerate(rows):
    z = load(scene)
    m = np.load(OUT / "stage5_lighting" / "light_shape" / f"{scene}.npz")
    ti = list(z["target_index"]).index(t)
    ims = [(img(z["context"][0]), m["bright_L"]), (img(z["context"][1]), m["bright_R"]),
           (img(z["target_gt"][ti]), m[f"t{t}_bright"]), (img(z["target_pred"][ti]), None)]
    for c, (im, mask) in enumerate(ims):
        ax[r, c].imshow(im)
        if mask is not None:
            for ct in measure.find_contours(mask.astype(float), 0.5):
                ax[r, c].plot(ct[:, 1], ct[:, 0], color=LIGHT, lw=1.6)
    ax[r, 4].imshow(z["target_err"][ti].astype(float), cmap="magma", vmin=0, vmax=0.5)
    ax[r, 0].text(0, 1.2, f"{label}   (PSNR {psnr_of(scene, t):.1f} dB)", transform=ax[r, 0].transAxes, ha="left", va="bottom", fontsize=13, weight="bold")
    for c, title in enumerate(["context view 1", "context view 2", "real target frame", "prediction", "|error|"]):
        ax[r, c].set_title(title, fontsize=11.5, color=MUTED)
    for a in ax[r]:
        a.axis("off")
fig.text(0.5, 0.04, "yellow outline = detected light region (luminance ≥ 0.92)", ha="center", fontsize=11, color=MUTED)
fig.savefig(FIG / "failure_pair.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 3. At scale -------------------------------------------------------------------------------
summ = [r for r in csv.DictReader(open(OUT / "stage5_lighting" / "stage5_scene_summary.csv")) if r["origin"] == "random"]
groups = [("consistent", "same shape\nIoU ≥ 0.7"), ("mid", "in between\n0.4 to 0.7"), ("changed", "different shape\nIoU < 0.4")]
rng = np.random.default_rng(0)
counts = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
specs = [("psnr_residual", "PSNR minus PSNR expected from\nviewpoint difficulty (dB)", (-12, 8), "Whole image: worse when the shape differs\n(same vs different: p = 0.003)"),
         ("err_ring_ratio", "error near the light ÷\nerror elsewhere", (0.4, 3.0), "Near the light: not clearly worse than elsewhere\n(same vs different: p = 0.34)")]
for a, (key, ylabel, ylim, title) in zip(axes, specs):
    for i, (g, glabel) in enumerate(groups):
        v = np.array([float(r[key]) for r in summ if r["group"] == g and r[key] not in ("", "nan")])
        clipped = np.clip(v, *ylim)
        x = i + rng.uniform(-0.18, 0.18, len(v))
        a.scatter(x[v == clipped], clipped[v == clipped], s=22, color=ACCENT, alpha=0.45, linewidths=0)
        counts[g] = len(v)
        for side, mk in ((v > ylim[1], "^"), (v < ylim[0], "v")):
            a.scatter(x[side], clipped[side], s=34, color=ACCENT, alpha=0.6, marker=mk, linewidths=0)
        med = np.median(v)
        a.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2.5)
        a.text(i + 0.33, med, f"{med:+.2f}" if key == "psnr_residual" else f"{med:.2f}", va="center", fontsize=11, weight="bold")
        a.text(i, ylim[0] - (ylim[1] - ylim[0]) * 0.04, f"{glabel}\n(n = {len(v)})", ha="center", va="top", fontsize=11)
    a.axhline(0 if key == "psnr_residual" else 1, color="#C9CED6", lw=1, zorder=0)
    a.set_xlim(-0.6, 2.75); a.set_ylim(*ylim); a.set_xticks([])
    a.set_ylabel(ylabel, fontsize=11); a.set_title(title, fontsize=12, loc="left")
    for s in ("top", "right", "bottom"):
        a.spines[s].set_visible(False)
fig.text(0.5, -0.14, f"Random scenes with a light region in a target ({sum(counts.values())} scenes; 'not visible in both views' group not shown).\n"
         "Each dot = one scene; bar = median; triangles = beyond the axis. p: one-sided Mann-Whitney U, same vs different.",
         ha="center", fontsize=10.5, color=MUTED)
fig.tight_layout()
fig.savefig(FIG / "at_scale.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("written:", sorted(p.name for p in FIG.glob("*.png")))
