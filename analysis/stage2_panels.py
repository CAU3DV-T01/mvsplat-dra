"""Stage 2 panels: one detailed row per selected target and one overview sheet per group.

Reads selection.csv and maps/*.npz from STAGE2_DIR; adds RoMa coverage maps and pose-check
numbers when roma_outdoor.csv and roma_maps_outdoor/ exist.

Usage:  python stage2_panels.py STAGE2_DIR
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path(sys.argv[1])
SURFACE, INK, INK2, AQUA = "#fcfcfb", "#0b0b0b", "#52514e", "#1baf7a"
plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": INK, "font.size": 9})

sel = list(csv.DictReader(open(D / "selection.csv")))
roma = defaultdict(dict)
if (D / "roma_outdoor.csv").exists():
    for r in csv.DictReader(open(D / "roma_outdoor.csv")):
        roma[r["scene"]][(r["pair"], int(r["target"]))] = r


def fmt(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "–"


def roma_text(scene, target):
    rs = roma.get(scene)
    if not rs:
        return "RoMa: not run yet"
    lr = rs.get(("L-R", -1), {})
    cov = rs.get(("T-coverage", target), {})
    tl, tr = rs.get(("T-L", target), {}), rs.get(("T-R", target), {})
    return (f"RoMa overlap L-R @0.005 {fmt(lr.get('overlap@0.005'))} @0.5 {fmt(lr.get('overlap@0.5'))} | "
            f"target coverage @0.005 {fmt(cov.get('coverage@0.005'))} @0.5 {fmt(cov.get('coverage@0.5'))} | "
            f"Sampson median px L-R {fmt(lr.get('sampson_med_px'))} T-L {fmt(tl.get('sampson_med_px'))} T-R {fmt(tr.get('sampson_med_px'))}")


def row_panel(ax_row, s, z, cov):
    alpha = z["alpha"].astype(float)
    items = [
        (z["context"][0].transpose(1, 2, 0), "context L", None),
        (z["context"][1].transpose(1, 2, 0), "context R", None),
        (z["gt"].transpose(1, 2, 0), "GT", None),
        (z["pred"].transpose(1, 2, 0), "prediction", None),
        (z["err"].astype(float), "|error| 0–0.5", ("magma", 0, 0.5)),
        (1 - z["ssim"].astype(float), "1 − SSIM 0–1", ("magma", 0, 1)),
        (z["lpips"].astype(float), "LPIPS map 0–0.6", ("magma", 0, 0.6)),
        (z["depth"].astype(float), "depth (per image)", ("viridis", None, None)),
        (alpha, "alpha, contour 0.3", ("magma", 0, 1)),
        (cov, "RoMa coverage 0–1" if cov is not None else "RoMa coverage (pending)", ("magma", 0, 1)),
    ]
    for ax, (im, title, cm) in zip(ax_row, items):
        ax.axis("off")
        ax.set_title(title, fontsize=8, color=INK2)
        if im is None:
            continue
        if cm is None:
            ax.imshow(im)
        else:
            lo, hi = (np.percentile(im, 2), np.percentile(im, 98)) if cm[1] is None else (cm[1], cm[2])
            ax.imshow(im, cmap=cm[0], vmin=lo, vmax=hi)
        if title.startswith("alpha"):
            ax.contour(alpha, levels=[0.3], colors=[AQUA], linewidths=1)


groups = defaultdict(list)
for s in sel:
    groups[s["group"]].append(s)

for g, items in groups.items():
    out = D / "panels" / g
    out.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(items):
        key = f"{s['scene']}_{int(s['target']):04d}"
        z = np.load(D / "maps" / f"{key}.npz")
        cp = D / "roma_maps_outdoor" / f"{key}_coverage.npy"
        cov = np.load(cp).astype(float) if cp.exists() else None
        fig, axes = plt.subplots(1, 10, figsize=(22, 2.75))
        row_panel(axes, s, z, cov)
        fig.suptitle(
            f"[{g}] {s['scene']} target {s['target']} | PSNR {fmt(s['psnr'])} (expected {fmt(s['expected_psnr'])}, residual {fmt(s['residual'])}) "
            f"SSIM {fmt(s['ssim'], 3)} LPIPS {fmt(s['lpips'], 3)} | baseline/depth {fmt(s['baseline_over_depth'], 3)} rotation {fmt(s['rotation_deg'], 1)}° gap {s['gap']} "
            f"| hole {fmt(float(s['hole_frac']) * 100, 1)}% colour gain {fmt(s['color_gain_db'])} dB outside {fmt(float(s['outside_frusta_frac']) * 100, 1)}%\n"
            + roma_text(s["scene"], int(s["target"])), fontsize=8.5, x=0.01, ha="left", y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.3)
        fig.savefig(out / f"{k:02d}_{key}.png", dpi=80)
        plt.close(fig)

    # Overview: GT | prediction | error per target, 5 per row.
    n = len(items)
    cols, rows_ = 5, int(np.ceil(n / 5))
    fig, axes = plt.subplots(rows_, cols, figsize=(cols * 4.6, rows_ * 1.75))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, s in zip(np.atleast_1d(axes).flat, items):
        z = np.load(D / "maps" / f"{s['scene']}_{int(s['target']):04d}.npz")
        err = plt.get_cmap("magma")(np.clip(z["err"].astype(float) / 0.5, 0, 1))[..., :3]
        strip = np.concatenate([z["gt"].transpose(1, 2, 0) / 255, np.ones((256, 4, 3)), z["pred"].transpose(1, 2, 0) / 255, np.ones((256, 4, 3)), err], 1)
        ax.imshow(strip)
        ax.set_title(f"{s['scene'][:8]} t{s['target']}  PSNR {fmt(s['psnr'], 1)}  LPIPS {fmt(s['lpips'])}", fontsize=8)
    fig.suptitle(f"{g}: GT | prediction | |error| (0–0.5), sorted by PSNR", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(D / "panels" / f"overview_{g}.png", dpi=60)
    plt.close(fig)
print("panels written:", sum(len(v) for v in groups.values()), "rows,", len(groups), "overview sheets")
