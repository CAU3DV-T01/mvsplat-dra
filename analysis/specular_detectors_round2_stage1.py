"""Specular detector experiment, round 2, stage 1: anchors and the 40 coverage scenes, all detectors.

Plan: notes/2026-11-07_detector_sweep_round2.md. Same measures and code as specular_detectors_analysis.py
(round 1), applied to the round 1 and round 2 detectors on the 46 stage 1 scenes:
  measure 1   paper boxes on the target view: mean map inside / outside, share of box pixels in the mask
  measure 3   agreement with the luminance rule on the anchor images
  measure 6   preview only: matched target |error| excess (30 strata of GT edge contrast x brightness)
              for the mask, its 12 px ring, and the 'new' region, over the 40 coverage scenes
              (the confirmatory version needs all 483 scenes)
  panels      one figure per coverage scene: rows = images, columns = detectors
  decision    gloss and highlight detectors: microwave box ratio >= 2 and >= 30 % of its pixels

Usage (mvsplat env):  python specular_detectors_round2_stage1.py OUTPUTS_DIR
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, label, sobel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from skimage import measure  # noqa: E402

O = Path(sys.argv[1])
LUMA = np.array([0.299, 0.587, 0.114])
# Copied from specular_detectors_analysis.py (that script runs its whole analysis on import).
PAPER = {"5fc4fbe044a044a1": (103, (115, 151, 58, 75), "countertop"), "d71d8269b397199e": (137, (1, 10, 54, 121), "microwave")}
TEAM = {"26245c3bf975cb44": 123, "ff20a3e943ea6d63": 122, "5206d9e5172df68f": 56, "eaa1d6038da0dcd2": 242}


def internals(scene):
    p = O / "stage3_lighting" / "internals" / f"{scene}.npz"
    return np.load(p if p.exists() else O / "paper_fig_scenes" / "internals" / f"{scene}.npz")


def lum(img):
    return (img.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)


def bright(img):
    m = binary_opening(lum(img) >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def images(z):
    yield "ctx0", z["context"][0]
    yield "ctx1", z["context"][1]
    for ti, t in enumerate(z["target_index"]):
        yield f"t{int(t)}", z["target_gt"][ti]


def matched_excess(err, gt, region, rest):
    l = lum(gt)
    g = np.hypot(sobel(l, 0), sobel(l, 1))
    stratum = np.digitize(g, np.quantile(g, np.linspace(0, 1, 11)[1:-1])) * 3 + np.digitize(l, np.quantile(l, [1 / 3, 2 / 3]))
    d, w = [], []
    for k in range(30):
        a, c = region & (stratum == k), rest & (stratum == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(err[a].mean() - err[c].mean())
            w.append(a.sum())
    return np.average(d, weights=w) if w else np.nan


OUT = O / "specular_detectors"
ALL = ["ura", "intrinsic", "marigold_res", "marigold_gloss", "dms_gloss", "twoview", "sam3_light", "sam3_reflect"]
GLOSS = {"marigold_res", "marigold_gloss", "dms_gloss", "twoview", "sam3_reflect", "ura", "intrinsic"}
DETS = [d for d in ALL if (OUT / d / "meta.json").exists()]
meta = {d: json.load(open(OUT / d / "meta.json")) for d in DETS}
coverage = [s.strip() for s in open(OUT / "round2_stage1_scenes.txt") if s.strip()][6:]
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def mask(d, scene, key):
    mp = np.load(OUT / d / f"{scene}.npz")[key].astype(np.float32)
    return mp, mp >= meta[d]["threshold"]


for d in DETS:
    out(f"{d}: mask >= {meta[d]['threshold']}; {meta[d]['seconds_per_image']:.2f} s per image, peak GPU {meta[d]['peak_gpu_gb']:.2f} GB; {meta[d]['map']}")

out("\nMeasure 1: paper boxes (target view)")
decision = {}
for d in DETS:
    for s, (t, (x, y, w, h), name) in PAPER.items():
        mp, m = mask(d, s, f"t{t}")
        box = np.zeros_like(m)
        box[y:y + h, x:x + w] = True
        ratio = mp[box].mean() / max(mp[~box].mean(), 1e-6)
        share = m[box].mean()
        out(f"  {d:15s} {name:10s} box/outside {ratio:5.2f}  box pixels in mask {share * 100:5.1f}%  mask area {m.mean() * 100:5.1f}% of image")
        if name == "microwave":
            decision[d] = ratio >= 2 and share >= 0.3

out("\nMeasure 3: agreement with the luminance rule (anchor images)")
for d in DETS:
    tot_b = hit_b = tot_m = out_m = 0
    for s in list(PAPER) + list(TEAM):
        z = internals(s)
        for key, img in images(z):
            b, (_, m) = bright(img), mask(d, s, key)
            tot_b, hit_b, tot_m, out_m = tot_b + b.sum(), hit_b + (b & m).sum(), tot_m + m.sum(), out_m + (m & ~b).sum()
    out(f"  {d:15s} luminance-rule pixels inside the mask {hit_b / max(tot_b, 1) * 100:5.1f}%   mask pixels outside the rule {out_m / max(tot_m, 1) * 100:5.1f}%   "
        f"mask = {tot_m / (len(PAPER) + len(TEAM)) / 5 / 65536 * 100:4.1f}% of an image on average")
out("\nDecision, gloss and highlight detectors (microwave box ratio >= 2 and >= 30 % of box pixels): "
    + ", ".join(f"{d} {'PASS' if decision[d] else 'fail'}" for d in DETS if d in GLOSS))

out("\nMeasure 6 preview (40 coverage scenes; scene means of the matched excess; reference: light ring -0.002)")
res = {d: {"region": [], "ring": [], "new": [], "area": []} for d in DETS}
for s in coverage:
    z = internals(s)
    ctx = [int(c) for c in z["context_index"]]
    per = {d: {k: [] for k in res[d]} for d in DETS}
    for ti, t in enumerate(z["target_index"]):
        t = int(t)
        if t in ctx:
            continue
        gt, err = z["target_gt"][ti], z["target_err"][ti].astype(np.float32)
        b = bright(gt)
        for d in DETS:
            _, m = mask(d, s, f"t{t}")
            per[d]["area"].append(m.mean())
            if m.sum() < 150:
                continue
            dil = binary_dilation(m, iterations=12)
            ring, rest = dil & ~m, ~dil
            if ring.sum() < 50 or rest.sum() < 500:
                continue
            per[d]["region"].append(matched_excess(err, gt, m, rest))
            per[d]["ring"].append(matched_excess(err, gt, ring, rest))
            new = m & ~binary_dilation(b, iterations=3)
            if new.sum() >= 150:
                per[d]["new"].append(matched_excess(err, gt, new, ~binary_dilation(m | b, iterations=12)))
    for d in DETS:
        for k, v in per[d].items():
            v = [x for x in v if np.isfinite(x)]
            if v:
                res[d][k].append(float(np.mean(v)))
for d in DETS:
    cells = []
    for k in ("region", "ring", "new"):
        v = np.array(res[d][k])
        cells.append(f"{k} n={len(v):2d} median {np.median(v):+.4f} >0 {np.mean(v > 0) * 100:3.0f}%" if len(v) else f"{k} n= 0")
    out(f"  {d:15s} target mask area median {np.median(res[d]['area']) * 100:5.1f}% | " + " | ".join(cells))

pdir = OUT / "panels_round2"
pdir.mkdir(exist_ok=True)
for s in coverage:
    z = internals(s)
    imgs = dict(images(z))
    keys = list(imgs)
    fig, ax = plt.subplots(len(keys), 1 + len(DETS), figsize=(2.2 * (1 + len(DETS)), 2.3 * len(keys)))
    for r, k in enumerate(keys):
        im = imgs[k].transpose(1, 2, 0)
        ax[r, 0].imshow(im)
        for ct in measure.find_contours(bright(imgs[k]).astype(float), 0.5):
            ax[r, 0].plot(ct[:, 1], ct[:, 0], color="#F2B705", lw=1)
        ax[r, 0].set_title(f"{k} + luminance rule", fontsize=8)
        for c, d in enumerate(DETS, start=1):
            _, m = mask(d, s, k)
            ax[r, c].imshow(im)
            ax[r, c].imshow(np.ma.masked_where(~m, m.astype(float)), cmap="cool", alpha=0.6, vmin=0, vmax=1)
            ax[r, c].set_title(d, fontsize=8)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(s, fontsize=10)
    fig.tight_layout()
    fig.savefig(pdir / f"{s}.png", dpi=70)
    plt.close(fig)
out(f"\nPanels: {len(coverage)} figures in {pdir}")
(OUT / "round2_stage1_report.txt").write_text("\n".join(lines) + "\n")
