"""Post hoc robustness check of measure 6 (added after seeing its result, 2026-10-15).

Highlights are the brightest pixels of an image, and the 30-stratum control of measure 6 splits
brightness only into tertiles, so part of the 'new region' excess could be brightness itself (an
absolute error grows with pixel value). Here the same comparison is repeated with 100 strata
(10 deciles of GT gradient magnitude x 10 deciles of GT luminance, per target), for the detector
'new' regions and, as a reference, for the 12 px ring around the luminance rule's light regions.
Also reported: the same with |error| divided by GT luminance + 0.05 (relative error).

Usage (mvsplat env):  python specular_detectors_robustness.py OUTPUTS_DIR
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, label, sobel
from scipy.stats import wilcoxon

O = Path(sys.argv[1])
OUT = O / "specular_detectors"
LUMA = np.array([0.299, 0.587, 0.114])
summ = {r["scene"]: r for r in csv.DictReader(open(O / "stage5_lighting" / "stage5_scene_summary.csv"))}
meta = {d: json.load(open(OUT / d / "meta.json")) for d in ("ura", "intrinsic")}
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def lum(img):
    return (img.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)


def bright(img):
    m = binary_opening(lum(img) >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def excess(err, l, g, region, rest, n_g, n_l):
    st = np.digitize(g, np.quantile(g, np.linspace(0, 1, n_g + 1)[1:-1])) * n_l + np.digitize(l, np.quantile(l, np.linspace(0, 1, n_l + 1)[1:-1]))
    d, w = [], []
    for k in range(n_g * n_l):
        a, c = region & (st == k), rest & (st == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(err[a].mean() - err[c].mean())
            w.append(a.sum())
    return np.average(d, weights=w) if w else np.nan


keys = [(f"{d}_new", d) for d in ("ura", "intrinsic")] + [("light_ring", None)]
variants = [("30 strata (measure 6)", 10, 3, False), ("100 strata", 10, 10, False), ("100 strata, relative error", 10, 10, True)]
res = {(k, v[0], o): [] for k, _ in keys for v in variants for o in ("random", "outlier")}
for s, r in summ.items():
    p = O / "stage3_lighting" / "internals" / f"{s}.npz"
    z = np.load(p)
    ctx = [int(c) for c in z["context_index"]]
    maps = {d: np.load(OUT / d / f"{s}.npz") for d in ("ura", "intrinsic")}
    acc = {(k, v[0]): [] for k, _ in keys for v in variants}
    for ti, t in enumerate(z["target_index"]):
        t = int(t)
        if t in ctx:
            continue
        gt, err = z["target_gt"][ti], z["target_err"][ti].astype(np.float32)
        l = lum(gt)
        g = np.hypot(sobel(l, 0), sobel(l, 1))
        b = bright(gt)
        regions = {}
        for k, d in keys:
            if d is None:
                if b.sum() >= 150:
                    dil = binary_dilation(b, iterations=12)
                    regions[k] = (dil & ~b, ~dil)
            else:
                m = maps[d][f"t{t}"].astype(np.float32) >= meta[d]["threshold"]
                new = m & ~binary_dilation(b, iterations=3)
                if m.sum() >= 150 and new.sum() >= 150:
                    regions[k] = (new, ~binary_dilation(m | b, iterations=12))
        for k, (reg, rest) in regions.items():
            if rest.sum() < 500:
                continue
            for name, ng, nl, rel in variants:
                e = err / (l + 0.05) if rel else err
                acc[(k, name)].append(excess(e, l, g, reg, rest, ng, nl))
    for (k, name), v in acc.items():
        v = [x for x in v if np.isfinite(x)]
        if v:
            res[(k, name, r["origin"])].append(float(np.mean(v)))

for o in ("random", "outlier"):
    out(f"[{o} scenes]  scene means of the matched excess")
    for k, _ in keys:
        for name, *_ in variants:
            v = np.array(res[(k, name, o)])
            if len(v) >= 5:
                out(f"  {k:14s} {name:28s} n={len(v):3d}  median {np.median(v):+.4f}  share > 0 {np.mean(v > 0) * 100:3.0f}%  "
                    f"Wilcoxon > 0: p {wilcoxon(v, alternative='greater').pvalue:.3g}")
    out()
(OUT / "robustness_report.txt").write_text("\n".join(lines) + "\n")
