"""Specular detector experiment, round 2, full run: matched error excess at scale and detector diagnostics.

Plan: notes/2026-11-07_detector_sweep_round2.md. Maps from specular_detectors_run_round2.py and
specular_detectors_run_sam3.py on all 483 stage 3 scenes (targets equal to a context frame excluded).

  measure 6     target |error| in the mask, its 12 px ring and the 'new' region (mask outside a 3 px
                dilation of the luminance rule) minus the rest, matched within strata of GT edge
                contrast x brightness: 30 strata (pre-registered, as round 1), 100 strata (10 x 10
                deciles) and 100 strata on relative error |error| / (GT luminance + 0.05), as in
                specular_detectors_robustness.py. Scene means; one-sided Wilcoxon > 0; random and
                outlier scenes separately.
  location      where the masks sit on the context views: share of mask pixels within 24 px of the
                image border (34 % of the image) and the median percentile of MVSplat context depth
                inside the mask (50 = typical; low = near the camera). The retracted stage 4 proxy sat
                at the border and near the camera; this checks whether a detector repeats that.
  agreement     mean IoU of the target masks between every pair of detectors (luminance rule included).

Usage (mvsplat env):  python specular_detectors_round2_full.py OUTPUTS_DIR
"""

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, label, sobel
from scipy.stats import wilcoxon

O = Path(sys.argv[1])
OUT = O / "specular_detectors"
LUMA = np.array([0.299, 0.587, 0.114])
CAND = ["ura", "intrinsic", "marigold_res", "dms_gloss", "twoview", "sam3_light", "sam3_reflect"]
DETS = [d for d in CAND if (OUT / d / "meta.json").exists() and not json.load(open(OUT / d / "meta.json")).get("subset")]
meta = {d: json.load(open(OUT / d / "meta.json")) for d in DETS}
summ = {r["scene"]: r for r in csv.DictReader(open(O / "stage5_lighting" / "stage5_scene_summary.csv"))}
VARIANTS = [("30 strata (pre-registered)", 10, 3, False), ("100 strata", 10, 10, False), ("100 strata, relative error", 10, 10, True)]
BORDER = np.ones((256, 256), bool)
BORDER[24:-24, 24:-24] = False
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


res = {}
loc = {d: {"border": [], "depth_pct": []} for d in DETS}
names = ["luminance"] + DETS
iou = {pair: [] for pair in combinations(names, 2)}
for s, r in summ.items():
    z = np.load(O / "stage3_lighting" / "internals" / f"{s}.npz")
    maps = {d: np.load(OUT / d / f"{s}.npz") for d in DETS}
    ctx = [int(c) for c in z["context_index"]]
    for d in DETS:
        for v in range(2):
            m = maps[d][f"ctx{v}"].astype(np.float32) >= meta[d]["threshold"]
            if m.sum() >= 150:
                dep = z["depth"][v]
                loc[d]["border"].append(m[BORDER].sum() / m.sum())
                loc[d]["depth_pct"].append(np.searchsorted(np.sort(dep.ravel()), np.median(dep[m])) / dep.size * 100)
    acc = {}
    for ti, t in enumerate(z["target_index"]):
        t = int(t)
        if t in ctx:
            continue
        gt, err = z["target_gt"][ti], z["target_err"][ti].astype(np.float32)
        l = lum(gt)
        g = np.hypot(sobel(l, 0), sobel(l, 1))
        b = bright(gt)
        ms = {"luminance": b}
        for d in DETS:
            ms[d] = maps[d][f"t{t}"].astype(np.float32) >= meta[d]["threshold"]
        for a, c in iou:
            u = (ms[a] | ms[c]).sum()
            if u >= 150:
                iou[(a, c)].append((ms[a] & ms[c]).sum() / u)
        for d in DETS:
            m = ms[d]
            if m.sum() < 150:
                continue
            dil = binary_dilation(m, iterations=12)
            regions = {"region": (m, ~dil), "ring": (dil & ~m, ~dil)}
            new = m & ~binary_dilation(b, iterations=3)
            if new.sum() >= 150:
                regions["new"] = (new, ~binary_dilation(m | b, iterations=12))
            for k, (reg, rest) in regions.items():
                if reg.sum() < 50 or rest.sum() < 500:
                    continue
                for name, ng, nl, rel in VARIANTS:
                    e = err / (l + 0.05) if rel else err
                    acc.setdefault((d, k, name), []).append(excess(e, l, g, reg, rest, ng, nl))
    for key, v in acc.items():
        v = [x for x in v if np.isfinite(x)]
        if v:
            res.setdefault(key + (r["origin"],), []).append(float(np.mean(v)))

out("Measure 6 at scale: matched target |error| excess, scene means (reference: saturated light ring about -0.002)")
for d in DETS:
    out(f"  [{d}]  mask >= {meta[d]['threshold']}; {meta[d]['map']}")
    for k in ("region", "ring", "new"):
        for name, *_ in VARIANTS:
            cells = []
            for o in ("random", "outlier"):
                v = np.array(res.get((d, k, name, o), []))
                cells.append(f"{o} n={len(v):3d} median {np.median(v):+.4f} >0 {np.mean(v > 0) * 100:3.0f}% p {wilcoxon(v, alternative='greater').pvalue:.2g}"
                             if len(v) >= 5 else f"{o} n={len(v)}")
            out(f"    {k:6s} {name:28s} " + " | ".join(cells))

out("\nLocation on the context views (share within 24 px of the border: 34 % if uniform; depth percentile: 50 if typical, low = near)")
for d in DETS:
    out(f"  {d:13s} n={len(loc[d]['border']):3d}  border share median {np.median(loc[d]['border']) * 100:4.0f}%  "
        f"depth percentile median {np.median(loc[d]['depth_pct']):4.0f}")

out("\nAgreement: mean IoU of target masks (pairs with a union >= 150 px)")
for (a, c), v in iou.items():
    out(f"  {a:13s} x {c:13s} {np.mean(v):.3f}  (n={len(v)})")
(OUT / "round2_full_report.txt").write_text("\n".join(lines) + "\n")
