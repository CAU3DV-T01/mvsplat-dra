"""Specular detector experiment, part 2: coverage on the anchors and the error test at scale.

Plan: notes/2026-10-14_next_experiment_specular_detectors.md (fixed before running). Inputs are the
maps written by specular_detectors_run_*.py: OUT/<detector>/<scene>.npz with ctx0, ctx1 and t<frame>,
each a 256 x 256 map in [0, 1]; OUT/<detector>/meta.json gives the mask threshold and runtime.

Anchors (measures 1-3)
  paper boxes      mean map inside / outside the box, share of box pixels in the mask (target view)
  luminance rule   on every anchor image: share of luminance-rule pixels (stage 5: Y >= 0.92, opening,
                   components >= 150 px) inside the mask, and share of mask pixels outside the rule
  decision         carried forward if the microwave box ratio >= 2 and >= 30 % of its pixels are in
                   the mask (type A is kept by taking the union with the luminance rule)
Scale (measure 6), targets of the 483 scenes (targets equal to a context frame excluded):
  matched excess   target |error| minus the rest, inside 30 strata of GT edge contrast x brightness
                   (as in ring_contrast_check.py), for the mask region, its 12 px ring, and the
                   'new' region = mask outside a 3 px dilation of the luminance rule (what the rule misses)
  fixed rule       an RGB clue for the non-Lambertian RQ exists if the new-region matched excess is
                   > 0 over random scenes (scene means, one-sided Wilcoxon p < 0.05) and has the same
                   sign in the outlier scenes
Coverage sample (measure 4): panels for 40 random-origin scenes (seed 0) plus an empty marking sheet.

Usage (mvsplat env):  python specular_detectors_analysis.py OUTPUTS_DIR
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation, binary_opening, label, sobel
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from skimage import measure  # noqa: E402

O = Path(sys.argv[1])
OUT = O / "specular_detectors"
DETS = [d for d in ("ura", "intrinsic") if (OUT / d / "meta.json").exists()]
LUMA = np.array([0.299, 0.587, 0.114])
PAPER = {"5fc4fbe044a044a1": (103, (115, 151, 58, 75), "countertop"), "d71d8269b397199e": (137, (1, 10, 54, 121), "microwave")}
TEAM = {"26245c3bf975cb44": 123, "ff20a3e943ea6d63": 122, "5206d9e5172df68f": 56, "eaa1d6038da0dcd2": 242}
summ = {r["scene"]: r for r in csv.DictReader(open(O / "stage5_lighting" / "stage5_scene_summary.csv"))}
lines = []


def out(s=""):
    print(s)
    lines.append(s)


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


meta = {d: json.load(open(OUT / d / "meta.json")) for d in DETS}
for d in DETS:
    out(f"{d}: threshold {meta[d]['threshold']} ({meta[d]['threshold_source']}); {meta[d]['n_images']} images, "
        f"{meta[d]['seconds_per_image']:.2f} s per image, peak GPU {meta[d]['peak_gpu_gb']:.2f} GB; map = {meta[d]['map']}")

# Anchors -------------------------------------------------------------------------------------
out("\nMeasure 1: paper boxes (target view)")
decision = {}
for d in DETS:
    for s, (t, (x, y, w, h), name) in PAPER.items():
        mp = np.load(OUT / d / f"{s}.npz")[f"t{t}"].astype(np.float32)
        box = np.zeros_like(mp, bool)
        box[y:y + h, x:x + w] = True
        ratio = mp[box].mean() / max(mp[~box].mean(), 1e-6)
        share = (mp[box] >= meta[d]["threshold"]).mean()
        out(f"  {d:9s} {name:10s} box/outside {ratio:5.2f}  box pixels in mask {share * 100:5.1f}%")
        if name == "microwave":
            decision[d] = ratio >= 2 and share >= 0.3
out("\nMeasure 3: agreement with the luminance rule on the anchor images (2 contexts + targets of the 6 scenes)")
for d in DETS:
    tot_b = hit_b = tot_m = out_m = 0
    for s in list(PAPER) + list(TEAM):
        z, mz = internals(s), np.load(OUT / d / f"{s}.npz")
        for key, img in images(z):
            b, m = bright(img), mz[key].astype(np.float32) >= meta[d]["threshold"]
            tot_b, hit_b, tot_m, out_m = tot_b + b.sum(), hit_b + (b & m).sum(), tot_m + m.sum(), out_m + (m & ~b).sum()
    out(f"  {d:9s} luminance-rule pixels inside the mask {hit_b / max(tot_b, 1) * 100:5.1f}%   mask pixels outside the rule {out_m / max(tot_m, 1) * 100:5.1f}%  (mask covers {tot_m} px)")
out("\nDecision (microwave box ratio >= 2 and >= 30 % of box pixels): " + ", ".join(f"{d} {'carried forward' if decision[d] else 'not carried forward'}" for d in DETS))

# Scale ---------------------------------------------------------------------------------------
out("\nMeasure 6: matched target |error| excess (edge contrast x brightness), scene means")
rows = []
for s, r in summ.items():
    z = internals(s)
    ctx = [int(c) for c in z["context_index"]]
    per = {d: {"region": [], "ring": [], "new": [], "frac": [], "new_frac": []} for d in DETS}
    for ti, t in enumerate(z["target_index"]):
        t = int(t)
        if t in ctx:
            continue
        gt, err = z["target_gt"][ti], z["target_err"][ti].astype(np.float32)
        b = bright(gt)
        for d in DETS:
            m = np.load(OUT / d / f"{s}.npz")[f"t{t}"].astype(np.float32) >= meta[d]["threshold"]
            new = m & ~binary_dilation(b, iterations=3)
            per[d]["frac"].append(m.mean())
            per[d]["new_frac"].append(new.mean())
            if m.sum() < 150:
                continue
            dil = binary_dilation(m, iterations=12)
            ring, rest = dil & ~m, ~dil
            if ring.sum() < 50 or rest.sum() < 500:
                continue
            per[d]["region"].append(matched_excess(err, gt, m, rest))
            per[d]["ring"].append(matched_excess(err, gt, ring, rest))
            if new.sum() >= 150:
                per[d]["new"].append(matched_excess(err, gt, new, ~binary_dilation(m | b, iterations=12)))
    rec = {"scene": s, "origin": r["origin"], "group": r["group"]}
    for d in DETS:
        for k, v in per[d].items():
            v = [x for x in v if np.isfinite(x)]
            rec[f"{d}_{k}"] = float(np.mean(v)) if v else np.nan
    rows.append(rec)
with open(OUT / "scene_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for d in DETS:
    out(f"  [{d}]")
    for origin in ("random", "outlier"):
        sel = [x for x in rows if x["origin"] == origin]
        cov = np.array([x[f"{d}_frac"] for x in sel])
        newcov = np.array([x[f"{d}_new_frac"] for x in sel])
        out(f"    {origin:8s} targets' mask area: median {np.nanmedian(cov) * 100:.2f}% of the image; outside the luminance rule {np.nanmedian(newcov) * 100:.2f}%")
        for k in ("region", "ring", "new"):
            v = np.array([x[f"{d}_{k}"] for x in sel if np.isfinite(x[f"{d}_{k}"])])
            if len(v) >= 5:
                out(f"      {k:7s} n={len(v):3d}  median {np.median(v):+.4f}  mean {v.mean():+.4f}  share > 0: {np.mean(v > 0) * 100:3.0f}%  "
                    f"Wilcoxon > 0: p {wilcoxon(v, alternative='greater').pvalue:.3g}")
out("  reference (ring_contrast_check.py): saturated-light ring, random changed scenes, matched median -0.0023")

# Coverage sample panels --------------------------------------------------------------------------
rng = np.random.default_rng(0)
pool = sorted(s for s, r in summ.items() if r["origin"] == "random")
sample = sorted(rng.choice(pool, 40, replace=False))
pdir = OUT / "panels"
pdir.mkdir(exist_ok=True)
colors = {"luminance": "#F2B705", "ura": "#00B8D9", "intrinsic": "#E5007E"}
for s in sample:
    z = internals(s)
    keys = [k for k, _ in images(z)]
    imgs = dict(images(z))
    fig, ax = plt.subplots(1 + len(DETS), len(keys), figsize=(3 * len(keys), 3 * (1 + len(DETS))))
    for c, k in enumerate(keys):
        ax[0, c].imshow(imgs[k].transpose(1, 2, 0))
        for ct in measure.find_contours(bright(imgs[k]).astype(float), 0.5):
            ax[0, c].plot(ct[:, 1], ct[:, 0], color=colors["luminance"], lw=1.2)
        ax[0, c].set_title(f"{k} + luminance rule", fontsize=9)
        for rr, d in enumerate(DETS, start=1):
            mp = np.load(OUT / d / f"{s}.npz")[k].astype(np.float32)
            ax[rr, c].imshow(imgs[k].transpose(1, 2, 0))
            ax[rr, c].imshow(np.ma.masked_less(mp, meta[d]["threshold"]), cmap="cool", alpha=0.55, vmin=0, vmax=1)
            ax[rr, c].set_title(f"{k} + {d} mask", fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle(f"{s}  ({summ[s]['group']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(pdir / f"{s}.png", dpi=80)
    plt.close(fig)
with open(OUT / "coverage_marking_sheet.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["scene"] + [f"{d}_{q}" for d in DETS for q in ("flags_visible_reflections_and_lights(yes/partly/no)", "flags_non_reflections(yes/partly/no)")])
    for s in sample:
        w.writerow([s] + [""] * (2 * len(DETS)))
out(f"\nMeasure 4: {len(sample)} panels in {pdir}, marking sheet coverage_marking_sheet.csv")
(OUT / "analysis_report.txt").write_text("\n".join(lines) + "\n")
