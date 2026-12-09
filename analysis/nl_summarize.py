"""Summary of a non-Lambertian method experiment: image metrics and region errors, paired against a reference variant.

Reads OUT_DIR/targets.csv and OUT_DIR/regions.csv (written by the nl_loop*.py scripts) and prints, per scene group
(random-origin scenes, outlier-origin scenes), for every variant:
  image metrics    mean over scenes of the per-scene mean over targets (PSNR, SSIM, LPIPS), paired difference to the
                   reference with a 95 % bootstrap interval over scenes and the share of scenes that improve
  region PSNR      per scene: -10 log10(sum of squared error / pixels) over the scene's targets inside the region
                   (scenes with fewer than MIN_PIX region pixels are left out), then the paired difference as above

Usage:  python analysis/nl_summarize.py OUT_DIR [--ref base] [--split 0|1] [--variants a,b,c]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--ref", default="base")
ap.add_argument("--split", type=int, default=-1)
ap.add_argument("--variants", default="")
ap.add_argument("--regions", default="all,nl,nlnew,lum,rest")
args = ap.parse_args()
OUT = Path(args.out_dir)
PROJ = Path(__file__).resolve().parent.parent
MIN_PIX = 500
rng = np.random.default_rng(0)

origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"))}
rows = list(csv.DictReader(open(OUT / "targets.csv")))
if args.split >= 0:
    rows = [r for r in rows if int(r["split"]) == args.split]
variants = [k[5:] for k in rows[0] if k.startswith("psnr_")]
if args.variants:
    variants = [v for v in args.variants.split(",") if v in variants]
if args.ref not in variants:
    variants = [args.ref] + variants
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def boot(d):
    d = np.asarray(d, float)
    if len(d) < 5:
        return np.nan, np.nan
    m = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return np.quantile(m, 0.025), np.quantile(m, 0.975)


# image metrics per scene
img = {m: defaultdict(lambda: defaultdict(list)) for m in ("psnr", "ssim", "lpips")}
for r in rows:
    for m in img:
        for v in variants:
            img[m][v][r["scene"]].append(float(r[f"{m}_{v}"]))
# region sums per scene
reg = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0])))  # region -> variant -> scene -> [n, sse, sae]
keep = {r["scene"] for r in rows}
for r in csv.DictReader(open(OUT / "regions.csv")):
    if r["scene"] in keep and r["variant"] in variants:
        a = reg[r["region"]][r["variant"]][r["scene"]]
        a[0] += int(r["n"])
        a[1] += float(r["sse"])
        a[2] += float(r["sae"])

for group in ("random", "outlier"):
    sc = sorted(s for s in keep if origin.get(s) == group)
    out(f"\n=== {group}-origin scenes (n = {len(sc)}){'' if args.split < 0 else f', split {args.split}'} ===")
    out("[image metrics]  variant: PSNR (difference to reference, 95 % interval, share of scenes better) | SSIM | LPIPS")
    for v in variants:
        p = np.array([np.mean(img["psnr"][v][s]) for s in sc])
        p0 = np.array([np.mean(img["psnr"][args.ref][s]) for s in sc])
        s_ = np.array([np.mean(img["ssim"][v][s]) for s in sc])
        s0 = np.array([np.mean(img["ssim"][args.ref][s]) for s in sc])
        l_ = np.array([np.mean(img["lpips"][v][s]) for s in sc])
        l0 = np.array([np.mean(img["lpips"][args.ref][s]) for s in sc])
        lo, hi = boot(p - p0)
        out(f"  {v:8s} PSNR {p.mean():6.3f} ({(p - p0).mean():+.3f}, {lo:+.3f} to {hi:+.3f}, {100 * (p > p0 + 1e-9).mean():3.0f} %)"
            f" | SSIM {s_.mean():.4f} ({(s_ - s0).mean():+.4f}) | LPIPS {l_.mean():.4f} ({(l_ - l0).mean():+.4f})")
    for rn in args.regions.split(","):
        if rn not in reg:
            continue
        ok = [s for s in sc if reg[rn][args.ref][s][0] >= MIN_PIX]
        if len(ok) < 5:
            continue
        share = np.mean([reg[rn][args.ref][s][0] / max(reg["all"][args.ref][s][0], 1) for s in ok])
        out(f"[region {rn}]  scenes {len(ok)}, mean share of pixels {100 * share:.1f} %: region PSNR (difference, 95 % interval, share better)")
        ps = lambda v: np.array([-10 * np.log10(max(reg[rn][v][s][1], 1e-12) / reg[rn][v][s][0]) for s in ok])  # noqa: E731
        p0 = ps(args.ref)
        for v in variants:
            p = ps(v)
            lo, hi = boot(p - p0)
            out(f"  {v:8s} {p.mean():6.3f} ({(p - p0).mean():+.3f}, {lo:+.3f} to {hi:+.3f}, {100 * (p > p0 + 1e-9).mean():3.0f} %)")

tag = "" if args.split < 0 else f"_split{args.split}"
(OUT / f"summary{tag}.txt").write_text("\n".join(lines) + "\n")
