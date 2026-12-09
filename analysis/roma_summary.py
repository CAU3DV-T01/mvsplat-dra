"""Summarize the RoMa checks: a critical look at NoPoSplat's overlap measure and a GT pose audit.

Usage:  python roma_summary.py STAGE2_DIR STAGE1_DIR
"""

import collections
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

D, S1 = Path(sys.argv[1]), Path(sys.argv[2])


def load(path):
    out = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        out[r["scene"]][(r["pair"], int(r["target"]))] = r
    return out


def num(r, k):
    try:
        return float(r.get(k, "nan"))
    except ValueError:
        return float("nan")


roma = load(D / "roma_outdoor.csv")
pairs = {r["scene"]: r for r in csv.DictReader(open(S1 / "pairs_test.csv"))}
per_target = [r for r in csv.DictReader(open(S1 / "per_target.csv"))]
scene_psnr = collections.defaultdict(list)
for r in per_target:
    scene_psnr[r["scene"]].append(float(r["psnr"]))
sel = list(csv.DictReader(open(D / "selection.csv")))
group_of = collections.defaultdict(set)
for s in sel:
    group_of[s["scene"]].add(s["group"])
scenes = sorted(roma)
kind = {sc: next(iter(roma[sc].values()))["kind"] for sc in scenes}
lr = {sc: roma[sc][("L-R", -1)] for sc in scenes}


def bin_tag(o):  # NoPoSplat src/misc/utils.py get_overlap_tag
    return "small" if 0.05 <= o <= 0.3 else "medium" if o <= 0.55 else "large" if o <= 0.8 else "ignore"


print(f"scenes with RoMa results: {len(scenes)} ({sum(k == 'selected' for k in kind.values())} selected, {sum(k == 'reference' for k in kind.values())} reference)\n")

print("1. How much does NoPoSplat's 0.005 threshold drive the overlap value?")
ov = {t: np.array([num(lr[s], f"overlap@{t}") for s in scenes]) for t in ("0.005", "0.05", "0.5")}
for t, v in ov.items():
    print(f"   threshold {t:>5}: overlap median {np.median(v):.3f}  [p10 {np.percentile(v, 10):.3f}, p90 {np.percentile(v, 90):.3f}]")
tags = {t: [bin_tag(o) for o in v] for t, v in ov.items()}
for t in ("0.05", "0.5"):
    same = np.mean([a == b for a, b in zip(tags["0.005"], tags[t])])
    print(f"   NoPoSplat bin unchanged between thresholds 0.005 and {t}: {same * 100:.0f}% of scenes; Spearman {spearmanr(ov['0.005'], ov[t])[0]:+.2f}")
print("   bin counts at 0.005:", dict(collections.Counter(tags["0.005"])), " at 0.5:", dict(collections.Counter(tags["0.5"])))

print("\n2. Direction asymmetry (NoPoSplat keeps the minimum of the two directions)")
mx = np.array([num(lr[s], "overlap_max_dir@0.005") for s in scenes])
print(f"   max minus min direction at 0.005: median {np.median(mx - ov['0.005']):.3f}, p90 {np.percentile(mx - ov['0.005'], 90):.3f}")

print("\n3. Relation to the official frustum overlap and to scene PSNR (reference scenes only, unbiased sample)")
ref = [s for s in scenes if kind[s] == "reference"]
psnr_ref = np.array([np.mean(scene_psnr[s]) for s in ref])
fr = np.array([float(pairs[s]["overlap"]) for s in ref])
for name, v in (("frustum overlap (official index)", fr),
                ("RoMa overlap @0.005 (NoPoSplat)", np.array([num(lr[s], "overlap@0.005") for s in ref])),
                ("RoMa overlap @0.5", np.array([num(lr[s], "overlap@0.5") for s in ref]))):
    print(f"   Spearman with scene PSNR, {name:34s}: {spearmanr(v, psnr_ref)[0]:+.2f}")
print(f"   Spearman frustum overlap vs RoMa overlap @0.005: {spearmanr(fr, [num(lr[s], 'overlap@0.005') for s in ref])[0]:+.2f}")

print("\n4. Target coverage by RoMa versus MVSplat's own depth-based 'inside a context frustum'")
pt = {(r["scene"], int(r["target"])): r for r in per_target}
cov, inside, tpsnr = [], [], []
for s in scenes:
    for (pair, t), r in roma[s].items():
        if pair == "T-coverage" and (s, t) in pt and pt[(s, t)]["target_is_context"] == "0":
            cov.append(num(r, "coverage@0.5"))
            inside.append(1 - float(pt[(s, t)]["outside_frusta_frac"]))
            tpsnr.append(float(pt[(s, t)]["psnr"]))
cov, inside, tpsnr = map(np.array, (cov, inside, tpsnr))
print(f"   targets: {len(cov)}; RoMa coverage @0.5 median {np.median(cov):.3f}; MVSplat inside-frustum median {np.median(inside):.3f}")
print(f"   Spearman with target PSNR: RoMa coverage {spearmanr(cov, tpsnr)[0]:+.2f}, MVSplat inside-frustum {spearmanr(inside, tpsnr)[0]:+.2f}")

print("\n5. GT pose audit: Sampson distance of RoMa matches to the dataset epipolar geometry (pixels, 256 x 256)")
worst = {}
for s in scenes:
    vals = [num(r, "sampson_med_px") for (pair, t), r in roma[s].items() if pair in ("L-R", "T-L", "T-R")]
    vals = [v for v in vals if not np.isnan(v)]
    worst[s] = max(vals) if vals else float("nan")
for thr in (0.5, 1.0, 2.0):
    for k in ("reference", "selected"):
        v = np.array([worst[s] for s in scenes if kind[s] == k])
        print(f"   worst-pair median Sampson > {thr} px: {k:9s} {np.mean(v > thr) * 100:5.1f}% of {len(v)} scenes")
by_group = collections.defaultdict(list)
for s in scenes:
    for g in group_of.get(s, {"(reference)"}):
        by_group[g].append(worst[s])
print("   share of scenes with worst-pair Sampson > 1 px, by group:")
for g in sorted(by_group):
    v = np.array(by_group[g])
    print(f"     {g:24s} {np.mean(v > 1) * 100:5.1f}% of {len(v)}")
flag = sorted((w, s) for s, w in worst.items() if w > 1)[::-1][:15]
print("   most inconsistent scenes:", [(s[:8], round(w, 2), sorted(group_of.get(s, {'ref'}))) for w, s in flag])

if (D / "roma_indoor.csv").exists():
    print("\n6. Weights sensitivity: outdoor versus indoor RoMa on the same scenes")
    ind = load(D / "roma_indoor.csv")
    common = sorted(set(ind) & set(roma))
    for key in ("overlap@0.005", "overlap@0.5"):
        a = np.array([num(roma[s][("L-R", -1)], key) for s in common])
        b = np.array([num(ind[s][("L-R", -1)], key) for s in common])
        print(f"   {key}: outdoor median {np.median(a):.3f}, indoor median {np.median(b):.3f}, median |diff| {np.median(np.abs(a - b)):.3f}, Spearman {spearmanr(a, b)[0]:+.2f}; same NoPoSplat bin {np.mean([bin_tag(x) == bin_tag(y) for x, y in zip(a, b)]) * 100:.0f}%")
    a = np.array([num(roma[s][("L-R", -1)], "sampson_med_px") for s in common])
    b = np.array([num(ind[s][("L-R", -1)], "sampson_med_px") for s in common])
    print(f"   L-R Sampson median: outdoor {np.nanmedian(a):.3f} px, indoor {np.nanmedian(b):.3f} px; Spearman {spearmanr(a, b, nan_policy='omit')[0]:+.2f}")
