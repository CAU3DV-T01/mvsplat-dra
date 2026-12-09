"""Is the target error near a light region higher once edge contrast and brightness are matched?

The stage 5 ring excess compares the 12 px ring around the target's bright region with the rest of
the image. Rings around bright regions sit on strong edges, and any small misalignment gives a large
|error| on a strong edge, so part of the excess can come from contrast alone. Here every target
pixel is put in one of 30 strata (10 deciles of GT gradient magnitude x 3 tertiles of GT luminance,
computed per target); ring and rest are compared inside each stratum and the differences are
averaged with the ring pixel counts as weights.

Fixed before running: a localization clue exists if the matched excess is > 0 in changed scenes
(one-sided Wilcoxon, p < 0.05) and larger in changed than consistent scenes (one-sided Mann-Whitney,
p < 0.05), random scenes; outlier scenes are reported as a replication.

Usage:  python ring_contrast_check.py OUTPUTS_DIR
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, sobel
from scipy.stats import mannwhitneyu, wilcoxon

O = Path(sys.argv[1])
S3, S5 = O / "stage3_lighting", O / "stage5_lighting"
LUMA = np.array([0.299, 0.587, 0.114])
summ = {r["scene"]: r for r in csv.DictReader(open(S5 / "stage5_scene_summary.csv"))}
shape = {r["scene"]: r for r in csv.DictReader(open(S5 / "light_shape.csv"))}
lines = []


def out(s=""):
    print(s)
    lines.append(s)


rec = []
for s, r in summ.items():
    targets = [int(t) for t in shape[s].get("targets_with_bright", "").split()]
    if not targets:
        continue
    z, m5 = np.load(S3 / "internals" / f"{s}.npz"), np.load(S5 / "light_shape" / f"{s}.npz")
    ctx = [int(c) for c in z["context_index"]]
    raw, matched = [], []
    for t in targets:
        if t in ctx or f"t{t}_bright" not in m5.files:
            continue
        ti = list(z["target_index"]).index(t)
        b = m5[f"t{t}_bright"]
        dil = binary_dilation(b, iterations=12)
        ring, rest = dil & ~b, ~dil
        if ring.sum() < 50 or rest.sum() < 500:
            continue
        err = z["target_err"][ti].astype(np.float32)
        lum = (z["target_gt"][ti].astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
        grad = np.hypot(sobel(lum, 0), sobel(lum, 1))
        gq = np.digitize(grad, np.quantile(grad, np.linspace(0, 1, 11)[1:-1]))
        lq = np.digitize(lum, np.quantile(lum, [1 / 3, 2 / 3]))
        stratum = gq * 3 + lq
        diffs, weights = [], []
        for k in range(30):
            a, c = ring & (stratum == k), rest & (stratum == k)
            if a.sum() >= 5 and c.sum() >= 20:
                diffs.append(err[a].mean() - err[c].mean())
                weights.append(a.sum())
        if weights:
            raw.append(err[ring].mean() - err[rest].mean())
            matched.append(np.average(diffs, weights=weights))
    if matched:
        rec.append({"scene": s, "group": r["group"], "origin": r["origin"], "raw": np.mean(raw), "matched": np.mean(matched)})

out("Target ring |error| excess, raw and matched on edge contrast x brightness (scene medians)")
for origin in ("random", "outlier"):
    out(f"[{origin}]")
    for g in ("consistent", "mid", "changed", "not co-visible"):
        v = [x for x in rec if x["origin"] == origin and x["group"] == g]
        if len(v) < 3:
            continue
        mt = np.array([x["matched"] for x in v])
        out(f"  {g:15s} n={len(v):3d}  raw {np.median([x['raw'] for x in v]):+.4f}  matched {np.median(mt):+.4f}  "
            f"share matched > 0: {np.mean(mt > 0) * 100:.0f}%  Wilcoxon matched > 0: p {wilcoxon(mt, alternative='greater').pvalue:.3g}")
    a = [x["matched"] for x in rec if x["origin"] == origin and x["group"] == "changed"]
    b = [x["matched"] for x in rec if x["origin"] == origin and x["group"] == "consistent"]
    out(f"  changed > consistent (matched): Mann-Whitney p {mannwhitneyu(a, b, alternative='greater').pvalue:.3g}")
with open(S5 / "ring_contrast_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["scene", "group", "origin", "raw", "matched"])
    w.writeheader()
    w.writerows(rec)
(S5 / "ring_contrast_check.txt").write_text("\n".join(lines) + "\n")
