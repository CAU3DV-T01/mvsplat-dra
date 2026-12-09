"""Does MVSplat's own depth distribution show the light-shape pattern? (exploratory, official pairs)

The mechanism we proposed for case 3 (light region whose shape differs between the contexts):
  1. the raw matching evidence near the light has two competing depths   -> raw_h2 high
  2. the cost-volume U-Net keeps the split                               -> pdf_h2, pdf_secondary high
  3. the softmax average lands between the modes                         -> |coarse - wta| high
  4. the two context views then disagree about the 3D point             -> |depth inconsistency| high
If the mechanism is right, all four steps should be stronger in 'changed' scenes than in
'consistent' scenes, near the light (region and 3-cell ring) relative to the rest of the same view.

Fixed before looking at these numbers (the stage 5 report already showed ring medians of five of
these signals, so this is exploratory, not a confirmatory test):
  cells       64 x 64, only cells whose final point lands inside the other view (stage 4 covis)
  masks       region = stage 5 bright region reduced to 64 x 64; ring = 3-cell dilation minus region;
              rest = outside the dilation. Views with < 150 bright pixels, < 5 region/ring cells or
              < 50 rest cells are skipped.
  value       excess = mean in mask - mean in rest, per view; scene value = mean over its views
  primary     random scenes (stage 2 reference sample), changed vs consistent, one-sided Mann-Whitney
              (changed > consistent), Holm over the 6 signals x 2 masks; outlier scenes = replication
  viewpoint   changed scenes have about 3x the baseline/depth of consistent ones, so each comparison
              is repeated as OLS: excess ~ changed + log(baseline/depth) + rotation
  dose        Spearman of IoU (all scenes with a defined IoU) with the excess, after removing the
              linear effect of log(baseline/depth) and rotation from both ranks

Usage:  python depth_pdf_patterns.py OUTPUTS_DIR   (reads stage1_re10k, stage2_re10k, stage3_lighting,
        stage4_lighting, stage5_lighting; writes stage5_lighting/depth_pdf_patterns.txt and .csv)
"""

import collections
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.stats import mannwhitneyu, rankdata, spearmanr

O = Path(sys.argv[1])
S3, S4, S5 = O / "stage3_lighting", O / "stage4_lighting", O / "stage5_lighting"
SIGNALS = {
    "raw_h2": "1 raw evidence: second peak height (z)",
    "pdf_h2": "2 U-Net pdf: second peak height (z)",
    "pdf_secondary": "2 U-Net pdf: mass > 4 bins from the mode",
    "unet_override": "3 |softmax average - raw argmax| (bins)",
    "pdf_spread": "2 U-Net pdf: 1 - max probability",
    "abs_inconsistency": "4 |cross-view depth inconsistency|",
}

summary = {r["scene"]: r for r in csv.DictReader(open(S5 / "stage5_scene_summary.csv"))}
lines = []


def out(s=""):
    print(s)
    lines.append(s)


rows = []
for s, r in summary.items():
    z3, z4 = np.load(S3 / "internals" / f"{s}.npz"), np.load(S4 / "internals" / f"{s}.npz")
    m5 = np.load(S5 / "light_shape" / f"{s}.npz")
    rec = {"scene": s, "group": r["group"], "origin": r["origin"], "iou": float(r["iou"]) if r["iou"] not in ("", "nan") else np.nan,
           "bd": float(r["baseline_over_depth"]), "rot": float(r["rotation_deg"])}
    per_view = collections.defaultdict(list)
    for v, tag in enumerate("LR"):
        b = m5[f"bright_{tag}"]
        if b.sum() < 150:
            continue
        b64 = b.reshape(64, 4, 64, 4).any((1, 3))
        covis = z4["covis"][v] > 0
        dil = binary_dilation(b64, iterations=3)
        masks = {"region": b64 & covis, "ring": dil & ~b64 & covis}
        rest = ~dil & covis
        if rest.sum() < 50:
            continue
        inc = np.abs(z3["depth_inconsistency"][v].astype(np.float32)).reshape(64, 4, 64, 4).transpose(0, 2, 1, 3).reshape(64, 64, 16)
        with np.errstate(all="ignore"):
            inc = np.nanmedian(inc, axis=2) if np.isfinite(inc).any() else np.full((64, 64), np.nan)
        sig = {"raw_h2": z4["raw_h2"][v], "pdf_h2": z4["pdf_h2"][v], "pdf_secondary": z3["pdf_secondary"][v],
               "unet_override": np.abs(z4["coarse"][v].astype(np.float32) - z4["wta"][v].astype(np.float32)),
               "pdf_spread": 1 - z3["pdf_max"][v].astype(np.float32), "abs_inconsistency": inc}
        for mname, m in masks.items():
            if m.sum() < 5:
                continue
            for k, x in sig.items():
                x = x.astype(np.float32)
                with np.errstate(all="ignore"):
                    a, c = np.nanmean(x[m]), np.nanmean(x[rest])
                if np.isfinite(a) and np.isfinite(c):
                    per_view[f"{k}|{mname}"].append(a - c)
    for key, vals in per_view.items():
        rec[key] = float(np.mean(vals))
    rows.append(rec)

keys = [f"{k}|{m}" for m in ("ring", "region") for k in SIGNALS]
with open(S5 / "depth_pdf_patterns.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["scene", "group", "origin", "iou", "bd", "rot"] + keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in w.fieldnames})


def vals(key, group, origin):
    return np.array([r[key] for r in rows if r["group"] == group and r["origin"] == origin and np.isfinite(r.get(key, np.nan))])


def holm(ps):
    order, adj, running = np.argsort(ps), np.zeros(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def ols(key, origin):
    """excess ~ changed + log(b/d) + rotation over changed and consistent scenes of one origin."""
    sel = [r for r in rows if r["origin"] == origin and r["group"] in ("changed", "consistent") and np.isfinite(r.get(key, np.nan)) and np.isfinite(r["bd"])]
    y = np.array([r[key] for r in sel])
    X = np.stack([np.ones(len(sel)), [r["group"] == "changed" for r in sel], np.log(np.clip([r["bd"] for r in sel], 1e-3, None)),
                  [r["rot"] for r in sel]], 1).astype(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    s2 = ((y - X @ beta) ** 2).sum() / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return beta[1], beta[1] / se[1]


def partial_spearman(key, origin):
    sel = [r for r in rows if r["origin"] == origin and np.isfinite(r["iou"]) and np.isfinite(r.get(key, np.nan)) and np.isfinite(r["bd"])]
    if len(sel) < 20:
        return np.nan, len(sel)
    C = np.stack([np.ones(len(sel)), rankdata([np.log(max(r["bd"], 1e-3)) for r in sel]), rankdata([r["rot"] for r in sel])], 1)
    res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]  # noqa: E731
    return spearmanr(res(rankdata([r["iou"] for r in sel])), res(rankdata([r[key] for r in sel])))[0], len(sel)


out("Depth distribution near the light: excess = mean near the light - mean in the rest of the same view")
out("Prediction of the mechanism: changed > consistent for every signal (positive OLS t, negative IoU correlation)\n")
for origin in ("random", "outlier"):
    out(f"[{origin} scenes]" + ("  primary; Holm over the 12 rows" if origin == "random" else "  replication"))
    out(f"  {'signal':48s} {'mask':6s} {'consistent':>17s} {'mid':>10s} {'changed':>17s} {'not co-vis':>10s}  {'p (MWU)':>8s} {'Holm':>6s}  {'OLS t (b/d, rot)':>16s}  {'IoU rho | b/d,rot':>18s}")
    ps, body = [], []
    for key in keys:
        k, m = key.split("|")
        a, b = vals(key, "changed", origin), vals(key, "consistent", origin)
        p = mannwhitneyu(a, b, alternative="greater").pvalue if len(a) > 2 and len(b) > 2 else np.nan
        ps.append(p)
        _, t = ols(key, origin)
        rho, n_rho = partial_spearman(key, origin)
        mid, ncv = vals(key, "mid", origin), vals(key, "not co-visible", origin)
        body.append((SIGNALS[k], m, f"{np.median(b):+.3f} (n={len(b):3d})", f"{np.median(mid):+.3f}" if len(mid) else "",
                     f"{np.median(a):+.3f} (n={len(a):3d})", f"{np.median(ncv):+.3f}" if len(ncv) else "", p, t, rho))
    adj = holm(np.nan_to_num(ps, nan=1.0))
    for (name, m, cb, cm, ca, cn, p, t, rho), h in zip(body, adj):
        out(f"  {name:48s} {m:6s} {cb:>17s} {cm:>10s} {ca:>17s} {cn:>10s}  {p:8.3g} {h if origin == 'random' else np.nan:6.3g}  {t:+16.2f}  {rho:+18.2f}")
    out()

out("Is the light ring worse than the rest at all? share of scenes with ring excess > 0 (random scenes)")
for k in SIGNALS:
    cells = []
    for g in ("consistent", "mid", "changed"):
        v = vals(f"{k}|ring", g, "random")
        cells.append(f"{g} {np.mean(v > 0) * 100:4.0f}%")
    out(f"  {SIGNALS[k]:48s} " + " | ".join(cells))
(S5 / "depth_pdf_patterns.txt").write_text("\n".join(lines) + "\n")

# Step 3 in its literal form, |softmax average - mode of the final pdf| (the average lands between two
# modes), is not stored in stage 3/4; oracle_pairs.py records it for the official pair (same cells:
# covisible 64 x 64, same bright region rule). Added after the table above was seen.
ORP = O / "oracle_pairs" / "pairs.csv"
if ORP.exists():
    off = {r["scene"]: r for r in csv.DictReader(open(ORP)) if r["official"] == "1"}
    out("\nStep 3, literal: |softmax average - pdf mode| (bins) and pdf secondary mass, official pairs (oracle_pairs.py)")
    for origin in ("random", "outlier"):
        for k in ("shift", "sec"):
            for m in ("ring", "region"):
                v = collections.defaultdict(list)
                for s, r in off.items():
                    if s not in summary or summary[s]["origin"] != origin:
                        continue
                    ex = [float(r[f"{k}_{m}_{t}"]) - float(r[f"{k}_rest_{t}"]) for t in "LR" if r[f"{k}_{m}_{t}"] not in ("",) and r[f"{k}_rest_{t}"] not in ("",)]
                    if ex:
                        v[summary[s]["group"]].append(np.mean(ex))
                a, b = np.array(v["changed"]), np.array(v["consistent"])
                p = mannwhitneyu(a, b, alternative="greater").pvalue if len(a) > 2 and len(b) > 2 else np.nan
                out(f"  [{origin}] {k:5s} {m:6s} consistent {np.median(b):+.3f} (n={len(b)}) | mid {np.median(v['mid']):+.3f} | "
                    f"changed {np.median(a):+.3f} (n={len(a)})  p (changed > consistent) {p:.3g}")
    (S5 / "depth_pdf_patterns.txt").write_text("\n".join(lines) + "\n")
