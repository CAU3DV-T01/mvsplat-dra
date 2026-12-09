"""Stage 5, part 2: does a light region whose shape changes between the contexts break the rendering?

Scene groups (from stage5_light_shape.py, mean of the defined IoUs of L->R and R->L):
  consistent  IoU >= 0.7     changed  IoU < 0.4     mid  0.4 <= IoU < 0.7
  not co-visible  bright region present but its overlap is undefined    none  no bright region
Per target with a bright region of >= 150 px in its GT (targets equal to a context frame excluded):
  ring = bright region dilated by 12 px minus the region; rest = everything outside the dilation
  err_ring_excess   = mean |error| in ring - mean |error| in rest   (stage 3 maps)
  lpips_ring_excess = the same for the spatial LPIPS map
  disp_ring_excess  = share of RoMa-confident ring pixels displaced > 2 px minus the same share in rest
Per context view with a bright region (64 x 64 cells, cells whose final point is visible in the
other view): ring excess of the cost-volume signals of stage 4 (raw_h2, pdf_h2, |coarse - wta|,
|fine - coarse|, |cross-view depth inconsistency|).
Primary hypotheses, fixed before looking at any result (scene-level means, one-sided Mann-Whitney U,
changed > consistent, Holm-adjusted over the three):
  P1 err_ring_excess   P2 lpips_ring_excess   P3 context ring excess of |coarse - wta|
Everything else is exploratory. Robustness checks added after seeing the primary results (so they are
not pre-registered): the same comparison within the random scenes and within the outlier scenes of the
viewer (stage 2 selection), and the ring-to-rest error ratio, which does not grow with the error level of
the whole image the way the difference does.

Usage:  python stage5_analysis.py STAGE5_DIR STAGE4_DIR STAGE3_DIR STAGE1_DIR STAGE2_DIR
"""

import collections
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.stats import mannwhitneyu, spearmanr

S5, S4, S3, S1, S2 = (Path(p) for p in sys.argv[1:6])

# Expected PSNR from viewpoint difficulty (same construction as select_outliers.py).
pairs = {r["scene"]: r for r in csv.DictReader(open(S1 / "pairs_test.csv"))}
pt = list(csv.DictReader(open(S1 / "per_target.csv")))
dmed = collections.defaultdict(list)
for r in pt:
    dmed[r["scene"]].append(float(r["depth_median"]))
bd_of = {s: float(pairs[s]["translation"]) / np.nanmedian(v) for s, v in dmed.items()}
psnr_all = np.array([float(r["psnr"]) for r in pt])
x_all = np.log(np.clip([bd_of[r["scene"]] for r in pt], 1e-3, None))
edges = np.quantile(x_all, np.linspace(0, 1, 21))
bin_med = np.array([np.median(psnr_all[np.clip(np.digitize(x_all, edges[1:-1]), 0, 19) == i]) for i in range(20)])
resid = {(r["scene"], int(r["target"])): p - bin_med[np.clip(np.digitize(x, edges[1:-1]), 0, 19)] for r, p, x in zip(pt, psnr_all, x_all)}


def group_of(row):
    vals = []
    for k in ("iou_LtoR", "iou_RtoL"):
        try:
            v = float(row.get(k, "nan"))
        except ValueError:
            v = np.nan
        if np.isfinite(v):
            vals.append(v)
    has_bright = float(row["bright_L"]) > 0 or float(row["bright_R"]) > 0
    if not has_bright:
        return "none", np.nan
    if not vals:
        return "not co-visible", np.nan
    m = float(np.mean(vals))
    return ("consistent" if m >= 0.7 else "changed" if m < 0.4 else "mid"), m


rows = list(csv.DictReader(open(S5 / "light_shape.csv")))
scene_rec = {}
for row in rows:
    s = row["scene"]
    g, iou = group_of(row)
    rec = {"group": g, "iou": iou, "bd": bd_of.get(s, np.nan), "rot": float(pairs[s]["rotation_deg"]), "targets": [], "ctx": []}
    z3 = np.load(S3 / "internals" / f"{s}.npz")
    m5 = np.load(S5 / "light_shape" / f"{s}.npz")
    ctx_idx = [int(c) for c in z3["context_index"]]
    for t in (int(x) for x in row.get("targets_with_bright", "").split()):
        if t in ctx_idx or f"t{t}_bright" not in m5.files:
            continue
        ti = list(z3["target_index"]).index(t)
        b = m5[f"t{t}_bright"]
        dil = binary_dilation(b, iterations=12)
        ring, rest = dil & ~b, ~dil
        if ring.sum() < 50 or rest.sum() < 500:
            continue
        err, lp = z3["target_err"][ti].astype(np.float32), z3["target_lpips"][ti].astype(np.float32)
        disp, conf = m5[f"t{t}_disp"].astype(np.float32), m5[f"t{t}_cert"].astype(np.float32) > 0.5
        dr, dd = disp[ring & conf], disp[rest & conf]
        rec["targets"].append({
            "err_ring_excess": err[ring].mean() - err[rest].mean(),
            "err_ring_ratio": err[ring].mean() / max(err[rest].mean(), 1e-6),
            "lpips_ring_excess": lp[ring].mean() - lp[rest].mean(),
            "disp_ring_excess": (np.mean(dr > 2) - np.mean(dd > 2)) if len(dr) >= 10 and len(dd) >= 10 else np.nan,
            "psnr_residual": resid.get((s, t), np.nan),
        })
    z4 = np.load(S4 / "internals" / f"{s}.npz")
    for v, tag in enumerate("LR"):
        b = m5[f"bright_{tag}"]
        if b.sum() < 150:
            continue
        b64 = b.reshape(64, 4, 64, 4).any((1, 3))
        ring = binary_dilation(b64, iterations=3) & ~b64
        covis = z4["covis"][v] > 0
        inc = np.abs(z3["depth_inconsistency"][v].astype(np.float32)).reshape(64, 4, 64, 4)
        inc = np.nanmedian(inc.transpose(0, 2, 1, 3).reshape(64, 64, 16), axis=2) if np.isfinite(inc).any() else np.full((64, 64), np.nan)
        sig = {"raw_h2": z4["raw_h2"][v].astype(np.float32), "pdf_h2": z4["pdf_h2"][v].astype(np.float32),
               "unet_override": np.abs(z4["coarse"][v].astype(np.float32) - z4["wta"][v].astype(np.float32)),
               "refine_shift": np.abs(z4["fine"][v].astype(np.float32) - z4["coarse"][v].astype(np.float32)), "abs_inconsistency": inc}
        r_m, o_m = ring & covis, ~binary_dilation(b64, iterations=3) & covis
        if r_m.sum() < 10 or o_m.sum() < 50:
            continue
        rec["ctx"].append({k: np.nanmean(x[r_m]) - np.nanmean(x[o_m]) for k, x in sig.items()})
    scene_rec[s] = rec

groups = ("consistent", "mid", "changed", "not co-visible", "none")
print("Scenes per group:", {g: sum(r["group"] == g for r in scene_rec.values()) for g in groups})
print("Scenes per group with >= 1 analysed target:", {g: sum(r["group"] == g and len(r["targets"]) > 0 for r in scene_rec.values()) for g in groups})


def scene_values(key, source="targets", group=None):
    out = []
    for s, r in scene_rec.items():
        if group is not None and r["group"] != group:
            continue
        vals = [x[key] for x in r[source] if np.isfinite(x[key])]
        if vals:
            out.append((s, float(np.mean(vals))))
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.zeros(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


print("\nPrimary tests (scene-level means; one-sided Mann-Whitney U, changed > consistent)")
prim = [("P1 target ring |error| excess", "err_ring_excess", "targets"),
        ("P2 target ring LPIPS excess", "lpips_ring_excess", "targets"),
        ("P3 context ring |coarse - wta| excess", "unet_override", "ctx")]
ps, lines = [], []
for name, key, src in prim:
    a = np.array([v for _, v in scene_values(key, src, "changed")])
    b = np.array([v for _, v in scene_values(key, src, "consistent")])
    p = mannwhitneyu(a, b, alternative="greater").pvalue if len(a) and len(b) else np.nan
    ps.append(p)
    lines.append(f"  {name:38s} changed median {np.median(a) if len(a) else np.nan:+.4f} (n={len(a)})  consistent median {np.median(b) if len(b) else np.nan:+.4f} (n={len(b)})  p {p:.3g}")
for line, a in zip(lines, holm(np.nan_to_num(ps, nan=1.0))):
    print(line + f"  Holm {a:.3g}")

print("\nExploratory: all groups (scene-level medians)")
keys = [("err_ring_excess", "targets"), ("lpips_ring_excess", "targets"), ("disp_ring_excess", "targets"), ("psnr_residual", "targets"),
        ("raw_h2", "ctx"), ("pdf_h2", "ctx"), ("unet_override", "ctx"), ("refine_shift", "ctx"), ("abs_inconsistency", "ctx")]
for key, src in keys:
    cells = []
    for g in groups:
        v = [x for _, x in scene_values(key, src, g)]
        cells.append(f"{g} {np.median(v) if v else np.nan:+.3f} (n={len(v)})")
    print(f"  {key:18s} " + " | ".join(cells))

print("\nExploratory: dose-response and viewpoint")
sv = [(scene_rec[s]["iou"], v, scene_rec[s]["bd"], scene_rec[s]["rot"]) for s, v in scene_values("err_ring_excess") if np.isfinite(scene_rec[s]["iou"])]
if len(sv) > 10:
    iou, ex, bd, rot = map(np.array, zip(*sv))
    print(f"  Spearman(overlap IoU, ring |error| excess) {spearmanr(iou, ex)[0]:+.2f} (n={len(iou)}, p {spearmanr(iou, ex)[1]:.2g})")
    print(f"  Spearman(baseline/depth, ring |error| excess) {spearmanr(bd, ex)[0]:+.2f}; Spearman(rotation, excess) {spearmanr(rot, ex)[0]:+.2f}")
    print(f"  Spearman(overlap IoU, baseline/depth) {spearmanr(iou, bd)[0]:+.2f}; Spearman(overlap IoU, rotation) {spearmanr(iou, rot)[0]:+.2f}")
    sel = (iou < 0.4) | (iou >= 0.7)
    if sel.sum() > 10:
        ch, lb = (iou[sel] < 0.4).astype(float), np.log(np.clip(bd[sel], 1e-3, None))
        lb = lb - lb.mean()
        X = np.stack([np.ones(sel.sum()), ch, lb, ch * lb], 1)
        y = ex[sel]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        s2 = ((y - X @ beta) ** 2).sum() / max(len(y) - 4, 1)
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
        print("  OLS ring |error| excess ~ changed + log(b/d) + changed x log(b/d) (changed vs consistent scenes):")
        for n_, b_, e_ in zip(["intercept", "changed", "log b/d", "changed x log b/d"], beta, se):
            print(f"    {n_:20s} {b_:+.4f} (se {e_:.4f}, t {b_ / e_ if e_ > 0 else np.nan:+.2f})")

print("\nRobustness (added after the primary results): random scenes vs outlier scenes of the viewer")
sel = collections.defaultdict(set)
for r in csv.DictReader(open(S2 / "selection.csv")):
    sel[r["scene"]].add(r["group"])
origin = {s: "outlier" if sel.get(s) and sel[s] != {"g0_reference"} else "random" for s in scene_rec}
print("  group sizes:", {g: dict(collections.Counter(origin[s] for s, r in scene_rec.items() if r["group"] == g)) for g in groups})
for o in ("random", "outlier"):
    print(f"  [{o}]")
    for key, alt in (("err_ring_excess", "greater"), ("err_ring_ratio", "greater"), ("lpips_ring_excess", "greater"), ("psnr_residual", "less")):
        a = np.array([v for s, v in scene_values(key, "targets", "changed") if origin[s] == o])
        b = np.array([v for s, v in scene_values(key, "targets", "consistent") if origin[s] == o])
        cells = " | ".join(f"{g} {np.median(v):+.4f}" for g in ("consistent", "mid", "changed", "not co-visible")
                           for v in [np.array([x for s, x in scene_values(key, "targets", g) if origin[s] == o])] if len(v))
        print(f"    {key:18s} {cells}  (n changed {len(a)}, consistent {len(b)}; one-sided p, changed {'>' if alt == 'greater' else '<'} consistent: {mannwhitneyu(a, b, alternative=alt).pvalue:.3g})")
    sv = [(scene_rec[s]["iou"], v) for s, v in scene_values("err_ring_excess") if origin[s] == o and np.isfinite(scene_rec[s]["iou"])]
    iou, ex = map(np.array, zip(*sv))
    print(f"    Spearman(overlap IoU, ring |error| excess) {spearmanr(iou, ex)[0]:+.2f} (n={len(iou)}, p {spearmanr(iou, ex)[1]:.2g})")

with open(S5 / "stage5_scene_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["scene", "group", "origin", "iou", "baseline_over_depth", "rotation_deg", "n_targets", "err_ring_excess", "err_ring_ratio", "lpips_ring_excess", "disp_ring_excess", "psnr_residual", "unet_override_ring_excess"])
    for s, r in scene_rec.items():
        m = lambda k, src="targets": np.mean([x[k] for x in r[src] if np.isfinite(x[k])]) if any(np.isfinite(x[k]) for x in r[src]) else np.nan  # noqa: E731
        w.writerow([s, r["group"], origin[s], r["iou"], r["bd"], r["rot"], len(r["targets"]), m("err_ring_excess"), m("err_ring_ratio"), m("lpips_ring_excess"), m("disp_ring_excess"), m("psnr_residual"), m("unet_override", "ctx")])
print(f"\nscene summary written to {S5 / 'stage5_scene_summary.csv'}")
