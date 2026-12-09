"""Stage 3 (lighting study), part 3: test the lighting hypothesis on regions the team annotated.

Inputs: one or more JSON files exported from viewer.html ("Export JSON"), the stage 3 internals,
and the stage 1 tables. For every annotated box:
  * on context L or R: mean of each internal signal inside the box versus the rest of the same
    view, both restricted to pixels that project inside the other context view (co-visible by
    frustum). Signals: pdf_max, pdf_secondary, raw_second_ratio, raw_override (64 x 64), and
    refine_delta, |depth_inconsistency| (256 x 256).
  * on GT: mean |error| and LPIPS inside the box and in a ring around it (box enlarged by 50 %
    of its size, minus the box) versus the rest of the image.
Then, per lighting case (1, 2, 3): Wilcoxon signed-rank tests of inside - outside, and an
ordinary least squares fit  outcome ~ case + log(baseline / depth) + case x log(baseline / depth)
for the GT-box error, so the case effect is measured at equal viewpoint difficulty.

Primary hypotheses, fixed before seeing the team's labels (everything else is exploratory and
is reported with Holm-adjusted p-values across all tests run):
  P1  case 3 context boxes: pdf_secondary inside > outside (split depth distribution).
  P2  case 3 GT boxes: ring error > rest of the image (distortion around the lighting region).
  P3  ring error minus rest is larger for case 3 than case 2 at equal log(baseline / depth).

Usage (from MVSplat/):  python ../analysis/stage3_region_tests.py STAGE3_DIR STAGE1_DIR LABELS.json [...]
"""

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kruskal, wilcoxon

D, S1 = Path(sys.argv[1]), Path(sys.argv[2])
label_files = [Path(p) for p in sys.argv[3:]]
SIG64 = ("pdf_max", "pdf_secondary", "raw_second_ratio", "raw_override")
SIG256 = ("refine_delta", "abs_depth_inconsistency")

pairs = {r["scene"]: r for r in csv.DictReader(open(S1 / "pairs_test.csv"))}
depth_med = collections.defaultdict(list)
for r in csv.DictReader(open(S1 / "per_target.csv")):
    depth_med[r["scene"]].append(float(r["depth_median"]))


def box_mask(b, n):
    m = np.zeros((n, n), bool)
    x0, y0 = int(np.floor(b["x0"] * n)), int(np.floor(b["y0"] * n))
    x1, y1 = max(int(np.ceil(b["x1"] * n)), x0 + 1), max(int(np.ceil(b["y1"] * n)), y0 + 1)
    m[y0:y1, x0:x1] = True
    return m


def ring_mask(b, n, grow=0.5):
    w, h = b["x1"] - b["x0"], b["y1"] - b["y0"]
    big = {"x0": max(b["x0"] - grow * w / 2, 0), "y0": max(b["y0"] - grow * h / 2, 0),
           "x1": min(b["x1"] + grow * w / 2, 1), "y1": min(b["y1"] + grow * h / 2, 1)}
    return box_mask(big, n) & ~box_mask(b, n)


rows = []
for lf in label_files:
    data = json.load(open(lf))
    for item_id, rec in data["items"].items():
        scene, target = item_id.split(":")
        case = rec.get("lightcase", "")
        boxes = rec.get("boxes", [])
        if not boxes or case in ("", "none") or not (D / "internals" / f"{scene}.npz").exists():
            continue
        z = np.load(D / "internals" / f"{scene}.npz")
        bd = float(pairs[scene]["translation"]) / np.nanmedian(depth_med[scene])
        for b in boxes:
            row = {"reviewer": data["reviewer"], "scene": scene, "target": int(target), "case": case, "img": b["img"],
                   "box_area": round((b["x1"] - b["x0"]) * (b["y1"] - b["y0"]), 4), "baseline_over_depth": round(bd, 4)}
            if b["img"] in ("L", "R"):
                v = 0 if b["img"] == "L" else 1
                covis256 = np.isfinite(z["depth_inconsistency"][v].astype(float))
                covis64 = covis256.reshape(64, 4, 64, 4).mean((1, 3)) > 0.5
                for name in SIG64 + SIG256:
                    full = np.abs(z["depth_inconsistency"][v].astype(float)) if name == "abs_depth_inconsistency" else z[name][v].astype(float)
                    n = full.shape[-1]
                    cov = covis64 if n == 64 else covis256
                    inside, outside = box_mask(b, n) & cov, ~box_mask(b, n) & cov
                    row[f"{name}_in"] = float(np.nanmean(full[inside])) if inside.any() else np.nan
                    row[f"{name}_out"] = float(np.nanmean(full[outside])) if outside.any() else np.nan
                row["covisible_frac_in_box"] = float(covis256[box_mask(b, 256)].mean())
            else:
                t = list(z["target_index"]).index(int(target))
                for name, key in (("err", "target_err"), ("lpips", "target_lpips")):
                    m = z[key][t].astype(float)
                    inside, ring = box_mask(b, 256), ring_mask(b, 256)
                    row[f"{name}_in"], row[f"{name}_ring"], row[f"{name}_out"] = m[inside].mean(), m[ring].mean(), m[~inside & ~ring].mean()
            rows.append(row)

if not rows:
    sys.exit("no annotated boxes with a lighting case found in the label files")
out_csv = D / "region_tests_boxes.csv"
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("reviewer", "scene", "target", "case", "img"), k))
with open(out_csv, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} boxes from {len(label_files)} file(s) -> {out_csv}")

cases = sorted({r["case"] for r in rows})
tests = []  # (label, p) for the Holm adjustment
print("\nContext boxes: inside minus outside (co-visible pixels of the same view), Wilcoxon signed-rank")
for name in SIG64 + SIG256:
    parts = []
    for c in cases:
        d = np.array([r[f"{name}_in"] - r[f"{name}_out"] for r in rows if r["case"] == c and r["img"] in ("L", "R") and np.isfinite(r.get(f"{name}_in", np.nan)) and np.isfinite(r.get(f"{name}_out", np.nan))])
        if len(d) >= 5:
            pv = wilcoxon(d).pvalue
            tests.append((f"context {name} case {c}", pv))
            parts.append(f"case {c}: median {np.median(d):+.3f} (n={len(d)}, p={pv:.3g})")
        elif len(d):
            parts.append(f"case {c}: median {np.median(d):+.3f} (n={len(d)}, too few for a test)")
    print(f"  {name:24s} " + " | ".join(parts))

print("\nGT boxes: error inside and in the ring, minus the rest of the image")
for name in ("err", "lpips"):
    for where in ("in", "ring"):
        groups = {c: np.array([r[f"{name}_{where}"] - r[f"{name}_out"] for r in rows if r["case"] == c and r["img"] == "GT"]) for c in cases}
        txt = []
        for c, v in groups.items():
            if len(v) >= 5:
                pv = wilcoxon(v).pvalue
                tests.append((f"GT {name} {where} case {c}", pv))
                txt.append(f"case {c}: median {np.median(v):+.3f} (n={len(v)}, p={pv:.3g})")
            elif len(v):
                txt.append(f"case {c}: median {np.median(v):+.3f} (n={len(v)})")
        print(f"  {name} {where:5s} " + " | ".join(txt))
    valid = [v for v in groups.values() if len(v) >= 3]
    if len(valid) >= 2:
        print(f"  {name} ring: Kruskal-Wallis across cases p={kruskal(*valid).pvalue:.3g}")

gt = [r for r in rows if r["img"] == "GT" and r["case"] in ("1", "2", "3")]
if len({r["case"] for r in gt}) >= 2 and len(gt) >= 10:
    y = np.array([r["err_ring"] - r["err_out"] for r in gt])
    lb = np.log(np.clip([r["baseline_over_depth"] for r in gt], 1e-3, None))
    lb = lb - lb.mean()
    cols, names = [np.ones(len(gt)), lb], ["intercept", "log b/d"]
    for c in sorted({r["case"] for r in gt})[1:]:
        ind = np.array([r["case"] == c for r in gt], float)
        cols += [ind, ind * lb]
        names += [f"case {c}", f"case {c} x log b/d"]
    X = np.stack(cols, 1)
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    sigma2 = ((y - X @ beta) ** 2).sum() / max(len(y) - X.shape[1], 1)
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    print("\nOLS: ring error minus rest ~ case + log(b/d) + case x log(b/d)   (reference = lowest case present)")
    for n_, b_, s_ in zip(names, beta, se):
        print(f"  {n_:22s} {b_:+.4f}  (se {s_:.4f}, t {b_ / s_ if s_ > 0 else float('nan'):+.2f})")

if tests:
    order = sorted(range(len(tests)), key=lambda i: tests[i][1])
    adj, running = [0.0] * len(tests), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(tests) - rank) * tests[i][1]))
        adj[i] = running
    print(f"\nHolm-adjusted p-values over {len(tests)} tests (P1 = context pdf_secondary case 3, P2 = GT err ring case 3):")
    for (label, pv), a in sorted(zip(tests, adj), key=lambda t: t[1]):
        print(f"  {label:40s} raw p {pv:.3g}  adjusted {a:.3g}")
