"""Select unusual targets from the stage 1 table, by group, for stage 2 panels and RoMa checks.

Groups (targets equal to a context frame are excluded from every group and reported apart):
  g1_absolute         PSNR <= 5th percentile or LPIPS >= 95th percentile
  g2_worse_expected   PSNR more than 2 robust std below the PSNR expected for its baseline/depth
  g2b_better_expected PSNR more than 2 robust std above that expectation (contrast group)
  g3a_psnr_low_lpips_ok   PSNR rank < 0.2 and LPIPS rank (best = 1) > 0.6
  g3b_psnr_ok_lpips_bad   PSNR rank > 0.6 and LPIPS rank < 0.2
  g4_single_target    PSNR at least 6 dB below both other targets of its scene
  g5_diagnostic       top 1% hole fraction, colour-correction gain, or outside-frusta fraction
  g0_reference        random targets in none of the groups above
Expected PSNR = median PSNR within 20 quantile bins of log(baseline / scene depth); robust std = 1.4826 * MAD.

Usage:  python select_outliers.py STAGE1_DIR OUT_DIR [N_PER_GROUP] [N_ROMA_REFERENCE_SCENES]
"""

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np

STAGE1, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 25
N_REF_SCENES = int(sys.argv[4]) if len(sys.argv) > 4 else 300
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

pairs = {r["scene"]: r for r in csv.DictReader(open(STAGE1 / "pairs_test.csv"))}
rows = list(csv.DictReader(open(STAGE1 / "per_target.csv")))
f = lambda k: np.array([float(r[k]) for r in rows])  # noqa: E731
psnr, lp = f("psnr"), f("lpips")
is_ctx = f("target_is_context") == 1

depth = collections.defaultdict(list)
for r in rows:
    depth[r["scene"]].append(float(r["depth_median"]))
bd = np.array([float(pairs[r["scene"]]["translation"]) / np.nanmedian(depth[r["scene"]]) for r in rows])
x = np.log(np.clip(bd, 1e-3, None))
edges = np.quantile(x, np.linspace(0, 1, 21))
b = np.clip(np.digitize(x, edges[1:-1]), 0, 19)
expected = np.array([np.median(psnr[b == i]) for i in range(20)])[b]
resid = psnr - expected
rstd = 1.4826 * np.median(np.abs(resid - np.median(resid)))

rank_psnr = psnr.argsort().argsort() / len(psnr)  # 1 = best
rank_lpips = (-lp).argsort().argsort() / len(lp)  # 1 = best

single = np.zeros(len(rows), bool)
by_scene = collections.defaultdict(list)
for i, r in enumerate(rows):
    by_scene[r["scene"]].append(i)
for idx in by_scene.values():
    for j, i in enumerate(idx):
        others = np.delete(psnr[idx], j)
        single[i] = psnr[i] < others.min() - 6

hole, gain, outside = f("hole_frac"), f("psnr_color_corrected") - psnr, f("outside_frusta_frac")
groups = {
    "g1_absolute": (psnr <= np.percentile(psnr, 5)) | (lp >= np.percentile(lp, 95)),
    "g2_worse_expected": resid < -2 * rstd,
    "g2b_better_expected": resid > 2 * rstd,
    "g3a_psnr_low_lpips_ok": (rank_psnr < 0.2) & (rank_lpips > 0.6),
    "g3b_psnr_ok_lpips_bad": (rank_psnr > 0.6) & (rank_lpips < 0.2),
    "g4_single_target": single,
    "g5_diagnostic": ((hole >= np.percentile(hole, 99)) & (hole > 0)) | (gain >= np.percentile(gain, 99)) | (outside >= np.percentile(outside, 99)),
}
in_any = np.zeros(len(rows), bool)
for g in groups.values():
    in_any |= g
groups["g0_reference"] = ~in_any
groups = {k: v & ~is_ctx for k, v in groups.items()}

selected, summary = [], {}
for name, mask in groups.items():
    pool = np.where(mask)[0]
    pick = rng.choice(pool, size=min(N, len(pool)), replace=False)
    summary[name] = {"members": int(mask.sum()), "sampled": int(len(pick))}
    for i in sorted(pick, key=lambda i: psnr[i]):
        r = rows[i]
        selected.append({
            "group": name, "scene": r["scene"], "target": int(r["target"]), "psnr": r["psnr"], "ssim": r["ssim"], "lpips": r["lpips"],
            "expected_psnr": round(float(expected[i]), 3), "residual": round(float(resid[i]), 3), "baseline_over_depth": round(float(bd[i]), 4),
            "rotation_deg": pairs[r["scene"]]["rotation_deg"], "gap": r["gap"], "frustum_overlap": pairs[r["scene"]]["overlap"],
            "hole_frac": r["hole_frac"], "color_gain_db": round(float(gain[i]), 3), "outside_frusta_frac": r["outside_frusta_frac"],
            "chunk": pairs[r["scene"]]["chunk"],
        })

with open(OUT / "selection.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(selected[0].keys()))
    w.writeheader()
    w.writerows(selected)

# Filtered evaluation index: the selected scenes only, with their official context and targets.
official = json.load(open("assets/evaluation_index_re10k.json"))
sel_scenes = sorted({s["scene"] for s in selected})
json.dump({k: official[k] for k in sel_scenes}, open(OUT / "evaluation_index_selected.json", "w"))

# RoMa scene list: every selected scene plus a random reference sample of the remaining scenes.
rest = sorted(set(by_scene) - set(sel_scenes))
ref_scenes = sorted(rng.choice(rest, size=min(N_REF_SCENES, len(rest)), replace=False).tolist())
json.dump({"selected": sel_scenes, "reference": ref_scenes}, open(OUT / "roma_scenes.json", "w"), indent=1)

summary["_targets_equal_to_context"] = {"count": int(is_ctx.sum()), "mean_psnr": round(float(psnr[is_ctx].mean()), 3),
                                        "p10_psnr": round(float(np.percentile(psnr[is_ctx], 10)), 3)}
summary["_expected_psnr_model"] = {"residual_robust_std_db": round(float(rstd), 3)}
json.dump(summary, open(OUT / "selection_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
print(f"selected targets {len(selected)} in {len(sel_scenes)} scenes; RoMa reference scenes {len(ref_scenes)}")
