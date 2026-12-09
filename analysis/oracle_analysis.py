"""Oracle pair selection, part 2: headroom of pair selection and how much of it geometry explains.

Written before the part 1 run finished; nothing below was tuned on its output.
Per scene, pool = the valid pairs rendered by oracle_pairs.py (scenes with < 5 pairs are dropped).
Selection rules (none sees a target image):
  B0 random       expected PSNR of a uniformly random pool pair (pool mean): what the benchmark's
                  random draw gives on average
  official        the benchmark's actual draw
  G1 short gap    smallest frame gap (ties: higher overlap)
  G2 overlap      highest frustum overlap
  G3 near target  smallest mean distance from the target cameras to the nearer context camera
  G4 short base   smallest camera translation between the contexts
  G5 learned      linear score on within-scene standardized geometry (log translation, rotation,
                  overlap, log proximity, gap), fitted on the other folds (5-fold over scenes)
  oracle          highest mean target PSNR (sees the targets; upper bound only)
Reported for random scenes (primary) and outlier scenes:
  mean PSNR per rule, paired gain over B0, oracle - best rule with a bootstrap 95% CI over scenes,
  share of scenes where the oracle beats G5 by >= 0.5 / 1 / 2 dB;
  within-scene PSNR spread and the share of it geometry explains (cross-validated R^2);
  whether the headroom left after G5 differs by the stage 5 group of the official pair;
  within-scene association of the pair's PSNR residual (after G5) with MVSplat's own depth
  distribution near the light (ring excess of pdf secondary mass and of |average - mode|).
The same with LPIPS (lower is better) as a check.

Usage:  python oracle_analysis.py OUTPUTS_DIR   (writes oracle_pairs/analysis_report.txt)
"""

import collections
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

O = Path(sys.argv[1])
pairs = list(csv.DictReader(open(O / "oracle_pairs" / "pairs.csv")))
summ = {r["scene"]: r for r in csv.DictReader(open(O / "stage5_lighting" / "stage5_scene_summary.csv"))}
FEATS = ("log_translation", "rotation_deg", "overlap", "log_proximity", "gap")
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def f(x):
    return float(x) if x not in ("", None) else np.nan


scenes = collections.defaultdict(list)
for r in pairs:
    p = {k: f(r[k]) for k in ("gap", "overlap", "translation", "rotation_deg", "proximity", "psnr", "lpips")}
    p["log_translation"], p["log_proximity"] = np.log(max(p["translation"], 1e-4)), np.log(max(p["proximity"], 1e-4))
    p["official"] = r["official"] == "1"
    for tag in "LR":  # near-light excess of the pair's own depth distribution
        for k in ("sec", "shift"):
            a, c = f(r[f"{k}_ring_{tag}"]), f(r[f"{k}_rest_{tag}"])
            p[f"{k}_{tag}"] = a - c
    p["sec_ring_excess"] = np.nanmean([p["sec_L"], p["sec_R"]]) if np.isfinite([p["sec_L"], p["sec_R"]]).any() else np.nan
    p["shift_ring_excess"] = np.nanmean([p["shift_L"], p["shift_R"]]) if np.isfinite([p["shift_L"], p["shift_R"]]).any() else np.nan
    scenes[r["scene"]].append(p)
dropped = [s for s, ps in scenes.items() if len(ps) < 5]
scenes = {s: ps for s, ps in scenes.items() if len(ps) >= 5}
origin = {s: summ[s]["origin"] if s in summ else "random" for s in scenes}
group = {s: summ[s]["group"] if s in summ else "" for s in scenes}


def zscore(ps, k):
    v = np.array([p[k] for p in ps])
    return (v - v.mean()) / (v.std() + 1e-9)


# G5: within-scene standardized features, linear fit to within-scene centred PSNR, 5 folds over scenes.
keys = sorted(scenes)
fold = {s: i % 5 for i, s in enumerate(np.random.default_rng(0).permutation(keys))}
Xs = {s: np.stack([zscore(scenes[s], k) for k in FEATS], 1) for s in keys}
ys = {s: np.array([p["psnr"] for p in scenes[s]]) - np.mean([p["psnr"] for p in scenes[s]]) for s in keys}
g5_score, coefs = {}, []
for k in range(5):
    tr = [s for s in keys if fold[s] != k]
    beta = np.linalg.lstsq(np.concatenate([Xs[s] for s in tr]), np.concatenate([ys[s] for s in tr]), rcond=None)[0]
    coefs.append(beta)
    for s in keys:
        if fold[s] == k:
            g5_score[s] = Xs[s] @ beta


def pick(s, rule):
    ps = scenes[s]
    if rule == "official":
        return next(p for p in ps if p["official"])
    if rule == "G1 short gap":
        return min(ps, key=lambda p: (p["gap"], -p["overlap"]))
    if rule == "G2 overlap":
        return max(ps, key=lambda p: p["overlap"])
    if rule == "G3 near target":
        return min(ps, key=lambda p: p["proximity"])
    if rule == "G4 short base":
        return min(ps, key=lambda p: p["translation"])
    if rule == "G5 learned":
        return ps[int(np.argmax(g5_score[s]))]
    if rule == "oracle":
        return max(ps, key=lambda p: p["psnr"])
    if rule == "oracle (LPIPS)":
        return min(ps, key=lambda p: p["lpips"])


RULES = ["official", "G1 short gap", "G2 overlap", "G3 near target", "G4 short base", "G5 learned", "oracle"]


def boot_ci(d, n=5000):
    rng = np.random.default_rng(0)
    m = rng.choice(d, (n, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


out(f"Scenes {len(scenes)} (dropped {len(dropped)} with < 5 valid pairs); pairs per scene: median "
    f"{np.median([len(v) for v in scenes.values()]):.0f}, range {min(len(v) for v in scenes.values())}-{max(len(v) for v in scenes.values())}")
out("G5 coefficients (dB per within-scene SD; mean over folds): " + ", ".join(f"{k} {b:+.2f}" for k, b in zip(FEATS, np.mean(coefs, 0))))
for o in ("random", "outlier"):
    S = [s for s in keys if origin[s] == o]
    out(f"\n[{o} scenes, n = {len(S)}]")
    b0 = np.array([np.mean([p["psnr"] for p in scenes[s]]) for s in S])
    out(f"  {'rule':16s} {'mean PSNR':>9s} {'gain over B0':>13s}   {'mean LPIPS':>10s}")
    out(f"  {'B0 random':16s} {b0.mean():9.2f} {0:+13.2f}   {np.mean([np.mean([p['lpips'] for p in scenes[s]]) for s in S]):10.4f}")
    res = {}
    for rule in RULES:
        v = np.array([pick(s, rule)["psnr"] for s in S])
        lp = np.array([pick(s, rule)["lpips"] for s in S])
        res[rule] = v
        out(f"  {rule:16s} {v.mean():9.2f} {np.mean(v - b0):+13.2f}   {lp.mean():10.4f}")
    lp_or = np.array([pick(s, "oracle (LPIPS)")["lpips"] for s in S])
    out(f"  {'oracle (LPIPS)':16s} {'':9s} {'':13s}   {lp_or.mean():10.4f}")
    fixed = ["G1 short gap", "G2 overlap", "G3 near target", "G4 short base"]
    best_fixed = max(fixed, key=lambda r: res[r].mean())
    for ref in (best_fixed, "G5 learned"):
        d = res["oracle"] - res[ref]
        lo, hi = boot_ci(d)
        out(f"  oracle - {ref:14s} {d.mean():+.2f} dB (95% CI {lo:+.2f} to {hi:+.2f}); median {np.median(d):+.2f}; "
            f"share >= 0.5 / 1 / 2 dB: {np.mean(d >= 0.5) * 100:.0f}% / {np.mean(d >= 1) * 100:.0f}% / {np.mean(d >= 2) * 100:.0f}%")
    d = res["G5 learned"] - b0
    lo, hi = boot_ci(d)
    out(f"  G5 learned - B0       {d.mean():+.2f} dB (95% CI {lo:+.2f} to {hi:+.2f})")

    # Within-scene spread and the share geometry explains (out of fold).
    tot = np.concatenate([ys[s] for s in S])
    resid = np.concatenate([ys[s] - g5_score[s] for s in S])
    out(f"  within-scene PSNR SD {np.sqrt(np.mean(tot ** 2)):.2f} dB; after G5 {np.sqrt(np.mean(resid ** 2)):.2f} dB; "
        f"out-of-fold R^2 {1 - np.sum(resid ** 2) / np.sum(tot ** 2):.2f}")
    rho = [spearmanr(g5_score[s], ys[s])[0] for s in S if np.std(ys[s]) > 0]
    out(f"  per-scene Spearman(G5 score, PSNR): median {np.nanmedian(rho):+.2f}; oracle pair = G5 pair in {np.mean([pick(s, 'oracle') is pick(s, 'G5 learned') for s in S]) * 100:.0f}% of scenes")

    # Headroom after G5 by the stage 5 group of the official pair.
    head = {s: pick(s, "oracle")["psnr"] - pick(s, "G5 learned")["psnr"] for s in S}
    cells = []
    for g in ("consistent", "mid", "changed", "not co-visible", "none"):
        v = [head[s] for s in S if group[s] == g]
        if v:
            cells.append(f"{g} {np.median(v):.2f} (n={len(v)})")
    a = [head[s] for s in S if group[s] == "changed"]
    b = [head[s] for s in S if group[s] == "consistent"]
    p = mannwhitneyu(a, b, alternative="greater").pvalue if len(a) > 2 and len(b) > 2 else np.nan
    out("  headroom after G5 by group of the official pair (median dB): " + " | ".join(cells) + f"; changed > consistent p {p:.3g}")

    # Does the pair's own depth distribution near the light track its PSNR residual within the scene?
    for k in ("sec_ring_excess", "shift_ring_excess"):
        rhos = []
        for s in S:
            ps = scenes[s]
            x = np.array([p[k] for p in ps])
            r_ = ys[s] - g5_score[s]
            ok = np.isfinite(x)
            if ok.sum() >= 8 and np.std(x[ok]) > 0:
                rhos.append(spearmanr(x[ok], r_[ok])[0])
        rhos = np.array(rhos)
        if len(rhos) > 5:
            lo, hi = boot_ci(rhos)
            out(f"  within-scene Spearman({k}, PSNR residual after G5): mean {rhos.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), "
                f"{len(rhos)} scenes with a light region in >= 8 pairs")

(O / "oracle_pairs" / "analysis_report.txt").write_text("\n".join(lines) + "\n")
