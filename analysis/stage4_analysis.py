"""Stage 4 (label-free lighting study), part 3: test the lighting hypothesis without human labels.

Per context view (64 x 64), using only cells whose final 3D point is visible in the other view,
with at least 32 of 128 candidates inside the other view, at least 2 cells from a depth edge, and
with smooth to moderate texture (gradient below its pooled 60th percentile: misalignment from a
wrong depth creates brightness variation on edges, which would mimic lighting):
  lighting region  teacher variation over in-between frames is high and stands out within its
                   own view: norm >= its pooled 95th percentile, norm >= 3 x the view's median
                   norm, and variation >= 0.02. Views whose median norm exceeds the pooled 75th
                   percentile (whole-view mismatch: exposure or depth fails everywhere) are skipped
  control          norm <= the pooled median, sampled from the same luminance x gradient bins as
                   the lighting cells of that view (same counts per bin)
Clipped cells (any channel >= 0.98) are kept and reported as a separate stratum.
These definitions were fixed by visual inspection of the regions only, before any comparison.
Comparisons (paired per view, Wilcoxon signed-rank; effect = median of lighting - control):
  C1 matching stage   raw_h2 (competing raw peak, z), two-peak rate (raw_h1 >= 2 and raw_h2 >= 1.5)
  C2 after the U-Net  pdf_h2, |coarse - wta|, |fine - coarse|
  C3 geometry         |cross-view depth inconsistency| (from stage 3, median over the 4 x 4 block)
  C4 spread           excess of raw_h2 and of |inconsistency| over the view baseline, by distance
                      from the lighting region (1-2, 3-4, 5-8, 9-16 cells of 4 pixels)
  C5 rendering        target |error| where lighting / control pixels land in each target (and in
                      a ring around them), via final depth and dataset poses
  C6 viewpoint        Spearman of the per-view lighting effect (C3) with baseline / depth
  C7 feature probe    logistic regression on backbone features (128-d) separating lighting from
                      control pixels, scene-grouped 5-fold cross-validation, against an
                      image-only baseline (luminance, gradient, saturation)
Robustness: C1-C3 repeated on smooth pixels only (gradient below its pooled 30th percentile),
where misalignment from a wrong depth cannot create brightness variation.

Usage:  python stage4_analysis.py STAGE4_DIR STAGE3_DIR STAGE1_DIR
"""

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.stats import spearmanr, wilcoxon
import torch

S4, S3, S1 = (Path(p) for p in sys.argv[1:4])
rng = np.random.default_rng(0)
pairs = {r["scene"]: r for r in csv.DictReader(open(S1 / "pairs_test.csv"))}
dmed = collections.defaultdict(list)
for r in csv.DictReader(open(S1 / "per_target.csv")):
    dmed[r["scene"]].append(float(r["depth_median"]))
scenes = sorted(p.stem for p in (S4 / "internals").glob("*.npz") if (S4 / "teacher" / p.name).exists())
def auc(y, score):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) identity, ties averaged."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def logreg(Xtr, ytr, Xte, l2=1e-2):
    """L2-regularized logistic regression (standardized inputs), fitted with L-BFGS in torch."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = torch.tensor((Xtr - mu) / sd), torch.tensor((Xte - mu) / sd)
    t = torch.tensor(ytr, dtype=torch.float64)
    w = torch.zeros(A.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(A @ w + b, t) + l2 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (B @ w + b).detach().numpy()


pool = lambda m, f=np.nanmean: f(m.astype(np.float32).reshape(64, 4, 64, 4), axis=(1, 3))  # noqa: E731


def load(scene):
    t, z, z3 = np.load(S4 / "teacher" / f"{scene}.npz"), np.load(S4 / "internals" / f"{scene}.npz"), np.load(S3 / "internals" / f"{scene}.npz")
    views = []
    for v, tag in enumerate("LR"):
        img = z3["context"][v].astype(np.float32) / 255
        sat = (img.max(0) - img.min(0)) / np.maximum(img.max(0), 1e-6)
        inc = np.abs(z3["depth_inconsistency"][v].astype(np.float32))
        views.append({
            "norm": pool(t[f"{tag}_norm"]), "var": pool(t[f"{tag}_var"]), "lum": pool(t[f"{tag}_lum"]), "grad": pool(t[f"{tag}_grad"]),
            "sat": pool(sat), "clip": pool(t[f"{tag}_clip"], np.max) > 0,
            "edge": binary_dilation(pool(t[f"{tag}_depth_edge"], np.max) > 0, iterations=2),
            "inc": pool(inc, np.nanmedian) if np.isfinite(inc).any() else np.full((64, 64), np.nan),
            **{k: z[k][v].astype(np.float32) for k in ("inview", "covis", "raw_h1", "raw_h2", "raw_sep", "pdf_h1", "pdf_h2", "wta", "coarse", "fine")},
            "feat": z["feat"][v],
        })
    return views, z3


def usable(V):
    return (V["covis"] > 0) & (V["inview"] >= 32) & ~V["edge"] & np.isfinite(V["raw_h2"]) & np.isfinite(V["norm"]) & np.isfinite(V["var"])


# Pooled thresholds.
allnorm, allgrad = [], []
cache = {}
for s in scenes:
    views, z3 = load(s)
    cache[s] = (views, z3)
    for V in views:
        u = usable(V)
        allnorm.append(V["norm"][u])
        allgrad.append(V["grad"][u])
allnorm, allgrad = np.concatenate(allnorm), np.concatenate(allgrad)
T_GRAD, T_SMOOTH = np.percentile(allgrad, 60), np.percentile(allgrad, 30)
T_NORM, T_MED = np.percentile(allnorm[allgrad < T_GRAD], 95), np.percentile(allnorm[allgrad < T_GRAD], 50)
T_VIEW = np.percentile(allnorm[allgrad < T_GRAD], 75)
print(f"{len(scenes)} scenes; usable cells {len(allnorm)}; thresholds: gradient < {T_GRAD:.4f}, norm95 {T_NORM:.3f}, norm50 {T_MED:.3f}, smooth gradient < {T_SMOOTH:.4f}")

SIG = {
    "raw_h2": lambda V: V["raw_h2"],
    "two_peak": lambda V: ((V["raw_h1"] >= 2) & (V["raw_h2"] >= 1.5)).astype(np.float32),
    "pdf_h2": lambda V: V["pdf_h2"],
    "unet_override": lambda V: np.abs(V["coarse"] - V["wta"]),
    "refine_shift": lambda V: np.abs(V["fine"] - V["coarse"]),
    "abs_inconsistency": lambda V: V["inc"],
}


def regions(V, smooth_only=False, clipped=None):
    u = usable(V) & (V["grad"] < T_GRAD)
    if not u.any() or np.median(V["norm"][u]) > T_VIEW:  # whole-view mismatch, not localized lighting
        return np.zeros_like(u), np.zeros_like(u)
    view_med = np.median(V["norm"][u])
    if clipped is not None:
        u &= V["clip"] if clipped else ~V["clip"]
    if smooth_only:
        u &= V["grad"] < T_SMOOTH
    light = u & (V["norm"] >= max(T_NORM, 3 * view_med)) & (V["var"] >= 0.02)
    cand = u & (V["norm"] <= T_MED)
    if light.sum() < 5 or cand.sum() < 20:
        return light, np.zeros_like(light)
    lb = np.digitize(V["lum"], np.quantile(V["lum"][u], [0.2, 0.4, 0.6, 0.8]))
    gb = np.digitize(V["grad"], np.quantile(V["grad"][u], [0.2, 0.4, 0.6, 0.8]))
    ctrl = np.zeros_like(light)
    for b in set(zip(lb[light], gb[light])):
        need = int(((lb == b[0]) & (gb == b[1]) & light).sum())
        pool_idx = np.flatnonzero((lb == b[0]) & (gb == b[1]) & cand)
        if len(pool_idx):
            ctrl.flat[rng.choice(pool_idx, size=min(need, len(pool_idx)), replace=False)] = True
    return light, ctrl


def compare(smooth_only=False, clipped=None):
    diffs = collections.defaultdict(list)
    for s in scenes:
        for V in cache[s][0]:
            light, ctrl = regions(V, smooth_only, clipped)
            if light.sum() < 5 or ctrl.sum() < 5:
                continue
            for k, f in SIG.items():
                x = f(V)
                a, b = np.nanmean(x[light]), np.nanmean(x[ctrl])
                if np.isfinite(a) and np.isfinite(b):
                    diffs[k].append((a, b))
    return diffs


def report(diffs, title):
    print(f"\n{title}")
    for k, v in diffs.items():
        v = np.array(v)
        d = v[:, 0] - v[:, 1]
        print(f"  {k:18s} lighting {np.median(v[:, 0]):7.3f}  control {np.median(v[:, 1]):7.3f}  median diff {np.median(d):+7.3f}  "
              f"lighting > control in {np.mean(d > 0) * 100:4.1f}% of {len(d)} views  p {wilcoxon(d).pvalue:.2g}")


report(compare(False), "C1-C3  lighting vs texture-matched control, all usable pixels")
report(compare(True), "Robustness: smooth pixels only (misalignment cannot create variation there)")
report(compare(False, clipped=False), "Stratum: unclipped cells only")
report(compare(False, clipped=True), "Stratum: clipped cells only (strong highlights, windows, lamps)")

# C4 spread profiles.
bins = [(1, 2), (3, 4), (5, 8), (9, 16)]
prof = {k: collections.defaultdict(list) for k in ("raw_h2", "abs_inconsistency", "unet_override")}
for s in scenes:
    for V in cache[s][0]:
        light, _ = regions(V)
        u = usable(V) | (np.isfinite(V["inc"]) & (V["covis"] > 0))
        if light.sum() < 5:
            continue
        dist = distance_transform_edt(~light)
        base = u & (dist > 16)
        if base.sum() < 20:
            continue
        for k in prof:
            x = SIG[k](V)
            b0 = np.nanmean(x[base])
            inside = np.nanmean(x[light]) - b0
            if not np.isfinite(inside) or abs(inside) < 1e-6:
                continue
            prof[k]["inside"].append(inside)
            for lo, hi in bins:
                ring = u & (dist >= lo) & (dist <= hi)
                if ring.sum():
                    prof[k][f"{lo}-{hi}"].append(np.nanmean(x[ring]) - b0)
print("\nC4  excess over the view baseline (pixels > 16 cells away), by distance from the lighting region (median over views)")
for k, p in prof.items():
    ins = np.median(p["inside"])
    cells = "  ".join(f"{b}: {np.median(p[b]):+.3f} ({np.median(p[b]) / ins * 100:4.0f}%)" for b in ["1-2", "3-4", "5-8", "9-16"] if p[b])
    print(f"  {k:18s} inside {ins:+.3f} | {cells}")

# C5 rendering consequence in the targets.
print("\nC5  target |error| where lighting / control pixels of the contexts land in the targets")
res = collections.defaultdict(list)
for s in scenes:
    views, z3 = cache[s]
    for ti in range(len(z3["target_index"])):
        if int(z3["target_index"][ti]) in [int(c) for c in z3["context_index"]]:
            continue
        err = z3["target_err"][ti].astype(np.float32)
        Kt, Ct = z3["tgt_K"][ti], z3["tgt_c2w"][ti]
        masks = {"light": np.zeros((256, 256), bool), "ctrl": np.zeros((256, 256), bool)}
        for v, V in enumerate(views):
            light, ctrl = regions(V)
            D = z3["depth"][v].astype(np.float32)[2::4, 2::4]  # depth at the 64 x 64 cell centres
            K, C = z3["ctx_K"][v], z3["ctx_c2w"][v]
            g = (np.arange(64) + 0.5) / 64
            X, Y = np.meshgrid(g, g)
            for name, m in (("light", light), ("ctrl", ctrl)):
                if not m.any():
                    continue
                rays = np.stack([X[m], Y[m], np.ones(m.sum())], 1) @ np.linalg.inv(K).T
                pts = rays * D[m][:, None] @ C[:3, :3].T + C[:3, 3]
                w2c = np.linalg.inv(Ct)
                pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
                uv = pc @ Kt.T
                uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
                ok = (pc[:, 2] > 0) & (uv >= 0).all(1) & (uv < 1).all(1)
                px = (uv[ok] * 256).astype(int)
                masks[name][px[:, 1], px[:, 0]] = True
        if masks["light"].sum() < 20 or masks["ctrl"].sum() < 20:
            continue
        for name in ("light", "ctrl"):
            core = binary_dilation(masks[name], iterations=2)
            ring = binary_dilation(core, iterations=8) & ~core
            res[f"{name}_core"].append(err[core].mean())
            res[f"{name}_ring"].append(err[ring].mean())
for part in ("core", "ring"):
    a, b = np.array(res[f"light_{part}"]), np.array(res[f"ctrl_{part}"])
    print(f"  {part:5s} lighting {np.median(a):.4f}  control {np.median(b):.4f}  median diff {np.median(a - b):+.4f}  "
          f"lighting > control in {np.mean(a > b) * 100:4.1f}% of {len(a)} targets  p {wilcoxon(a - b).pvalue:.2g}")

# C6 viewpoint interaction.
eff, bd = [], []
for s in scenes:
    b = float(pairs[s]["translation"]) / np.nanmedian(dmed[s])
    for V in cache[s][0]:
        light, ctrl = regions(V)
        if light.sum() >= 5 and ctrl.sum() >= 5:
            e = np.nanmean(V["inc"][light]) - np.nanmean(V["inc"][ctrl])
            if np.isfinite(e):
                eff.append(e)
                bd.append(b)
print(f"\nC6  Spearman(per-view lighting effect on |inconsistency|, baseline/depth) = {spearmanr(eff, bd)[0]:+.2f} (n={len(eff)}, p {spearmanr(eff, bd)[1]:.2g})")
q = np.quantile(bd, [1 / 3, 2 / 3])
for name, m in (("low b/d", np.array(bd) <= q[0]), ("mid", (np.array(bd) > q[0]) & (np.array(bd) <= q[1])), ("high b/d", np.array(bd) > q[1])):
    print(f"  {name:8s} median effect {np.median(np.array(eff)[m]):+.3f} (n={m.sum()})")

# C7 feature probe.
Xf, Xb, y, grp = [], [], [], []
for gi, s in enumerate(scenes):
    for V in cache[s][0]:
        light, ctrl = regions(V)
        if light.sum() < 5 or ctrl.sum() < 5:
            continue
        for m, lab in ((light, 1), (ctrl, 0)):
            idx = np.flatnonzero(m)
            Xf.append(V["feat"].reshape(128, -1)[:, idx].T.astype(np.float32))
            Xb.append(np.stack([V["lum"].flat[idx], V["grad"].flat[idx], V["sat"].flat[idx]], 1))
            y.append(np.full(len(idx), lab))
            grp.append(np.full(len(idx), gi))
Xf, Xb, y, grp = np.concatenate(Xf), np.concatenate(Xb), np.concatenate(y), np.concatenate(grp)
print(f"\nC7  probe: {len(y)} pixels ({y.sum()} lighting, {len(y) - y.sum()} texture-matched control) from {len(set(grp))} scenes")
for name, X in (("image cues only (lum, grad, sat)", Xb), ("MVSplat backbone features", Xf), ("features + image cues", np.concatenate([Xf, Xb], 1))):
    aucs = []
    folds = np.random.default_rng(1).permutation(np.unique(grp)) % 5  # scene-grouped 5 folds
    fold_of = dict(zip(np.unique(grp), folds))
    f_px = np.array([fold_of[g] for g in grp])
    for f in range(5):
        tr, te = f_px != f, f_px == f
        aucs.append(auc(y[te], logreg(X[tr].astype(np.float64), y[tr], X[te].astype(np.float64))))
    print(f"  {name:34s} AUC {np.mean(aucs):.3f} (folds {', '.join(f'{a:.2f}' for a in aucs)})")
json.dump({"T_NORM": float(T_NORM), "T_MED": float(T_MED), "T_SMOOTH": float(T_SMOOTH)}, open(S4 / "thresholds.json", "w"))
