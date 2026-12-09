"""Loop 5: does the disagreement of the two context views at a target pixel predict where the render fails, better than
plain texture cues? (Hypothesis H1 of the proposal: cues from the two inputs alone locate the target error.)

All cues are computed without the target image, from the frozen model's own render at the target pose.
  Two-view cues
    dis      mean absolute difference of the mean colours the two views contribute to the pixel (0 where one view
             contributes less than 20 % of the weight)
    disres   the same after removing the global per channel gain between the two views (exposure controlled)
    dz       relative difference of the depths at which the two views' contributions lie
  Texture and brightness cues (the baselines of the plan)
    grad     Sobel gradient magnitude of the rendered luminance
    var      standard deviation of the rendered luminance in a 7 x 7 window
    lum      rendered luminance
  Other
    hole     1 - accumulated alpha

Error maps: err = mean absolute error of the released model's render; errgc = the same after a per channel gain fitted
between render and target (exposure controlled); errulr = error of the angular + exposure rule.

Per target and (cue, error): Spearman correlation over pixels and the area under the sparsification error curve
(AUSE: remove pixels in decreasing order of the cue, track the mean error of the remainder, subtract the curve of the
oracle ordering, average over removal fractions 0 to 95 %, divide by the image mean error; lower is better, 0 = oracle).

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop5_failure_cue.py OUT_DIR [--limit N]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nl_common import DEV, EPS_W, blend_buffers, exposure_gain, load_model, load_scene, scenes_all, split_of, target_regions, ulr_gain

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
LUM = torch.tensor([0.299, 0.587, 0.114], device=DEV)
FR = torch.linspace(0, 0.95, 20, device=DEV)
SX = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=DEV)[None, None]


def rank(x):
    return torch.argsort(torch.argsort(x)).float()


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp(min=1e-9))


def sparsification(err, cue):
    """Mean error of the remaining pixels after removing the fraction FR with the largest cue."""
    e = err[torch.argsort(cue, descending=True)]
    cs = torch.cat([torch.zeros(1, device=DEV), torch.cumsum(e, 0)])
    k = (FR * e.numel()).long()
    return (cs[-1] - cs[k]) / (e.numel() - k)


def ause(err, cue):
    return float((sparsification(err, cue) - sparsification(err, err)).mean() / err.mean().clamp(min=1e-9))


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    fh = open(OUT / "cues.csv", "w", newline="")
    wr, t0 = None, time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
            gt = tgt["image"][0]
            K1, K2, W1, W2, A, base = b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["base"]
            both = (W1 > 0.2 * A) & (W2 > 0.2 * A)
            m1, m2 = K1 / W1.clamp(min=EPS_W), K2 / W2.clamp(min=EPS_W)
            g = exposure_gain(b)
            y = (base.clamp(0, 1) * LUM[None, :, None, None]).sum(1, keepdim=True)
            yp = F.pad(y, (1, 1, 1, 1), mode="replicate")
            mean7 = F.avg_pool2d(F.pad(y, (3, 3, 3, 3), mode="replicate"), 7, 1)
            cues = {"dis": torch.where(both, (m1 - m2).abs().mean(1, keepdim=True), torch.zeros_like(A)),
                    "disres": torch.where(both, (m1 * g - m2).abs().mean(1, keepdim=True), torch.zeros_like(A)),
                    "dz": torch.where(both & (b["z1"] > 0) & (b["z2"] > 0), (b["z1"] - b["z2"]).abs() / b["depth"].clamp(min=1e-3), torch.zeros_like(A)),
                    "grad": torch.hypot(F.conv2d(yp, SX), F.conv2d(yp, SX.transpose(2, 3))),
                    "var": (F.avg_pool2d(F.pad(y**2, (3, 3, 3, 3), mode="replicate"), 7, 1) - mean7**2).clamp(min=0).sqrt(),
                    "lum": y, "hole": 1 - A}
            cues["disres+grad"] = None  # rank average, filled per target
            pred = base.clamp(0, 1)
            gc = torch.stack([(gt[v].flatten(1) * pred[v].flatten(1)).sum(1) / (pred[v].flatten(1) ** 2).sum(1).clamp(min=1e-6) for v in range(gt.shape[0])])
            errs = {"err": (pred - gt).abs().mean(1), "errgc": (pred * gc[:, :, None, None] - gt).abs().mean(1),
                    "errulr": (ulr_gain(b).clamp(0, 1) - gt).abs().mean(1)}
            regions = target_regions(scene, meta)
            for v in range(gt.shape[0]):
                row = {"scene": scene, "split": split_of(scene), "target": meta["target_index"][v], "both_frac": float(both[v].float().mean()),
                       "n_nlnew": int(regions[v]["nlnew"].sum())}
                cv = {k: (c[v].flatten() if c is not None else None) for k, c in cues.items()}
                cv["disres+grad"] = rank(cv["disres"]) + rank(cv["grad"])
                nlnew = torch.from_numpy(regions[v]["nlnew"]).to(DEV).flatten()
                for en, e in errs.items():
                    ev = e[v].flatten()
                    for cn, c in cv.items():
                        row[f"rho_{cn}_{en}"] = spearman(c, ev)
                        row[f"ause_{cn}_{en}"] = ause(ev, c)
                    # restricted to the pixels both views contribute to (where the two-view cues are defined)
                    bv = both[v].flatten()
                    if en == "err":
                        for cn, c in cv.items():
                            row[f"rhoB_{cn}"] = spearman(c[bv], ev[bv]) if bv.sum() >= 2000 else ""
                            row[f"auseB_{cn}"] = ause(ev[bv], c[bv]) if bv.sum() >= 2000 else ""
                    # the same question inside the unsaturated non-Lambertian region only
                    if en == "err" and nlnew.sum() >= 1000:
                        for cn, c in cv.items():
                            row[f"rhoNL_{cn}"] = spearman(c[nlnew], ev[nlnew])
                    elif en == "err":
                        for cn in cv:
                            row[f"rhoNL_{cn}"] = ""
                if wr is None:
                    wr = csv.DictWriter(fh, fieldnames=list(row))
                    wr.writeheader()
                wr.writerow(row)
            fh.flush()
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()

    rows = list(csv.DictReader(open(OUT / "cues.csv")))
    rng = np.random.default_rng(0)
    names = ["dis", "disres", "dz", "grad", "var", "lum", "hole", "disres+grad"]
    lines = [f"{len(rows)} targets, {len({r['scene'] for r in rows})} scenes; scene-level means, 95 % bootstrap intervals over scenes"]

    def scene_mean(key):
        acc = {}
        for r in rows:
            if r[key] != "":
                acc.setdefault(r["scene"], []).append(float(r[key]))
        return {s: float(np.mean(x)) for s, x in acc.items()}

    for en in ("err", "errgc", "errulr"):
        lines.append(f"\n[{en}]  cue: Spearman | AUSE | AUSE difference to the best texture cue (negative = the cue ranks the error better)")
        a = {cn: scene_mean(f"ause_{cn}_{en}") for cn in names}
        rho = {cn: scene_mean(f"rho_{cn}_{en}") for cn in names}
        best_tex = min(("grad", "var", "lum"), key=lambda c: np.mean(list(a[c].values())))
        sc = sorted(a[best_tex])
        for cn in names:
            d = np.array([a[cn][s] - a[best_tex][s] for s in sc])
            bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            lines.append(f"  {cn:12s} rho {np.mean([rho[cn][s] for s in sc]):+.3f} | AUSE {np.mean([a[cn][s] for s in sc]):.4f} | "
                         f"{d.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}) vs {best_tex}; better in {100 * np.mean(d < 0):.0f} % of scenes")
    lines.append("\n[pixels both views contribute to, released model error]  cue: Spearman | AUSE | AUSE difference to the best texture cue")
    a = {cn: scene_mean(f"auseB_{cn}") for cn in names}
    rho = {cn: scene_mean(f"rhoB_{cn}") for cn in names}
    best_tex = min(("grad", "var", "lum"), key=lambda c: np.mean(list(a[c].values())))
    sc = sorted(a[best_tex])
    for cn in names:
        d = np.array([a[cn][s] - a[best_tex][s] for s in sc])
        bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        lines.append(f"  {cn:12s} rho {np.mean([rho[cn][s] for s in sc]):+.3f} | AUSE {np.mean([a[cn][s] for s in sc]):.4f} | "
                     f"{d.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}) vs {best_tex}; better in {100 * np.mean(d < 0):.0f} % of scenes")
    lines.append("\n[inside the unsaturated non-Lambertian region, released model error]  cue: Spearman (scene means)")
    for cn in names:
        m = scene_mean(f"rhoNL_{cn}")
        lines.append(f"  {cn:12s} rho {np.mean(list(m.values())):+.3f} (n {len(m)} scenes)")
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
