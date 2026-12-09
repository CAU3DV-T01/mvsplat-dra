"""Coverage diagnostic of DRA (12/9): how much of the gain comes from pixels the frozen model leaves (partly) empty.

The panels of dra_R showed that the largest nlnew gains are target pixels outside both context frusta, where MVSplat
renders black and DRA paints a flat colour. This script splits every held-out target by the accumulated opacity A of
the joint render: cov (A >= 0.95), part (0.5 <= A < 0.95), hole (A < 0.5), and crosses cov with the Marigold regions.
It adds a training-free control, ulr_fill = ULR + (1 - A) * (mean colour of the two context images), the trivial way
to fill empty pixels.

Usage (from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_dra_coverage.py OUT_TXT RUN_R RUN_L [--limit 300]
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import nl_dra as D
from nl_common import blend_buffers, load_model, reweight

ap = argparse.ArgumentParser()
ap.add_argument("out_txt")
ap.add_argument("run_r")
ap.add_argument("run_l")
ap.add_argument("--limit", type=int, default=300)
a = ap.parse_args()

encoder, _ = load_model()
nets = {"R": D.load_net(a.run_r), "L": D.load_net(a.run_l)}
acc, frac = {}, []
with torch.no_grad():
    for key, ctx, tgt, entry in D.heldout_iter(encoder, a.limit):
        b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
        ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
        mu = ctx["image"][0].mean((0, 2, 3)).view(1, 3, 1, 1)
        V = {"base": b["base"], "ulr": ulr, "ulr_fill": ulr + (1 - b["A"]).clamp(0, 1) * mu}
        for n, (net, ck) in nets.items():
            x, cands, oks, _ = D.gbuffer(b, ctx, tgt, ck["feats"])
            V["dra_" + n] = D.compose(net(x), b, cands, oks)[0]
        gt = tgt["image"][0]
        regions, _ = D.scene_regions(key, gt)
        A = b["A"][:, 0].cpu().numpy()
        for v in range(gt.shape[0]):
            cov, hole, r = A[v] >= 0.95, A[v] < 0.5, regions[v]
            masks = {"all": r["all"], "cov": cov, "part": ~cov & ~hole, "hole": hole,
                     "nlnew_cov": r["nlnew"] & cov, "rest_cov": r["rest"] & cov, "lum_cov": r["lum"] & cov,
                     "nlnew_notcov": r["nlnew"] & ~cov}
            frac.append({k: float(m.mean()) for k, m in masks.items()} | {"nlnew_in_notcov": float((r["nlnew"] & ~cov).sum() / max(r["nlnew"].sum(), 1))})
            for name, img in V.items():
                se = ((img[v].clamp(0, 1) - gt[v]) ** 2).mean(0).cpu().numpy()
                for rn, m in masks.items():
                    s = acc.setdefault((key, name, rn), [0.0, 0])
                    s[0] += float(se[m].sum())
                    s[1] += int(m.sum())

rng, scenes = np.random.default_rng(0), sorted({k[0] for k in acc})
names = ["base", "ulr", "ulr_fill", "dra_R", "dra_L"]
lines = [f"{len(scenes)} held-out scenes, {len(frac)} targets; coverage A of the frozen joint render",
         "mean pixel fraction per target: " + ", ".join(f"{k} {100 * np.mean([f[k] for f in frac]):.1f} %" for k in frac[0]), ""]
for rn in ("all", "cov", "part", "hole", "nlnew_cov", "rest_cov", "lum_cov", "nlnew_notcov"):
    ss = [s for s in scenes if acc[(s, "base", rn)][1] >= 500]
    if len(ss) < 10:
        continue
    ps = {n: np.array([-10 * np.log10(max(acc[(s, n, rn)][0] / acc[(s, n, rn)][1], 1e-10)) for s in ss]) for n in names}
    lines.append(f"[{rn}: {len(ss)} scenes with >= 500 px; per-scene PSNR from summed squared error]")
    lines.append("  " + "  ".join(f"{n} {ps[n].mean():.3f}" for n in names))
    for x, y in (("ulr_fill", "ulr"), ("dra_R", "ulr"), ("dra_R", "ulr_fill"), ("dra_L", "ulr_fill"), ("dra_R", "dra_L")):
        lines.append(f"  {x:8s} - {y:8s} {D.boot(ps[x] - ps[y], rng)}")
tot = {n: sum(acc[(s, n, "all")][0] for s in scenes) for n in names}
for x, y in (("ulr", "dra_R"), ("ulr_fill", "dra_R"), ("ulr", "ulr_fill")):
    d = tot[x] - tot[y]
    share = {rn: sum(acc[(s, x, rn)][0] - acc[(s, y, rn)][0] for s in scenes) / d for rn in ("cov", "part", "hole")} if d else {}
    lines.append(f"share of the total squared-error reduction {x} -> {y} by region: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in share.items()))
print("\n".join(lines))
Path(a.out_txt).write_text("\n".join(lines) + "\n")
