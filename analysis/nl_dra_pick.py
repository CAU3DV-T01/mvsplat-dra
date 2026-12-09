"""Picks held-out targets where a DRA run is closest to GT in covered non-Lambertian pixels (12/9), by a fixed rule:
nlnew & (A >= 0.95) covers >= 3 % of the image, holes (A < 0.5) cover < 0.2 %, ranked by the PSNR gain over MVSplat in
that region. Writes picks.csv (top --top targets) for nl_dra_cases.py --root <held-out root> --cases ...

Usage (from MVSplat/, PYTHONPATH=../analysis): python ../analysis/nl_dra_pick.py RUN OUT_CSV [--limit 0] [--top 8]
"""

import argparse
import csv

import numpy as np
import torch

import nl_dra as D
from nl_common import blend_buffers, load_model

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("out_csv")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--top", type=int, default=8)
a = ap.parse_args()
enc, _ = load_model()
net, ck = D.load_net(a.run)
rows = []
ps = lambda se: -10 * np.log10(max(se, 1e-10))  # noqa: E731
with torch.no_grad():
    for key, ctx, tgt, e in D.heldout_iter(enc, a.limit):
        b = blend_buffers(enc(ctx, 0, deterministic=False), ctx, tgt)
        x, c, oks, _ = D.gbuffer(b, ctx, tgt, ck["feats"])
        C = D.compose(net(x), b, c, oks)[0]
        gt = tgt["image"][0]
        regions, _ = D.scene_regions(key, gt)
        A = b["A"][:, 0].cpu().numpy()
        for v in range(gt.shape[0]):
            m = regions[v]["nlnew"] & (A[v] >= 0.95)
            if m.mean() < 0.03 or (A[v] < 0.5).mean() >= 0.002:
                continue
            sb = ((b["base"][v].clamp(0, 1) - gt[v]) ** 2).mean(0).cpu().numpy()
            sd = ((C[v].clamp(0, 1) - gt[v]) ** 2).mean(0).cpu().numpy()
            rows.append({"case": f"{key}:{int(e['target'][v])}", "frac_nlcov": round(float(m.mean()), 4),
                         "gain_nlcov": round(ps(sd[m].mean()) - ps(sb[m].mean()), 3), "gain_image": round(ps(sd.mean()) - ps(sb.mean()), 3)})
rows.sort(key=lambda r: -r["gain_nlcov"])
with open(a.out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
g = np.array([r["gain_nlcov"] for r in rows])
print(f"{len(rows)} eligible targets; nlnew-covered gain: median {np.median(g):+.3f} dB, > 0.5 dB in {np.mean(g > 0.5) * 100:.1f} %, > 1 dB in {np.mean(g > 1) * 100:.1f} %")
for r in rows[: a.top]:
    print(r)
