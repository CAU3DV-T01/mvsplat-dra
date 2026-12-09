"""Loop 7: anatomy of the error that the unsaturated non-Lambertian region carries beyond texture and brightness.

For the released model, the angular + exposure rule and the per pixel oracle, the signed error e = prediction - target is
split with a Gaussian low pass (sigma 6 px):
  low    |lowpass(e)|        broad differences of brightness and colour (view-dependent shading, exposure)
  high   |e - lowpass(e)|    fine differences (misplaced or blurred texture and highlights)
and the matched excess of each part (region against the rest of the image, within 100 strata of ground-truth gradient
magnitude x luminance, as in loop 4) is recorded. The signed luminance error is recorded as well:
  bias   matched excess of the signed luminance error: negative = the region is rendered darker than the rest of the image
         at equal texture and brightness (dimmed highlights)

Output: OUT_DIR/anatomy.csv (per target) and summary.txt.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop7_excess_anatomy.py OUT_DIR [--limit N]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, sobel

from nl_common import DEV, HW, blend_buffers, load_model, load_scene, lum_np, reweight, scenes_all, target_regions, ulr_gain

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
PROJ = Path(__file__).resolve().parent.parent
GRID = torch.linspace(0, 1, 11, device=DEV)
LUM = torch.tensor([0.299, 0.587, 0.114], device=DEV)
SIGMA = 6.0
kk = torch.arange(-18, 19, device=DEV).float()
KERN = torch.exp(-0.5 * (kk / SIGMA) ** 2)
KERN = KERN / KERN.sum()


def lowpass(x):
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (18, 18, 0, 0), mode="reflect"), KERN.reshape(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 18, 18), mode="reflect"), KERN.reshape(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def strata(gt_u8, n=10):
    lum = lum_np(gt_u8)
    g = np.hypot(sobel(lum, 0), sobel(lum, 1))
    q = lambda a: np.quantile(a, np.linspace(0, 1, n + 1)[1:-1])  # noqa: E731
    return np.digitize(g, q(g)) * n + np.digitize(lum, q(lum))


def matched(val, st, region, rest):
    d, w = [], []
    for k in np.unique(st[region]):
        a, c = region & (st == k), rest & (st == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(val[a].mean() - val[c].mean())
            w.append(a.sum())
    return float(np.average(d, weights=w)) if w else float("nan")


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    fh = open(OUT / "anatomy.csv", "w", newline="")
    wr, t0 = None, time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
            gt = tgt["image"][0]
            V = gt.shape[0]
            stack = torch.stack([reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], w) for w in GRID])
            best = ((stack.clamp(0, 1) - gt[None]) ** 2).mean(2).argmin(0)
            variants = {"base": b["base"], "rule": ulr_gain(b), "opix": torch.gather(stack, 0, best[None, :, None].expand(1, V, 3, HW, HW))[0]}
            regions = target_regions(scene, meta)
            for v in range(V):
                nl, lm = regions[v]["nl"], regions[v]["lum"]
                new = nl & ~binary_dilation(lm, iterations=3)
                rest = ~binary_dilation(nl | lm, iterations=12)
                if new.sum() < 150 or rest.sum() < 500:
                    continue
                st = strata(meta["target_gt_u8"][v])
                row = {"scene": scene, "target": meta["target_index"][v], "n_new": int(new.sum())}
                for name, img in variants.items():
                    e = (img.clamp(0, 1) - gt)[v : v + 1]
                    lo = lowpass(e)
                    parts = {"all": e.abs().mean(1)[0], "low": lo.abs().mean(1)[0], "high": (e - lo).abs().mean(1)[0],
                             "bias": (e * LUM[None, :, None, None]).sum(1)[0]}
                    for pn, pv in parts.items():
                        a = pv.cpu().numpy()
                        row[f"mx_{pn}_{name}"] = matched(a, st, new, rest)
                        row[f"reg_{pn}_{name}"] = float(a[new].mean())
                        row[f"rest_{pn}_{name}"] = float(a[rest].mean())
                if wr is None:
                    wr = csv.DictWriter(fh, fieldnames=list(row))
                    wr.writeheader()
                wr.writerow(row)
            fh.flush()
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()

    rows = list(csv.DictReader(open(OUT / "anatomy.csv")))
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"))}
    rng = np.random.default_rng(0)
    lines = []
    for grp in ("random", "outlier"):
        rs = [r for r in rows if origin.get(r["scene"]) == grp]
        sc = sorted({r["scene"] for r in rs})
        lines.append(f"[{grp}] {len(sc)} scenes: matched excess in the unsaturated non-Lambertian region (mean over scenes, 95 % interval) | region mean | rest mean")
        for name in ("base", "rule", "opix"):
            for pn in ("all", "low", "high", "bias"):
                def per_scene(key):
                    acc = {}
                    for r in rs:
                        if r[key] not in ("", "nan"):
                            acc.setdefault(r["scene"], []).append(float(r[key]))
                    return np.array([np.mean(acc[s]) for s in sc if s in acc])
                a = per_scene(f"mx_{pn}_{name}")
                bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
                lines.append(f"  {name:5s} {pn:5s} {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to {np.quantile(bs, 0.975):+.5f}), > 0 in {100 * np.mean(a > 0):.0f} % | "
                             f"{per_scene(f'reg_{pn}_{name}').mean():+.4f} | {per_scene(f'rest_{pn}_{name}').mean():+.4f}")
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
