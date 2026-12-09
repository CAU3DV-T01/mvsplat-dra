"""Loop 4: evaluation of the training-free rule on the 483 analysis scenes, with the non-Lambertian error measure of the
detector study, and two further probes of the frozen model's view dependence.

Variants
  base        released model
  ulr         angular (Unstructured Lumigraph) weighting of the two views' contributions
  ulr_gain    ulr after exposure interpolation between the two views (the proposed rule)
  ulr_sat     ulr_gain, except that pixels where either view's mean colour is saturated (luminance >= 0.92) take the
              brighter of the two colours: a clipped highlight mixed with an unclipped colour is biased low
  sh_x        released model with its spherical harmonics above degree 0 multiplied by x (0.5, 1.5, 2, 3): does the
              model under-use or over-use view dependence?
  opix        per pixel oracle weight (upper bound of any blending rule; sees the target)

Extra column mx_<variant>: matched excess of the absolute error in the unsaturated non-Lambertian region of the target
(detector union outside the 3 px dilated saturated lights) over the rest of the image (outside a 12 px margin), compared
within 100 strata of ground-truth gradient magnitude x luminance (the 'new region, 100 strata' measure of
analysis/specular_detectors_round2_full.py). It is the error that the region carries beyond what its texture and
brightness explain.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop4_final_eval.py OUT_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, sobel

from nl_common import (DEV, EPS_W, HW, Recorder, blend_buffers, exposure_gain, load_model, load_scene, lum_np, render, reweight, scenes_all,
                       target_regions, with_harmonics)

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
GRID = torch.linspace(0, 1, 11, device=DEV)
LUM = torch.tensor([0.299, 0.587, 0.114], device=DEV)


def matched_excess(err, gt_u8, region, rest, n_g=10, n_l=10):
    lum = lum_np(gt_u8)
    g = np.hypot(sobel(lum, 0), sobel(lum, 1))
    st = np.digitize(g, np.quantile(g, np.linspace(0, 1, n_g + 1)[1:-1])) * n_l + np.digitize(lum, np.quantile(lum, np.linspace(0, 1, n_l + 1)[1:-1]))
    d, w = [], []
    for k in range(n_g * n_l):
        a, c = region & (st == k), rest & (st == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(err[a].mean() - err[c].mean())
            w.append(a.sum())
    return float(np.average(d, weights=w)) if w else float("nan")


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    rec = Recorder(OUT)
    t0 = time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            b = blend_buffers(g, ctx, tgt)
            gt = tgt["image"][0]
            V = gt.shape[0]
            K1, K2, W1, W2, A, w, wp = b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"], b["w_pos"]
            gain = exposure_gain(b)
            K1g, K2g = K1 * gain ** (1 - wp), K2 * gain ** (-wp)
            ulr_g = reweight(K1g, K2g, W1, W2, A, w)
            m1, m2 = K1g / W1.clamp(min=EPS_W), K2g / W2.clamp(min=EPS_W)
            both = (W1 > 0.2 * A) & (W2 > 0.2 * A) & (A > 0.3)
            sat = both & (torch.maximum((m1 * LUM[None, :, None, None]).sum(1, keepdim=True), (m2 * LUM[None, :, None, None]).sum(1, keepdim=True)) >= 0.92)
            variants = {"base": b["base"], "ulr": reweight(K1, K2, W1, W2, A, w), "ulr_gain": ulr_g,
                        "ulr_sat": torch.where(sat, A * torch.maximum(m1, m2), ulr_g)}
            for x in (0.5, 1.5, 2.0, 3.0):
                h = g.harmonics.clone()
                h[..., 1:] *= x
                variants[f"sh_{x:g}"] = render(with_harmonics(g, h), tgt)
            stack = torch.stack([reweight(K1, K2, W1, W2, A, ww) for ww in GRID])
            best = ((stack.clamp(0, 1) - gt[None]) ** 2).mean(2).argmin(0)
            variants["opix"] = torch.gather(stack, 0, best[None, :, None].expand(1, V, 3, HW, HW))[0]

            regions = target_regions(scene, meta)
            extra = []
            for v in range(V):
                nl, lm = regions[v]["nl"], regions[v]["lum"]
                new = nl & ~binary_dilation(lm, iterations=3)
                rest = ~binary_dilation(nl | lm, iterations=12)
                ex = {"n_new": int(new.sum()), "n_restfar": int(rest.sum()), "sat_frac": float(sat[v].float().mean()),
                      "gain_luma": float((gain[v, :, 0, 0] * LUM).sum()), "w_pos": float(wp[v])}
                ok = new.sum() >= 150 and rest.sum() >= 500
                for name, img in variants.items():
                    err = (img[v].clamp(0, 1) - gt[v]).abs().mean(0).cpu().numpy()
                    ex[f"mx_{name}"] = matched_excess(err, meta["target_gt_u8"][v], new, rest) if ok else ""
                    ex[f"errnew_{name}"] = float(err[new].mean()) if ok else ""
                    ex[f"errrest_{name}"] = float(err[rest].mean()) if ok else ""
                extra.append(ex)
            rec.add(scene, meta, gt, variants, regions, extra=extra)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
