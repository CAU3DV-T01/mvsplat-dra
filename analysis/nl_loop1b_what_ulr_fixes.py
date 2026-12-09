"""Loop 1b: what does target-aware view weighting fix, and can simple variants of the rule do better?

The angular rule changes each pixel by delta = ulr - base, a shift toward the colour of the nearer context view.
  ulr_low    base + lowpass(delta)            (Gaussian, sigma 6 px): the smooth part of the shift, that is,
             differences of exposure, white balance and broad view-dependent shading between the two views
  ulr_high   base + delta - lowpass(delta):   the fine part, that is, texture and edges of the two views that do
             not land on the same target pixels (misregistration, ghosting, blur) and small highlights
If the gain of ulr comes mostly from ulr_high, the rule mainly removes misregistration; if from ulr_low, it mainly
corrects view-dependent brightness and colour.

Simple variants of the rule (to be chosen on split 0 and reported on split 1):
  shrink_s   w = 0.5 + s (w_ulr - 0.5), s in {0.6, 0.8}
  sharp_g    w = w_ulr^g / (w_ulr^g + (1 - w_ulr)^g), g in {1.5, 2}
  ulr_gain   ulr after bringing both views to one exposure: per channel gain g = median ratio of the two views'
             mean colours on pixels both contribute to; view 1 is multiplied by g^(1 - w_pos), view 2 by g^(-w_pos)
  gain       the same exposure harmonisation with w = 0.5 (no angular rule)
Model symmetry check:
  swap       the released model with the two context views given in the opposite order

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop1b_what_ulr_fixes.py OUT_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nl_common import DEV, EPS_W, Recorder, blend_buffers, load_model, load_scene, render, reweight, scenes_all, target_regions

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SIGMA = 6.0
k = torch.arange(-18, 19, device=DEV).float()
KERN = torch.exp(-0.5 * (k / SIGMA) ** 2)
KERN = KERN / KERN.sum()


def lowpass(x):
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (18, 18, 0, 0), mode="reflect"), KERN.reshape(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, 18, 18), mode="reflect"), KERN.reshape(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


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
            b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
            K1, K2, W1, W2, A, w = b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]
            rw = lambda ww, k1=K1, k2=K2: reweight(k1, k2, W1, W2, A, ww)  # noqa: E731
            base, ulr = b["base"], rw(w)
            delta = ulr - base
            low = lowpass(delta)
            variants = {"base": base, "ulr": ulr, "ulr_low": base + low, "ulr_high": base + delta - low,
                        "shrink_0.6": rw(0.5 + 0.6 * (w - 0.5)), "shrink_0.8": rw(0.5 + 0.8 * (w - 0.5)),
                        "sharp_1.5": rw(w**1.5 / (w**1.5 + (1 - w) ** 1.5 + 1e-8)), "sharp_2": rw(w**2 / (w**2 + (1 - w) ** 2 + 1e-8))}
            # exposure harmonisation at blend time
            both = (W1 > 0.2 * A) & (W2 > 0.2 * A) & (A > 0.3)
            m1, m2 = K1 / W1.clamp(min=EPS_W), K2 / W2.clamp(min=EPS_W)
            V = base.shape[0]
            g = torch.ones((V, 3, 1, 1), device=DEV)
            for v in range(V):
                bm = both[v, 0]
                if bm.sum() > 500:
                    g[v, :, 0, 0] = torch.stack([(m2[v, c][bm] / m1[v, c][bm].clamp(min=0.02)).median() for c in range(3)]).clamp(0.5, 2.0)
            wp = b["w_pos"]
            K1g, K2g = K1 * g ** (1 - wp), K2 * g ** (-wp)
            variants["ulr_gain"] = rw(w, K1g, K2g)
            variants["gain"] = rw(0.5, K1g, K2g)
            # the two context views in the opposite order
            ctx_s = {key: val.flip(1) for key, val in ctx.items()}
            variants["swap"] = render(encoder(ctx_s, 0, deterministic=False), tgt)
            ex = [{"gain_luma": float((g[v, :, 0, 0] * torch.tensor([0.299, 0.587, 0.114], device=DEV)).sum()), "w_pos": float(wp[v])} for v in range(V)]
            rec.add(scene, meta, tgt["image"][0], variants, target_regions(scene, meta), extra=ex)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
