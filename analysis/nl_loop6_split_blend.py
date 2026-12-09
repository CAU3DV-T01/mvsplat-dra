"""Loop 6: diffuse / non-diffuse split of the view weighting (the shading split of GaussianShader, Ref-NeRF and 3DGS-DR,
c = c_diffuse + c_specular, applied to how the two views are mixed).

Physics: the diffuse colour of a surface point does not depend on the viewing direction, the specular part does. If the
gain of the angular rule came from view-dependent appearance, weighting only the non-diffuse part by angle would be
enough, and the diffuse part could keep the released model's mixing. If the gain comes from geometry (the nearer view's
Gaussians land closer to the right target pixel), the diffuse part needs the angular weights as well.

Each context pixel is split with the Careaga and Aksoy decomposition: S = max(I - D^(1/2.2), 0) in the model's colour
space, D the linear diffuse image. Rasterisation is linear in colour, so the contribution of view v splits as
K_v = K_v^D + K_v^S, with K_v^S the render of S through the unchanged Gaussians of view v. The output is

    C = A (w_D K_1^D + (1 - w_D) K_2^D) / (w_D W_1 + (1 - w_D) W_2) + A (w_S K_1^S + (1 - w_S) K_2^S) / (w_S W_1 + (1 - w_S) W_2).

Variants (w_D, w_S):  base (0.5, 0.5), ulr (ulr, ulr), d_only (ulr, 0.5), s_only (0.5, ulr), s_sharp (ulr, ulr sharpened
with exponent 3: the highlight of the nearer view), s_none (ulr, non-diffuse part removed), s_min (ulr, the smaller of the
two views' non-diffuse contributions: the classic minimum estimate applied to the residual only).

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop6_split_blend.py OUT_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from nl_common import DEV, EPS_W, NPIX, O, Recorder, blend_buffers, load_model, load_scene, render, scenes_all, target_regions

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
INTR = O / "nl_methods" / "intrinsic_ctx"


def mix(Ka, Kb, W1, W2, A, w):
    den = w * W1 + (1 - w) * W2
    return torch.where(den > EPS_W, A * (w * Ka + (1 - w) * Kb) / den.clamp(min=EPS_W), Ka + Kb)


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
            K1, K2, W1, W2, A, w = b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]
            dif = torch.from_numpy(np.load(INTR / f"{scene}.npz")["dif"].astype(np.float32)).to(DEV).clamp(0, 1) ** (1 / 2.2)
            S = (ctx["image"][0] - dif).clamp(0, 1)  # (2, 3, H, W)
            col = S.permute(0, 2, 3, 1).reshape(2 * NPIX, 3)
            c1, c2 = col.clone(), col.clone()
            c1[NPIX:] = 0
            c2[:NPIX] = 0
            # the non-diffuse part cannot exceed what the view contributes in total
            K1s, K2s = torch.minimum(render(g, tgt, colors=c1), K1), torch.minimum(render(g, tgt, colors=c2), K2)
            K1d, K2d = K1 - K1s, K2 - K2s
            sharp = w**3 / (w**3 + (1 - w) ** 3 + 1e-8)
            both = (W1 > 0.2 * A) & (W2 > 0.2 * A)
            s1, s2 = K1s / W1.clamp(min=EPS_W), K2s / W2.clamp(min=EPS_W)
            d_ulr = mix(K1d, K2d, W1, W2, A, w)
            variants = {"base": b["base"], "ulr": mix(K1, K2, W1, W2, A, w),
                        "d_only": d_ulr + mix(K1s, K2s, W1, W2, A, 0.5), "s_only": mix(K1d, K2d, W1, W2, A, 0.5) + mix(K1s, K2s, W1, W2, A, w),
                        "s_sharp": d_ulr + mix(K1s, K2s, W1, W2, A, sharp), "s_none": d_ulr,
                        "s_min": d_ulr + torch.where(both, A * torch.minimum(s1, s2), mix(K1s, K2s, W1, W2, A, w))}
            ex = [{"s_share": float((K1s + K2s)[v].mean() / b["base"][v].mean().clamp(min=1e-6))} for v in range(K1.shape[0])]
            rec.add(scene, meta, tgt["image"][0], variants, target_regions(scene, meta), extra=ex)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
