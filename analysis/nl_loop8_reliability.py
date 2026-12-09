"""Loop 8: which view is right? Cross-view verification of each Gaussian from the two inputs alone.

Loop 1 showed that the angular rule loses where the farther view is the better one, and that a per pixel oracle has
about 2 dB of headroom. The angular rule cannot tell which view is right; a cross-view check can, in part:

  For a Gaussian i of view a (source pixel p, centre x_i), project x_i into view b. If its depth is right and the
  surface is diffuse, view b shows the same colour there. If its depth is wrong, it lands on the wrong pixel of b.
  The error  e_i = mean_c | I_a(p) - g I_b(pi_b(x_i)) |  (3 x 3 box filtered images, per channel gain g = median ratio)
  is therefore high for misplaced Gaussians and for view-dependent appearance, and it is asymmetric: when view a's depth
  is wrong and view b's is right, e is high for the Gaussian of a and low for the Gaussian of b at the same surface point.
  Gaussians that view b cannot verify (outside its frame, or hidden behind a nearer surface of b) get the median error.

  Reliability  r_i = exp(-e_i / tau). The compositing order and transmittance of the released model are kept, and every
  Gaussian's contribution is multiplied by r_i in the numerator and the denominator:
      C = A (w K_1^r + (1 - w) K_2^r) / (w W_1^r + (1 - w) W_2^r),   K_v^r = sum T alpha r c,   W_v^r = sum T alpha r.

Variants: base, ulr, rel_<tau> (reliability with the angular weights), relonly_<tau> (reliability with w = 0.5), for
tau in 0.03, 0.06, 0.12, 0.25. tau is chosen on split 0 and reported on split 1.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop8_reliability.py OUT_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nl_common import (DEV, EPS_W, HW, NPIX, SH_C0, Recorder, blend_buffers, ctx_zdepth, load_model, load_scene, render, render_per_view_colors,
                       reweight, scenes_all, target_regions, with_harmonics)

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
TAUS = (0.03, 0.06, 0.12, 0.25)


def cross_view_error(g, ctx):
    """(2, NPIX) colour error of every Gaussian against the other context image at its projection; verifiable mask."""
    img = F.avg_pool2d(F.pad(ctx["image"][0], (1, 1, 1, 1), mode="replicate"), 3, 1)  # (2, 3, H, W)
    z = ctx_zdepth(g, ctx)
    K, c2w = ctx["intrinsics"][0], ctx["extrinsics"][0]
    m = g.means[0].reshape(2, NPIX, 3)
    errs, oks = [], []
    for a, b in ((0, 1), (1, 0)):
        w2c = torch.linalg.inv(c2w[b])
        pc = m[a] @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ K[b].T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        grid = (uv * 2 - 1).reshape(1, HW, HW, 2)
        zb = F.grid_sample(z[b].reshape(1, 1, HW, HW), grid, mode="bilinear", align_corners=False).reshape(-1)
        ib = F.grid_sample(img[b][None], grid, mode="bilinear", align_corners=False)[0].reshape(3, -1)
        ia = img[a].reshape(3, -1)
        ok = (pc[:, 2] > 0) & (uv > 0).all(-1) & (uv < 1).all(-1) & (pc[:, 2] < 1.1 * zb)
        if ok.sum() > 500:
            gain = torch.stack([(ia[c][ok] / ib[c][ok].clamp(min=0.02)).median() for c in range(3)]).clamp(0.5, 2.0)
        else:
            gain = torch.ones(3, device=DEV)
        e = (ia - gain[:, None] * ib).abs().mean(0)
        med = e[ok].median() if ok.any() else torch.tensor(0.05, device=DEV)
        errs.append(torch.where(ok, e, med))
        oks.append(ok)
    return torch.stack(errs), torch.stack(oks)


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
            V = tgt["image"].shape[1]
            A, w = b["A"], b["w_ulr"]
            e, ok = cross_view_error(g, ctx)
            variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], A, w)}
            for tau in TAUS:
                r = torch.exp(-e / tau).reshape(-1)  # (G,)
                h = g.harmonics * r[None, :, None, None]
                h[..., 0] = h[..., 0] + ((0.5 * r - 0.5) / SH_C0)[None, :, None]  # colour scaled by r after the +0.5 offset
                Kr = render(with_harmonics(g, h), tgt)
                h1 = h.clone()
                h1[:, NPIX:] = 0
                h1[:, NPIX:, :, 0] = -10.0
                K1r = render(with_harmonics(g, h1), tgt)
                K2r = (Kr - K1r).clamp(min=0)
                ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
                ind[:, :NPIX, 0] = r[:NPIX]
                ind[:, NPIX:, 1] = r[NPIX:]
                aux = render_per_view_colors(g, tgt, ind)
                W1r, W2r = aux[:, 0:1], aux[:, 1:2]

                def mix(ww):
                    den = ww * W1r + (1 - ww) * W2r
                    return torch.where(den > EPS_W, A * (ww * K1r + (1 - ww) * K2r) / den.clamp(min=EPS_W), b["base"])
                variants[f"rel_{tau:g}"] = mix(w)
                variants[f"relonly_{tau:g}"] = mix(0.5)
            ex = [{"verifiable_frac": float(ok.float().mean()), "err_median": float(e[ok].median()) if ok.any() else "",
                   "err_p90": float(torch.quantile(e[ok], 0.9)) if ok.any() else ""}] * V
            rec.add(scene, meta, tgt["image"][0], variants, target_regions(scene, meta), extra=ex)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
