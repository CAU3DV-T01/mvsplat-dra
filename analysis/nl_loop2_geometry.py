"""Loop 2 (non-Lambertian methods): geometry interventions on the frozen model, no training.

Question: is the excess target error in non-Lambertian regions caused by where MVSplat places the Gaussians
(matching failure), and does a geometry source that does not rely on photo-consistency repair it?

Geometry sources
  mono    Depth Anything V2 (Metric Indoor Base) of each context view, mapped to the MVSplat scale by a trimmed
          least squares fit  1 / z_mvsplat = a / z_mono + b  on that view's pixels outside the non-Lambertian mask
  dif     MVSplat run on the Careaga and Aksoy diffuse images (specular residual removed, re-encoded with
          gamma 1 / 2.2), so the cost volume matches a more photo-consistent signal; geometry (centres, covariances,
          opacities) is taken from this run and the colours from the run on the original images

Where the geometry is replaced (context pixels)
  all       everywhere
  nl        detector mask of the context view (Marigold residual, Careaga residual or SAM 3 reflection prompts)
  nlnew     nl outside the saturated light regions
  ctrl      the nlnew mask of a different scene (same size distribution, unrelated location): the control of the plan
  incons    pixels whose depth disagrees with the other view by more than 10 % after projection

Variants: base, mono_all, mono_nl, mono_nlnew, mono_ctrl, mono_incons, dif_all, dif_nl, dif_nlnew, dif_ctrl,
          difimg (geometry and colour from the diffuse run: what removing the residual from the input costs)

Usage (mvsplat env, from MVSplat/):  PYTHONPATH=../analysis python ../analysis/nl_loop2_geometry.py OUT_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nl_common import (DEV, HW, NPIX, O, Recorder, context_regions, ctx_zdepth, load_model, load_scene, render, scenes_all,
                       set_depth, target_regions, with_fields)

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
MONO, INTR = O / "nl_methods" / "mono_depth", O / "nl_methods" / "intrinsic_ctx"


def fit_disparity(u, t, ok):
    """Trimmed least squares t ~ a u + b on the pixels ok; three rounds, each drops the 20 % largest residuals."""
    keep = ok.clone()
    a, b = torch.tensor(1.0, device=DEV), torch.tensor(0.0, device=DEV)
    for _ in range(3):
        uu, tt = u[keep], t[keep]
        if uu.numel() < 100:
            break
        A = torch.stack([uu, torch.ones_like(uu)], 1)
        sol = torch.linalg.lstsq(A, tt[:, None]).solution[:, 0]
        a, b = sol[0], sol[1]
        r = (a * u + b - t).abs()
        keep = ok & (r <= torch.quantile(r[ok], 0.8))
    return a, b


def cross_view_inconsistency(g, ctx):
    """(2, NPIX) relative depth disagreement of each view's Gaussian centres against the other view's depth map."""
    z = ctx_zdepth(g, ctx)
    K, c2w = ctx["intrinsics"][0], ctx["extrinsics"][0]
    m = g.means[0].reshape(2, NPIX, 3)
    out = []
    for a, b in ((0, 1), (1, 0)):
        w2c = torch.linalg.inv(c2w[b])
        pc = m[a] @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ K[b].T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        zb = F.grid_sample(z[b].reshape(1, 1, HW, HW), (uv * 2 - 1).reshape(1, HW, HW, 2), mode="bilinear", align_corners=False).reshape(-1)
        rel = (pc[:, 2] - zb).abs() / zb.clamp(min=1e-6)
        valid = (pc[:, 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
        out.append(torch.where(valid, rel, torch.zeros_like(rel)))
    return torch.stack(out)


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    rec = Recorder(OUT)
    t0 = time.time()
    all_scenes = scenes_all()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            gt = tgt["image"][0]
            z = ctx_zdepth(g, ctx)  # (2, NPIX)
            cr = context_regions(scene, meta)
            f = lambda a: torch.from_numpy(a).to(DEV).reshape(2, NPIX)  # noqa: E731
            nl, nlnew = f(cr["nl"]), f(cr["nlnew"])
            # control mask: nlnew mask of the next scene (cyclic) that has one
            ctrl = torch.zeros_like(nlnew)
            for k in range(1, 30):
                other = all_scenes[(all_scenes.index(scene) + k) % len(all_scenes)]
                _, _, meta_o = load_scene(other)
                c = context_regions(other, meta_o)["nlnew"]
                if c.reshape(2, -1).sum(1).min() >= 200:
                    ctrl = f(c)
                    break
            incons_map = cross_view_inconsistency(g, ctx)
            incons = incons_map > 0.1
            everywhere = torch.ones_like(nl)

            # monocular depth mapped to the MVSplat scale
            dm = torch.from_numpy(np.load(MONO / f"{scene}.npz")["depth"].astype(np.float32)).to(DEV).reshape(2, NPIX)
            z_mono, fit = [], []
            for v in range(2):
                a, b = fit_disparity(1 / dm[v], 1 / z[v], ~nl[v])
                z_mono.append(1 / (a / dm[v] + b).clamp(min=0.01, max=1.0))
                fit.append((float(a), float(b)))
            z_mono = torch.stack(z_mono)
            rel_mono = (z_mono - z).abs() / z

            # geometry from the run on the diffuse images
            dz = np.load(INTR / f"{scene}.npz")
            dif = torch.from_numpy(dz["dif"].astype(np.float32)).to(DEV).clamp(0, 1) ** (1 / 2.2)
            ctx_d = dict(ctx)
            ctx_d["image"] = dif[None]
            gd = encoder(ctx_d, 0, deterministic=False)
            z_dif = ctx_zdepth(gd, ctx)
            rel_dif = (z_dif - z).abs() / z

            def swap(mask):  # geometry of the diffuse run inside mask, colours of the original run
                m = mask.reshape(1, 2 * NPIX)
                return with_fields(g, means=torch.where(m[..., None], gd.means, g.means),
                                   covariances=torch.where(m[..., None, None], gd.covariances, g.covariances),
                                   opacities=torch.where(m, gd.opacities, g.opacities))

            variants = {"base": render(g, tgt)}
            for name, mask in (("all", everywhere), ("nl", nl), ("nlnew", nlnew), ("ctrl", ctrl), ("incons", incons)):
                variants[f"mono_{name}"] = render(set_depth(g, ctx, z_mono, mask), tgt)
            for name, mask in (("all", everywhere), ("nl", nl), ("nlnew", nlnew), ("ctrl", ctrl)):
                variants[f"dif_{name}"] = render(swap(mask), tgt)
            variants["difimg"] = render(gd, tgt)

            regions = target_regions(scene, meta)
            mean_in = lambda a, m: float(a[m].mean()) if m.sum() >= 50 else ""  # noqa: E731
            ex = {"nl_ctx_frac": float(nl.float().mean()), "nlnew_ctx_frac": float(nlnew.float().mean()), "ctrl_ctx_frac": float(ctrl.float().mean()),
                  "incons_frac": float(incons.float().mean()), "incons_in_nlnew": mean_in(incons.float(), nlnew), "incons_in_rest": mean_in(incons.float(), ~nl),
                  "relmono_in_nlnew": mean_in(rel_mono, nlnew), "relmono_in_rest": mean_in(rel_mono, ~nl),
                  "reldif_in_nlnew": mean_in(rel_dif, nlnew), "reldif_in_rest": mean_in(rel_dif, ~nl),
                  "mono_a0": fit[0][0], "mono_b0": fit[0][1], "mono_a1": fit[1][0], "mono_b1": fit[1][1]}
            rec.add(scene, meta, gt, variants, regions, extra=[ex] * gt.shape[0])
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done: {len(scenes)} scenes in {(time.time() - t0) / 60:.1f} min; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
