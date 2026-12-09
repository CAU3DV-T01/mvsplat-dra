"""Loop 1 (non-Lambertian methods): how the two context views are mixed in the target render.

MVSplat places one Gaussian per context pixel, so a surface seen in both context views is covered by
two sets of Gaussians. Each set carries the colour of its own view. In the joint render a target pixel is

    C = K_1 + K_2,   K_v = sum over Gaussians i of view v of  T_i * alpha_i * c_i ,
    A = W_1 + W_2,   W_v = sum over Gaussians i of view v of  T_i * alpha_i ,

with T_i the transmittance in the joint depth order. The mean colour that view v contributes is K_v / W_v.
This script measures, without any training:

  base        C (the released model)
  dc          C with the harmonics above degree 0 set to zero (how much view dependence the model expresses)
  w(x)        A * (w K_1 + (1 - w) K_2) / (w W_1 + (1 - w) W_2); w = 0.5 gives base exactly
    ulr       w from the angles between the target ray and the two context rays at the surface point
              (Unstructured Lumigraph weights: w = theta_2 / (theta_1 + theta_2))
    pos       one w per image from the camera centre distances
    v1 / v2   w = 1 / w = 0 (colour of one view wherever it is available)
    near      w = 1 if view 1 is the nearer camera, else 0
    oimg      best single w per image on a grid (oracle, sees the target)
    opix      best w per pixel on a grid (oracle upper bound of any per-pixel blending rule)
  min / max   A * min(K_1 / W_1, K_2 / W_2) where both views contribute (min = classic diffuse estimate)

Outputs (OUT_DIR): regions.csv (scene, target, variant, region, n, sse, sae), targets.csv (image metrics and
diagnostics per target and variant).

Usage (mvsplat env, from MVSplat/):  python ../analysis/nl_loop1_view_blend.py OUT_DIR [--limit N]
"""

import argparse
import csv
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

from nl_common import DEV, HW, NPIX, load_model, load_scene, psnr_t, render, render_per_view_colors, scenes_all, split_of, target_regions, view_space_depth, with_harmonics

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
GRID = torch.linspace(0, 1, 11, device=DEV)
EPS = 1e-4
LUM = torch.tensor([0.299, 0.587, 0.114], device=DEV)


def reweight(K1, K2, W1, W2, A, w):
    """w: scalar, (V, 1, H, W) or broadcastable. Returns the reweighted render."""
    num = w * K1 + (1 - w) * K2
    den = w * W1 + (1 - w) * W2
    return torch.where(den > EPS, A * num / den.clamp(min=EPS), K1 + K2)


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    lp_net = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    fr = open(OUT / "regions.csv", "w", newline="")
    ft = open(OUT / "targets.csv", "w", newline="")
    wr = csv.writer(fr)
    wr.writerow(["scene", "split", "target", "variant", "region", "n", "sse", "sae"])
    wt = None
    t0, repro = time.time(), []
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            gt = tgt["image"][0]  # (V, 3, H, W)
            V = gt.shape[0]
            base = render(g, tgt)
            repro.append(float(((base.clamp(0, 1) * 255).round() - torch.from_numpy(meta["target_pred_u8"]).to(DEV).float()).abs().max()))

            # dc only
            h = g.harmonics.clone()
            h[..., 1:] = 0
            dc = render(with_harmonics(g, h), tgt)

            # contribution of view 1 inside the joint render: zero colour for the Gaussians of view 2
            h = g.harmonics.clone()
            h[:, NPIX:] = 0
            h[:, NPIX:, :, 0] = -10.0  # SH evaluation adds 0.5 and clamps at 0, so this gives colour 0
            K1 = render(with_harmonics(g, h), tgt)
            K2 = (base - K1).clamp(min=0)
            ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
            ind[:, :NPIX, 0] = 1
            ind[:, NPIX:, 1] = 1
            z = view_space_depth(g, tgt)  # (V, G)
            ind[:, :, 2] = z / 100.0
            aux = render_per_view_colors(g, tgt, ind)
            W1, W2, Z = aux[:, 0:1], aux[:, 1:2], aux[:, 2:3] * 100.0
            A = W1 + W2
            depth = Z / A.clamp(min=EPS)

            # Unstructured Lumigraph angular weights at the rendered surface point
            Kt, c2w = tgt["intrinsics"][0], tgt["extrinsics"][0]
            ys, xs = torch.meshgrid((torch.arange(HW, device=DEV) + 0.5) / HW, (torch.arange(HW, device=DEV) + 0.5) / HW, indexing="ij")
            pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)  # (P, 3)
            dirs = torch.einsum("vij,pj->vpi", torch.linalg.inv(Kt), pix)  # camera space, z = 1
            pts = dirs * depth.reshape(V, -1, 1)
            pts = torch.einsum("vij,vpj->vpi", c2w[:, :3, :3], pts) + c2w[:, None, :3, 3]
            o_t = c2w[:, None, :3, 3]
            o_c = ctx["extrinsics"][0][:, :3, 3]  # (2, 3)
            ray_t = torch.nn.functional.normalize(pts - o_t, dim=-1)
            th = [torch.arccos((ray_t * torch.nn.functional.normalize(pts - o_c[v], dim=-1)).sum(-1).clamp(-1, 1)) for v in (0, 1)]
            w_ulr = (th[1] / (th[0] + th[1] + 1e-8)).reshape(V, 1, HW, HW)
            d = [(c2w[:, :3, 3] - o_c[v]).norm(dim=-1) for v in (0, 1)]  # (V,)
            w_pos = (d[1] / (d[0] + d[1] + 1e-8)).reshape(V, 1, 1, 1)

            both = (W1 > 0.2 * A) & (W2 > 0.2 * A) & (A > 0.3)
            m1, m2 = K1 / W1.clamp(min=EPS), K2 / W2.clamp(min=EPS)
            variants = {"base": base, "dc": dc,
                        "ulr": reweight(K1, K2, W1, W2, A, w_ulr), "pos": reweight(K1, K2, W1, W2, A, w_pos),
                        "v1": reweight(K1, K2, W1, W2, A, 1.0), "v2": reweight(K1, K2, W1, W2, A, 0.0),
                        "near": reweight(K1, K2, W1, W2, A, (w_pos > 0.5).float()),
                        "min": torch.where(both, A * torch.minimum(m1, m2), base),
                        "max": torch.where(both, A * torch.maximum(m1, m2), base)}
            # oracles on a grid of w
            stack = torch.stack([reweight(K1, K2, W1, W2, A, w) for w in GRID])  # (11, V, 3, H, W)
            err = ((stack.clamp(0, 1) - gt[None]) ** 2).mean(2)  # (11, V, H, W)
            best_img = err.flatten(2).mean(2).argmin(0)  # (V,)
            variants["oimg"] = torch.stack([stack[best_img[v], v] for v in range(V)])
            best_pix = err.argmin(0)  # (V, H, W)
            variants["opix"] = torch.gather(stack, 0, best_pix[None, :, None].expand(1, V, 3, HW, HW))[0]

            # diagnostics: disagreement of the two views at the target, before and after a global gain
            dis = (m1 - m2).abs().mean(1, keepdim=True)
            regions = target_regions(scene, meta)
            for v in range(V):
                bm = both[v, 0]
                if bm.sum() > 100:
                    gain = torch.stack([(m2[v, c][bm] / m1[v, c][bm].clamp(min=0.02)).median() for c in range(3)])
                else:
                    gain = torch.ones(3, device=DEV)
                dis_res = (m1[v] * gain[:, None, None] - m2[v]).abs().mean(0)
                row = {"scene": scene, "split": split_of(scene), "target": meta["target_index"][v],
                       "w_pos": float(w_pos[v]), "w_oimg": float(GRID[best_img[v]]), "both_frac": float(bm.float().mean()),
                       "gain_luma": float((gain * LUM).sum()), "alpha_mean": float(A[v].mean()),
                       "w1_share": float((W1[v] / A[v].clamp(min=EPS))[A[v] > 0.3].mean())}
                gt_v = gt[v]
                e_base = (base[v].clamp(0, 1) - gt_v).abs().mean(0)
                for rn, rm in regions[v].items():
                    m = torch.from_numpy(rm).to(DEV)
                    mb = m & bm
                    row[f"n_{rn}"] = int(m.sum())
                    row[f"both_{rn}"] = float(mb.float().sum() / m.sum().clamp(min=1))
                    row[f"dis_{rn}"] = float(dis[v, 0][mb].mean()) if mb.sum() >= 20 else ""
                    row[f"disres_{rn}"] = float(dis_res[mb].mean()) if mb.sum() >= 20 else ""
                # rank correlation between the gain-free disagreement and the baseline error (both-visible pixels)
                if bm.sum() > 500:
                    a, b = dis_res[bm].cpu().numpy(), e_base[bm].cpu().numpy()
                    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
                    row["rho_disres_err"] = float(np.corrcoef(ra, rb)[0, 1])
                else:
                    row["rho_disres_err"] = ""
                for name, img in variants.items():
                    p = img[v].clamp(0, 1)
                    row[f"psnr_{name}"] = float(psnr_t(gt_v[None], p[None]))
                    row[f"lpips_{name}"] = float(lp_net(gt_v[None] * 2 - 1, p[None] * 2 - 1))
                    row[f"ssim_{name}"] = float(structural_similarity(gt_v.cpu().numpy(), p.cpu().numpy(), win_size=11,
                                                                      gaussian_weights=True, channel_axis=0, data_range=1.0))
                    sq, ab = ((p - gt_v) ** 2).mean(0), (p - gt_v).abs().mean(0)
                    for rn, rm in regions[v].items():
                        m = torch.from_numpy(rm).to(DEV)
                        wr.writerow([scene, split_of(scene), meta["target_index"][v], name, rn, int(m.sum()),
                                     f"{float(sq[m].sum()):.6f}", f"{float(ab[m].sum()):.5f}"])
                if wt is None:
                    wt = csv.DictWriter(ft, fieldnames=list(row.keys()))
                    wt.writeheader()
                wt.writerow(row)
            fr.flush()
            ft.flush()
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min, baseline reproduction max |diff| "
                      f"(8 bit levels): max {max(repro):.0f}, mean {np.mean(repro):.2f}", flush=True)
    print(f"done: {len(scenes)} scenes in {(time.time() - t0) / 60:.1f} min; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; "
          f"reproduction max |diff| {max(repro):.0f} levels (mean of scene maxima {np.mean(repro):.2f})")


if __name__ == "__main__":
    main()
