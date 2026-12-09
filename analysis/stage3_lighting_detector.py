"""Stage 3 (lighting study), part 2: detect view-dependent highlights between the two contexts.

Runs in the `roma` environment on the scenes saved by stage3_internals.py.
For each scene:
  1. RoMa matches context L and R densely (symmetric). A correspondence is kept if RoMa certainty
     > 0.2 and its Sampson distance to the dataset epipolar geometry is < 1.5 px (256 x 256), so
     it agrees with the scene geometry.
  2. A per-channel affine colour map R -> L (and L -> R) is fitted on kept correspondences (one
     trimmed refit) to remove the global exposure difference.
  3. residual(x) = luminance in this view - luminance of the corresponding point in the other
     view after the colour map (signed; NaN where no kept correspondence).
  4. Highlight candidates per image (contexts and targets): luminance >= 0.7, saturation <= 0.3,
     and luminance at least 0.1 above the 31 x 31 local mean.
  5. A candidate with residual >= 0.12 is a view-dependent highlight (brighter here than at the
     same surface point in the other view); a candidate with |residual| < 0.05 is a consistent
     bright region (lamp, window, white object seen the same from both views).
Outputs: lighting_detector/<scene>.npz (maps) and lighting_detector.csv (per-scene statistics).

Usage (from MVSplat/):  python ../analysis/stage3_lighting_detector.py STAGE3_DIR [--limit N]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from romatch import roma_outdoor

ap = argparse.ArgumentParser()
ap.add_argument("stage3_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
D = Path(args.stage3_dir)
(D / "lighting_detector").mkdir(exist_ok=True)
dev = torch.device("cuda")
torch.manual_seed(0)
model = roma_outdoor(device=dev, use_custom_corr=False)
S = 256
LUMA = torch.tensor([0.299, 0.587, 0.114], device=dev)
CERT, SAMPSON, RESID_VD, RESID_SAME = 0.2, 1.5, 0.12, 0.05


def highlight_candidates(img):
    """img: (3, S, S) in [0, 1]. Bright, unsaturated, locally brighter than the surroundings."""
    lum = (img * LUMA[:, None, None]).sum(0)
    mx, mn = img.max(0).values, img.min(0).values
    sat = (mx - mn) / mx.clamp(min=1e-6)
    local = F.avg_pool2d(lum[None, None], 31, 1, 15, count_include_pad=False)[0, 0]
    return (lum >= 0.7) & (sat <= 0.3) & (lum - local >= 0.1)


def fundamental(K_a, c2w_a, K_b, c2w_b):
    T = torch.linalg.inv(c2w_b) @ c2w_a  # camera a -> camera b
    R, t = T[:3, :3], T[:3, 3]
    tx = torch.tensor([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], device=dev)
    return torch.linalg.inv(K_b).T @ tx @ R @ torch.linalg.inv(K_a)


def correspond(img_a, img_b, warp_ab, cert_ab, K_a, K_b, c2w_a, c2w_b):
    """For every pixel of a: colour of its RoMa correspondence in b, certainty, and geometric validity."""
    ys, xs = torch.meshgrid((torch.arange(S, device=dev) + 0.5) / S * 2 - 1, (torch.arange(S, device=dev) + 0.5) / S * 2 - 1, indexing="ij")
    grid_a = torch.stack([xs, ys], -1)[None]
    target = F.grid_sample(warp_ab.permute(2, 0, 1)[None], grid_a, align_corners=False)[0, 2:].permute(1, 2, 0)  # (S, S, 2) in [-1, 1]
    cert = F.grid_sample(cert_ab[None, None], grid_a, align_corners=False)[0, 0]
    col_b = F.grid_sample(img_b[None], target[None], align_corners=False)[0]
    pa = (grid_a[0] + 1) / 2 * S
    pb = (target + 1) / 2 * S
    Fm = fundamental(K_a, c2w_a, K_b, c2w_b)
    ha = torch.cat([pa, torch.ones_like(pa[..., :1])], -1).reshape(-1, 3)
    hb = torch.cat([pb, torch.ones_like(pb[..., :1])], -1).reshape(-1, 3)
    Fa, Ftb = ha @ Fm.T, hb @ Fm
    samp = ((hb * Fa).sum(1) ** 2 / (Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2 + 1e-12)).sqrt().reshape(S, S)
    valid = (cert > CERT) & (samp < SAMPSON)
    return col_b, cert, valid


def fit_affine(src, dst, valid):
    """Per-channel dst ~ a * src + b on valid pixels, refit once without the worst 10% residuals."""
    out = torch.empty_like(src)
    params = []
    for c in range(3):
        x, y = src[c][valid], dst[c][valid]
        keep = torch.ones_like(x, dtype=torch.bool)
        for _ in range(2):
            A = torch.stack([x[keep], torch.ones_like(x[keep])], -1)
            coef = torch.linalg.lstsq(A, y[keep][:, None]).solution[:, 0]
            res = (coef[0] * x + coef[1] - y).abs()
            keep = res <= torch.quantile(res, 0.9)
        out[c] = coef[0] * src[c] + coef[1]
        params.append(coef.tolist())
    return out, params


scenes = sorted(p.stem for p in (D / "internals").glob("*.npz"))
if args.limit:
    scenes = scenes[: args.limit]
rows, t0 = [], time.time()
for n, scene in enumerate(scenes):
    z = np.load(D / "internals" / f"{scene}.npz")
    ctx = torch.tensor(z["context"], device=dev).float() / 255
    K = torch.tensor(z["ctx_K"], device=dev).float() * torch.tensor([[S], [S], [1]], device=dev)  # normalized -> pixels
    c2w = torch.tensor(z["ctx_c2w"], device=dev).float()
    pil = [Image.fromarray(z["context"][i].transpose(1, 2, 0)) for i in range(2)]
    with torch.no_grad():
        warp, cert = model.match(pil[0], pil[1], device=dev)
    warp, cert = warp[0], cert[0]
    W = cert.shape[1] // 2
    maps, row = {}, {"scene": scene}
    for a, b, wsl in ((0, 1, slice(0, W)), (1, 0, slice(W, 2 * W))):
        # In the symmetric warp, the left half maps L pixels to R, the right half maps R pixels to L.
        w_ab = warp[:, wsl]
        w_ab = torch.cat([w_ab[..., :2], w_ab[..., 2:]], -1) if a == 0 else torch.cat([w_ab[..., 2:], w_ab[..., :2]], -1)
        col_b, c_ab, valid = correspond(ctx[a], ctx[b], w_ab, cert[:, wsl], K[a], K[b], c2w[a], c2w[b])
        if valid.sum() >= 100:
            mapped, params = fit_affine(col_b, ctx[a], valid)
            resid = ((ctx[a] - mapped) * LUMA[:, None, None]).sum(0)
        else:  # too few geometry-consistent correspondences for a stable colour fit
            params, resid = None, torch.full((S, S), float("nan"), device=dev)
        resid = torch.where(valid, resid, torch.full_like(resid, float("nan")))
        cand = highlight_candidates(ctx[a])
        vd = cand & valid & (resid >= RESID_VD)
        same = cand & valid & (resid.abs() < RESID_SAME)
        tag = "L" if a == 0 else "R"
        row.update({f"{tag}_valid_frac": valid.float().mean().item(), f"{tag}_cand_frac": cand.float().mean().item(),
                    f"{tag}_cand_valid_frac": (cand & valid).float().mean().item(), f"{tag}_vd_frac": vd.float().mean().item(),
                    f"{tag}_same_frac": same.float().mean().item(), f"{tag}_affine": params})
        maps.update({f"{tag}_resid": resid, f"{tag}_cert": c_ab, f"{tag}_valid": valid, f"{tag}_cand": cand, f"{tag}_vd": vd, f"{tag}_same": same})
    tgt = torch.tensor(z["target_gt"], device=dev).float() / 255
    maps["target_cand"] = torch.stack([highlight_candidates(t) for t in tgt])
    row["target_cand_frac"] = maps["target_cand"].float().mean().item()
    np.savez_compressed(D / "lighting_detector" / f"{scene}.npz",
                        **{k: (v.cpu().numpy().astype(np.float16) if v.dtype.is_floating_point else v.cpu().numpy()) for k, v in maps.items()})
    rows.append(row)
    if n in (0, 4) or (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(scenes)} scenes, {(time.time() - t0) / (n + 1):.2f} s per scene", flush=True)

with open(D / "lighting_detector.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"done: {len(rows)} scenes in {(time.time() - t0) / 60:.1f} min")
