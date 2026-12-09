"""Stage 5, part 1: bright light regions and how much their shape changes between the contexts.

Bright light region (pixels only, no model): luminance >= 0.92 after a 1-pixel opening, connected
components of at least 150 pixels (windows, light through openings, lamps, overexposed walls).
Shape change, without MVSplat's depth: RoMa matches L and R; matches in a 12-pixel band around the
bright region of one view, with certainty > 0.5 and Sampson distance < 2 px to the dataset
epipolar geometry, give a local homography (RANSAC); the bright mask is warped with it into the
other view and compared with that view's bright mask inside a 20-pixel neighbourhood of the warped
mask (IoU). Done in both directions. Few matches -> IoU undefined.
Two guards: (1) exposure: the other view's luminance is first mapped into this view's scale with a
cubic fitted on all confident, geometry-consistent, unsaturated matches, and only then thresholded,
so an exposure change is not counted as a shape change; (2) visibility: the IoU is computed only if
at least 70 % of the bright region lands inside the other view (in_frac), otherwise it is undefined.
Also, per target, RoMa matches the MVSplat prediction with the GT so stage 5 part 2 can measure the
geometric displacement around the target's own bright region.
Runs in the `roma` environment. Outputs: light_shape.csv, light_shape/<scene>.npz.

Usage (from MVSplat/):  python ../analysis/stage5_light_shape.py STAGE3_DIR OUT_DIR [--limit N] [--no-targets] [--scenes KEY ...]
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from romatch import roma_outdoor
from scipy.ndimage import binary_dilation, binary_opening, label

ap = argparse.ArgumentParser()
ap.add_argument("stage3_dir")
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no-targets", action="store_true")
ap.add_argument("--scenes", nargs="*", default=None, help="scene keys or key prefixes to process (default: all)")
args = ap.parse_args()
S3, OUT = Path(args.stage3_dir), Path(args.out_dir)
(OUT / "light_shape").mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
torch.manual_seed(0)
cv2.setRNGSeed(0)
model = roma_outdoor(device=dev, use_custom_corr=False)
S = 256
LUMA = np.array([0.299, 0.587, 0.114])


def bright(img):
    lum = (img.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
    m = binary_opening(lum >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def dense(warp, cert, half):
    """Correspondences of one half of RoMa's symmetric output, sampled at the 256 x 256 pixel centres."""
    W = cert.shape[1] // 2
    w = warp[:, half * W:(half + 1) * W]
    own, other = (w[..., :2], w[..., 2:]) if half == 0 else (w[..., 2:], w[..., :2])
    g = (torch.arange(S, device=dev) + 0.5) / S * 2 - 1
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([xx, yy], -1)[None]
    tgt = F.grid_sample(other.permute(2, 0, 1)[None], grid, align_corners=False)[0].permute(1, 2, 0)
    c = F.grid_sample(cert[:, half * W:(half + 1) * W][None, None], grid, align_corners=False)[0, 0]
    return ((tgt + 1) / 2 * S).cpu().numpy(), c.cpu().numpy()


def sampson(pa, pb, Ka, Kb, c2w_a, c2w_b):
    T = np.linalg.inv(c2w_b) @ c2w_a
    t = T[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Fm = np.linalg.inv(Kb).T @ tx @ T[:3, :3] @ np.linalg.inv(Ka)
    ha, hb = np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))]
    Fa, Ftb = ha @ Fm.T, hb @ Fm
    return np.sqrt(np.sum(hb * Fa, 1) ** 2 / (Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2 + 1e-12))


def exposure_matched_bright(img_a, img_b, corr, cert, Ka, Kb, c2w_a, c2w_b):
    """Bright mask of view b after mapping its luminance into view a's scale (cubic on matches)."""
    lum_a = (img_a.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
    lum_b = (img_b.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
    ys, xs = np.nonzero(cert > 0.5)
    if len(ys) < 200:
        return None
    pa, pb = np.stack([xs + 0.5, ys + 0.5], 1), corr[ys, xs]
    ok = (sampson(pa, pb, Ka, Kb, c2w_a, c2w_b) < 2) & (pb >= 0).all(1) & (pb < S).all(1)
    xa = lum_a[ys[ok], xs[ok]]
    xb = lum_b[np.clip(pb[ok, 1].astype(int), 0, S - 1), np.clip(pb[ok, 0].astype(int), 0, S - 1)]
    keep = (xa < 0.98) & (xb < 0.98)
    if keep.sum() < 200:
        return None
    coef = np.polyfit(xb[keep], xa[keep], 3)
    mapped = np.polyval(coef, lum_b)
    m = binary_opening(mapped >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def transfer(mask_a, mask_b, corr, cert, Ka, Kb, c2w_a, c2w_b):
    """Warp mask_a into view b with a homography fitted on the band around mask_a; IoU with mask_b."""
    band = binary_dilation(mask_a, iterations=12) & ~mask_a
    ys, xs = np.nonzero(band & (cert > 0.5))
    if len(ys) < 30:
        return np.nan, None, None, len(ys)
    pa = np.stack([xs + 0.5, ys + 0.5], 1)
    pb = corr[ys, xs]
    ok = sampson(pa, pb, Ka, Kb, c2w_a, c2w_b) < 2
    if ok.sum() < 30:
        return np.nan, None, None, int(ok.sum())
    H, inl = cv2.findHomography(pa[ok], pb[ok], cv2.RANSAC, 3.0)
    if H is None or inl.sum() < 20:
        return np.nan, None, None, int(ok.sum())
    ys_m, xs_m = np.nonzero(mask_a)
    q = np.c_[xs_m + 0.5, ys_m + 0.5, np.ones(len(xs_m))] @ H.T
    q = q[:, :2] / q[:, 2:3]
    in_frac = float(np.mean((q >= 0).all(1) & (q < S).all(1) & (np.abs(q).max(1) < 1e6)))
    warped = cv2.warpPerspective(mask_a.astype(np.uint8), H, (S, S), flags=cv2.INTER_NEAREST).astype(bool)
    if in_frac < 0.7 or warped.sum() < 50:
        return np.nan, None, None, -1  # the bright region (mostly) leaves the other view
    win = binary_dilation(warped, iterations=20)
    inter, union = (warped & mask_b & win).sum(), ((warped | mask_b) & win).sum()
    return inter / max(union, 1), warped, H, int(inl.sum())


rows, t0 = [], time.time()
scenes = sorted(p.stem for p in (S3 / "internals").glob("*.npz"))
if args.scenes:
    scenes = [s for s in scenes if any(s.startswith(q) for q in args.scenes)]
if args.limit:
    scenes = scenes[: args.limit]
for n, scene in enumerate(scenes):
    z = np.load(S3 / "internals" / f"{scene}.npz")
    K = z["ctx_K"] * np.array([[S], [S], [1]])
    c2w = z["ctx_c2w"]
    bm = [bright(z["context"][v]) for v in (0, 1)]
    row = {"scene": scene, "bright_L": bm[0].mean(), "bright_R": bm[1].mean()}
    save = {"bright_L": bm[0], "bright_R": bm[1]}
    if bm[0].any() or bm[1].any():
        with torch.no_grad():
            warp, cert = model.match(*(Image.fromarray(z["context"][v].transpose(1, 2, 0)) for v in (0, 1)), device=dev)
        for a, b, half, tag in ((0, 1, 0, "LtoR"), (1, 0, 1, "RtoL")):
            corr, c = dense(warp[0], cert[0], half)
            if bm[a].any():
                mb = exposure_matched_bright(z["context"][a], z["context"][b], corr, c, K[a], K[b], c2w[a], c2w[b])
                row[f"exposure_fit_{tag}"] = mb is not None
                if mb is not None:
                    save[f"matched_bright_{tag}"] = mb  # the other view's bright mask in this view's exposure scale
                iou, warped, H, nm = transfer(bm[a], bm[b] if mb is None else mb, corr, c, K[a], K[b], c2w[a], c2w[b])
            else:
                iou, warped, H, nm = np.nan, None, None, 0
            row[f"iou_{tag}"], row[f"matches_{tag}"] = iou, nm
            if warped is not None:
                save[f"warped_{tag}"] = warped
    targets = []
    if not args.no_targets:
        for ti, t in enumerate(z["target_index"]):
            bt = bright(z["target_gt"][ti])
            if bt.sum() < 150:
                continue
            with torch.no_grad():
                w, c = model.match(Image.fromarray(z["target_pred"][ti].transpose(1, 2, 0)), Image.fromarray(z["target_gt"][ti].transpose(1, 2, 0)), device=dev)
            W = c.shape[-1] // 2
            disp = F.interpolate(((w[0][:, :W, 2:] - w[0][:, :W, :2]) * (S / 2)).norm(dim=-1)[None, None], size=(S, S), mode="area")[0, 0]
            cc = F.interpolate(c[0][:, :W][None, None], size=(S, S), mode="area")[0, 0]
            save[f"t{int(t)}_bright"], save[f"t{int(t)}_disp"], save[f"t{int(t)}_cert"] = bt, disp.cpu().numpy().astype(np.float16), cc.cpu().numpy().astype(np.float16)
            targets.append(int(t))
    row["targets_with_bright"] = " ".join(map(str, targets))
    np.savez_compressed(OUT / "light_shape" / f"{scene}.npz", **save)
    rows.append(row)
    if n in (0, 4) or (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(scenes)} scenes, {(time.time() - t0) / (n + 1):.2f} s each", flush=True)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "scene", k))
with open(OUT / "light_shape.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"done: {len(rows)} scenes in {(time.time() - t0) / 60:.1f} min")
