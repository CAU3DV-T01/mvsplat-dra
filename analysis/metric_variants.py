"""How much do common implementation choices move PSNR, SSIM and LPIPS?

Uses the calibration outputs (per_target.csv for all targets, maps/*.npz for the saved
subset, which store GT and prediction as 8-bit images).

Usage (from MVSplat/):  python ../analysis/metric_variants.py CALIB_DIR
"""

import csv
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

CALIB = Path(sys.argv[1])
dev = torch.device("cuda")

# 1. PSNR: average of per-image PSNR (what MVSplat reports) versus PSNR of the pooled MSE.
psnr = np.array([float(r["psnr"]) for r in csv.DictReader(open(CALIB / "per_target.csv"))])
mse = 10 ** (-psnr / 10)
print(f"[PSNR] {len(psnr)} targets: mean of per-image PSNR {psnr.mean():.2f} dB; PSNR of pooled MSE {-10*np.log10(mse.mean()):.2f} dB")

rows = {f"{r['scene']}_{int(r['target']):04d}": r for r in csv.DictReader(open(CALIB / "per_target.csv"))}
files = sorted((CALIB / "maps").glob("*.npz"))
vgg = lpips.LPIPS(net="vgg", verbose=False).to(dev)
alex = lpips.LPIPS(net="alex", verbose=False).to(dev)
out = {k: [] for k in ("psnr_float", "psnr_uint8", "ssim_sample_cov", "ssim_population_cov", "lpips_vgg", "lpips_alex")}
for f in files:
    z = np.load(f)
    gt, pred = z["gt"].astype(np.float64) / 255, z["pred"].astype(np.float64) / 255
    out["psnr_float"].append(float(rows[f.stem]["psnr"]))
    out["psnr_uint8"].append(-10 * np.log10(((gt - pred) ** 2).mean()))
    common = dict(win_size=11, gaussian_weights=True, channel_axis=0, data_range=1.0)
    out["ssim_sample_cov"].append(structural_similarity(gt, pred, **common))  # MVSplat's call
    out["ssim_population_cov"].append(structural_similarity(gt, pred, use_sample_covariance=False, **common))  # Wang et al. 2004
    g = torch.tensor(gt, dtype=torch.float32, device=dev)[None]
    p = torch.tensor(pred, dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        out["lpips_vgg"].append(vgg(g, p, normalize=True).item())
        out["lpips_alex"].append(alex(g, p, normalize=True).item())
o = {k: np.array(v) for k, v in out.items()}
print(f"[n={len(files)} saved targets]")
print(f"[PSNR] float prediction {o['psnr_float'].mean():.3f} vs 8-bit prediction {o['psnr_uint8'].mean():.3f}; max |diff| {np.abs(o['psnr_float']-o['psnr_uint8']).max():.3f} dB")
d = o["ssim_sample_cov"] - o["ssim_population_cov"]
print(f"[SSIM] sample covariance (MVSplat) {o['ssim_sample_cov'].mean():.4f} vs population covariance (Wang) {o['ssim_population_cov'].mean():.4f}; mean diff {d.mean():+.5f}, max |diff| {np.abs(d).max():.5f}")
r = np.corrcoef(o["lpips_vgg"], o["lpips_alex"])[0, 1]
print(f"[LPIPS] VGG {o['lpips_vgg'].mean():.4f} vs AlexNet {o['lpips_alex'].mean():.4f} (ratio {o['lpips_alex'].mean()/o['lpips_vgg'].mean():.2f}); Pearson r between them {r:.3f}")
rank_v, rank_a = o["lpips_vgg"].argsort().argsort(), o["lpips_alex"].argsort().argsort()
top = int(0.1 * len(files))
print(f"[LPIPS] worst-10% sets overlap between VGG and AlexNet: {len(set(np.where(rank_v >= len(files)-top)[0]) & set(np.where(rank_a >= len(files)-top)[0]))}/{top}")
