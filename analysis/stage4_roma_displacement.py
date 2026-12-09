"""Stage 4, part 4: geometric distortion around lighting regions, measured without MVSplat's depth.

For each target with projected lighting / control masks (target_masks/*.npz), RoMa matches the
MVSplat prediction with the GT image. For prediction pixels matched with certainty > 0.5, the
displacement to the GT (pixels, 256 x 256) measures how far rendered content is out of place.
Per mask (lighting core, lighting ring, control core, control ring) it records the confident
fraction, the median displacement, and the fraction of confident pixels displaced by > 2 px.
Runs in the `roma` environment.

Usage (from MVSplat/):  python ../analysis/stage4_roma_displacement.py STAGE4_DIR STAGE3_DIR
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from romatch import roma_outdoor

S4, S3 = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device("cuda")
torch.manual_seed(0)
model = roma_outdoor(device=dev, use_custom_corr=False)
S = 256
rows, t0 = [], time.time()
files = sorted((S4 / "target_masks").glob("*.npz"))
for n, f in enumerate(files):
    scene, t = f.stem.rsplit("_", 1)
    z = np.load(S3 / "internals" / f"{scene}.npz")
    ti = list(z["target_index"]).index(int(t))
    pred, gt = (Image.fromarray(z[k][ti].transpose(1, 2, 0)) for k in ("target_pred", "target_gt"))
    with torch.no_grad():
        warp, cert = model.match(pred, gt, device=dev)
    warp, cert = warp[0], cert[0]
    W = cert.shape[1] // 2
    disp = ((warp[:, :W, 2:] - warp[:, :W, :2]) * (S / 2)).norm(dim=-1)
    disp = F.interpolate(disp[None, None], size=(S, S), mode="area")[0, 0].cpu().numpy()
    c = F.interpolate(cert[:, :W][None, None], size=(S, S), mode="area")[0, 0].cpu().numpy()
    m = np.load(f)
    row = {"scene": scene, "target": int(t)}
    for k in ("light_core", "light_ring", "ctrl_core", "ctrl_ring"):
        conf = m[k] & (c > 0.5)
        row[f"{k}_conf_frac"] = conf.sum() / max(m[k].sum(), 1)
        row[f"{k}_n_conf"] = int(conf.sum())
        row[f"{k}_disp_med"] = float(np.median(disp[conf])) if conf.sum() >= 10 else np.nan
        row[f"{k}_disp_gt2"] = float(np.mean(disp[conf] > 2)) if conf.sum() >= 10 else np.nan
    rows.append(row)
    if n in (0, 4) or (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(files)} targets, {(time.time() - t0) / (n + 1):.2f} s each", flush=True)
with open(S4 / "roma_displacement.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"done: {len(rows)} targets in {(time.time() - t0) / 60:.1f} min")
