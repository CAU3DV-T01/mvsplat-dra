"""Export Depth Anything V2 (Metric Indoor Base) depth of both context views of every analysis scene (marigold env).

Saved per scene: depth (2, 256, 256) float16, metres as predicted (the RE10K pose scale is unknown, so the
consumer fits a scale, or a scale and a shift in inverse depth, per view).

Usage (marigold env):  python analysis/nl_export_monodepth.py OUT_DIR INTERNALS_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"
name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
proc, net = AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).to(DEV).eval()

files = sorted(Path(args.internals).glob("*.npz"))
if args.limit:
    files = files[: args.limit]
t0 = time.time()
with torch.no_grad():
    for n, p in enumerate(files):
        z = np.load(p)
        ds = []
        for im in z["context"].transpose(0, 2, 3, 1):
            inp = proc(images=Image.fromarray(im), return_tensors="pt").to(DEV)
            d = net(**inp).predicted_depth
            ds.append(F.interpolate(d[None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].clamp(min=1e-3).cpu().numpy())
        np.savez_compressed(OUT / p.name, depth=np.stack(ds).astype(np.float16))
        if n in (0, 4) or (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(files)} scenes, {(time.time() - t0) / (2 * (n + 1)):.3f} s per image", flush=True)
print(f"done in {(time.time() - t0) / 60:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
