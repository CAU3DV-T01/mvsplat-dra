"""Export the Careaga and Aksoy diffuse image of both context views of every analysis scene (intrinsic env).

Same model call as specular_detectors_run_intrinsic.py ('v2' models, default settings, gamma 2.2 linearisation).
Saved per scene (float16, linear RGB, 256 x 256, context order as in the internals file):
  lin   (2, 3, H, W)  the linearised input image (image ** 2.2)
  dif   (2, 3, H, W)  diffuse image = albedo * diffuse shading
  alb   (2, 3, H, W)  albedo
so that the non-diffuse residual is lin - dif.

Usage (intrinsic env):  python analysis/nl_export_intrinsic.py OUT_DIR INTERNALS_DIR [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from intrinsic.pipeline import load_models, run_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
torch.hub.list("rwightman/gen-efficientnet-pytorch", trust_repo=True)
models = load_models("v2")


def to256(a):
    t = torch.from_numpy(np.ascontiguousarray(a.astype(np.float32).transpose(2, 0, 1)))[None]
    if t.shape[-2:] != (256, 256):
        t = F.interpolate(t, size=(256, 256), mode="area")
    return t[0].numpy()


files = sorted(Path(args.internals).glob("*.npz"))
if args.limit:
    files = files[: args.limit]
t0 = time.time()
for n, p in enumerate(files):
    if (OUT / p.name).exists():
        continue
    z = np.load(p)
    lin, dif, alb = [], [], []
    for im in z["context"].astype(np.float32) / 255:
        res = run_pipeline(models, im.transpose(1, 2, 0))
        d = to256(res["dif_img"])
        lin.append(to256(res["residual"]) + d)
        dif.append(d)
        alb.append(to256(res["hr_alb"]))
    np.savez_compressed(OUT / p.name, lin=np.stack(lin).astype(np.float16), dif=np.stack(dif).astype(np.float16),
                        alb=np.stack(alb).astype(np.float16))
    if n in (0, 4) or (n + 1) % 100 == 0:
        print(f"{n + 1}/{len(files)} scenes, {(time.time() - t0) / (2 * (n + 1)):.3f} s per image", flush=True)
print(f"done in {(time.time() - t0) / 60:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
