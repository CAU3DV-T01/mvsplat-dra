"""Specular detector experiment, part 1b: Careaga and Aksoy positive residual maps (intrinsic env).

Model: compphoto/Intrinsic, models 'v2' (Careaga and Aksoy, TOG 2024, colorful diffuse intrinsic
decomposition). Input: the 256 x 256 context and target GT images stored by stage3_internals.py,
sRGB; the pipeline's default R_0 resizing (resize_conf=0.0) and gamma 2.2 linearization.
Map: luminance of the positive residual 'pos_res' = max(linear image - diffuse image, 0), which the
authors describe as specularities and light sources, clipped to [0, 1] and area-resized to 256.
Mask threshold: 0.1 (the method has no default threshold; value fixed in the plan before running).

Output: OUT_DIR/intrinsic/<scene>.npz with ctx0, ctx1, t<frame> (float16) and meta.json.

Usage (intrinsic env):  python specular_detectors_run_intrinsic.py OUT_DIR INTERNALS_DIR [INTERNALS_DIR ...] [--scenes KEY ...]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from intrinsic.pipeline import load_models, run_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals", nargs="+")
ap.add_argument("--scenes", nargs="*", default=None)
args = ap.parse_args()
OUT = Path(args.out_dir) / "intrinsic"
OUT.mkdir(parents=True, exist_ok=True)
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
# altered_midas builds its EfficientNet-Lite3 backbone through torch.hub; trust that repo up front so the
# load does not stop at an interactive prompt (architecture only; the weights come from the v2 release).
torch.hub.list("rwightman/gen-efficientnet-pytorch", trust_repo=True)
models = load_models("v2")

files = sorted(p for d in args.internals for p in Path(d).glob("*.npz"))
if args.scenes:
    files = [p for p in files if any(p.stem.startswith(s) for s in args.scenes)]
n_img, t0 = 0, time.time()
for n, p in enumerate(files):
    z = np.load(p)
    keys = ["ctx0", "ctx1"] + [f"t{int(t)}" for t in z["target_index"]]
    imgs = np.concatenate([z["context"], z["target_gt"]]).astype(np.float32) / 255
    maps = {}
    for k, im in zip(keys, imgs):
        res = run_pipeline(models, im.transpose(1, 2, 0))
        lum = (res["pos_res"].astype(np.float32) * LUMA).sum(-1)
        lum = F.interpolate(torch.from_numpy(lum)[None, None], size=(256, 256), mode="area")[0, 0].clamp(0, 1).numpy()
        maps[k] = lum.astype(np.float16)
    np.savez_compressed(OUT / f"{p.stem}.npz", **maps)
    n_img += len(keys)
    if n in (0, 4) or (n + 1) % 50 == 0:
        print(f"{n + 1}/{len(files)} scenes, {(time.time() - t0) / n_img:.3f} s per image", flush=True)
meta = {"threshold": 0.1, "threshold_source": "fixed in the plan (no method default)", "n_images": n_img,
        "seconds_per_image": (time.time() - t0) / max(n_img, 1), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "map": "luminance of the positive residual (linear), clipped to [0, 1], area-resized to 256"}
if not args.scenes:
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print("done:", meta)
