"""Specular detector experiment, part 1a: UnReflectAnything highlight maps (ura env).

Model: UnReflectAnything 1.1.1 (Rota et al., CVPR 2026), released weights. Input: the 256 x 256
context and target GT images stored by stage3_internals.py (MVSplat's crop), upsampled by the model
to its own input size. Map: the highlight head's soft mask in [0, 1] ("highlight" output), resized
back to 256 x 256 (area). Mask threshold: 0.3, the package default for its highlight mask.

Output: OUT_DIR/ura/<scene>.npz with ctx0, ctx1, t<frame> (float16) and OUT_DIR/ura/meta.json.

Usage (ura env):  python specular_detectors_run_ura.py OUT_DIR INTERNALS_DIR [INTERNALS_DIR ...] [--scenes KEY ...]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from unreflectanything._shared import DEFAULT_WEIGHTS_FILENAME, get_cache_dir
from unreflectanything.model_ import model as build_model

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals", nargs="+")
ap.add_argument("--scenes", nargs="*", default=None)
args = ap.parse_args()
OUT = Path(args.out_dir) / "ura"
OUT.mkdir(parents=True, exist_ok=True)
dev = torch.device("cuda")
net = build_model(pretrained=True, weights_path=get_cache_dir("weights") / DEFAULT_WEIGHTS_FILENAME, device=dev, verbose=False)

files = sorted(p for d in args.internals for p in Path(d).glob("*.npz"))
if args.scenes:
    files = [p for p in files if any(p.stem.startswith(s) for s in args.scenes)]
n_img, t0 = 0, time.time()
for n, p in enumerate(files):
    z = np.load(p)
    keys = ["ctx0", "ctx1"] + [f"t{int(t)}" for t in z["target_index"]]
    imgs = np.concatenate([z["context"], z["target_gt"]]).astype(np.float32) / 255  # (5, 3, 256, 256)
    hl = []
    for im in imgs:  # one image at a time: a batch of 5 at the model's 896 px input exceeds 8 GB
        out = net(torch.from_numpy(im[None]).to(dev), return_dict=True)
        hl.append(F.interpolate(out["highlight"].float(), size=(256, 256), mode="area")[0, 0].clamp(0, 1).cpu().numpy())
    np.savez_compressed(OUT / f"{p.stem}.npz", **{k: hl[i].astype(np.float16) for i, k in enumerate(keys)})
    n_img += len(keys)
    if n in (0, 4) or (n + 1) % 50 == 0:
        print(f"{n + 1}/{len(files)} scenes, {(time.time() - t0) / n_img:.3f} s per image", flush=True)
meta = {"threshold": 0.3, "threshold_source": "package default highlight-mask threshold", "n_images": n_img,
        "seconds_per_image": (time.time() - t0) / max(n_img, 1), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "map": "highlight head soft mask in [0, 1], area-resized to 256"}
if not args.scenes:
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print("done:", meta)
