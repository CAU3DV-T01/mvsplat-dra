"""Specular detector experiment, round 2, part 1b: SAM 3 text-prompted masks (sam3 env).

Plan: notes/2026-11-07_detector_sweep_round2.md. Model facebook/sam3 through transformers
(Sam3Model, Sam3Processor), fp32; the vision features of each image are computed once and reused
for its six prompts (masks identical to separate passes, checked on 15 images). For every image and
prompt, instance masks with score >= 0.5 and mask probability >= 0.5 (the post-processing defaults);
the map is the union over the prompts of the group.

  sam3_light    "lamp", "window", "ceiling light"
  sam3_reflect  "mirror", "reflection", "glare"

Output: OUT_DIR/<key>/<scene>.npz with ctx0, ctx1, t<frame> (float16, 0 or 1) and meta.json.

Usage (sam3 env):  python specular_detectors_run_sam3.py OUT_DIR INTERNALS_DIR [...] [--scenes ...] [--scene_file F]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals", nargs="+")
ap.add_argument("--scenes", nargs="*", default=None)
ap.add_argument("--scene_file", default=None)
args = ap.parse_args()
OUT = Path(args.out_dir)
GROUPS = {"sam3_light": ["lamp", "window", "ceiling light"], "sam3_reflect": ["mirror", "reflection", "glare"]}
DEV = "cuda"

scenes = args.scenes or ([s.strip() for s in open(args.scene_file) if s.strip()] if args.scene_file else None)
files = sorted(p for d in args.internals for p in Path(d).glob("*.npz"))
if scenes:
    files = [p for p in files if p.stem in scenes]
model = Sam3Model.from_pretrained("facebook/sam3").to(DEV).eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")


@torch.no_grad()
def masks(img, prompt, cache):
    """cache holds the image's vision features, computed once and reused for every prompt."""
    inp = proc(images=img, text=prompt, return_tensors="pt").to(DEV)
    if "v" not in cache:
        cache["v"] = model.get_vision_features(pixel_values=inp["pixel_values"])
    out = model(vision_embeds=cache["v"], input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
    res = proc.post_process_instance_segmentation(out, threshold=0.5, mask_threshold=0.5, target_sizes=inp.get("original_sizes").tolist())[0]
    m = res["masks"]
    return (m.any(0).cpu().numpy() if len(m) else np.zeros(img.size[::-1], bool)), [float(s) for s in res["scores"]]


n_img, t_all, log = 0, 0.0, []
torch.cuda.reset_peak_memory_stats()
for n, p in enumerate(files):
    z = np.load(p)
    keys = ["ctx0", "ctx1"] + [f"t{int(t)}" for t in z["target_index"]]
    imgs = [Image.fromarray(im) for im in list(z["context"].transpose(0, 2, 3, 1)) + list(z["target_gt"].transpose(0, 2, 3, 1))]
    t0 = time.perf_counter()
    maps = {g: {} for g in GROUPS}
    for k, im in zip(keys, imgs):
        cache = {}
        for g, prompts in GROUPS.items():
            u = np.zeros((256, 256), bool)
            for pr in prompts:
                m, sc = masks(im, pr, cache)
                u |= m
                log.append({"scene": p.stem, "image": k, "prompt": pr, "n": len(sc), "scores": " ".join(f"{s:.2f}" for s in sc)})
            maps[g][k] = u.astype(np.float16)
    t_all += time.perf_counter() - t0
    n_img += len(keys)
    for g in GROUPS:
        (OUT / g).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / g / f"{p.stem}.npz", **maps[g])
    if n in (0, 4) or (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(files)} scenes, {t_all / n_img:.2f} s per image (6 prompts)", flush=True)

for g, prompts in GROUPS.items():
    meta = {"threshold": 0.5, "threshold_source": "post-processing defaults (score and mask 0.5)", "n_images": n_img,
            "seconds_per_image": t_all / max(n_img, 1) / 2, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            "map": "union of SAM 3 instance masks for prompts " + ", ".join(prompts), "subset": bool(scenes)}
    json.dump(meta, open(OUT / g / "meta.json", "w"), indent=1)
import csv  # noqa: E402
with open(OUT / "sam3_light" / ("prompt_log_subset.csv" if scenes else "prompt_log.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(log[0]))
    w.writeheader()
    w.writerows(log)
print("done", n_img, "images", round(t_all / max(n_img, 1), 2), "s per image")
