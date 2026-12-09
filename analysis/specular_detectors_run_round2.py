"""Specular detector experiment, round 2, part 1a: Marigold, DMS46 and two view maps (marigold env).

Plan: notes/2026-11-07_detector_sweep_round2.md (fixed before running). Same frames as round 1: the
256 x 256 context and target GT images stored by stage3_internals.py (sRGB, uint8).

  marigold_res    Marigold IID Lighting v1.1 (prs-eth/marigold-iid-lighting-v1-1, fp16, ensemble 3,
                  default 4 steps and processing resolution 768): luminance of the non-diffuse
                  residual (linear, up to scale), clipped to [0, 1]. Mask >= 0.1.
  marigold_gloss  Marigold IID Appearance v1.1: 1 - roughness. Mask >= 0.7.
  dms_gloss       DMS46 TorchScript model (Upchurch & Niu, ECCV 2022), input resized to 512 as in its
                  inference.py: 1 on glossy material classes, else 0. Mask = 1.
  twoview         photometric inconsistency with a partner view (ctx0 <-> ctx1; a target with the
                  nearer context by frame index). Depth = Depth Anything V2 Metric Indoor Base for both
                  images, times one global scale s chosen on a log grid to minimise the warped
                  residual (invalid pixels cost 0.15), so the pose scale of RE10K is matched without any
                  MVSplat output. Partner pixels are sampled at the projection of each pixel; pixels
                  out of frame or occluded (projected depth > 1.1 x partner depth) are invalid (map 0).
                  Per channel gain = median ratio on valid pixels. Map = |luminance residual|. Mask >= 0.1.

Output: OUT_DIR/<key>/<scene>.npz with ctx0, ctx1, t<frame> (float16) and meta.json.

Usage (marigold env):  python specular_detectors_run_round2.py OUT_DIR INTERNALS_DIR [...] [--dets ...] [--scenes ...]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("internals", nargs="+")
ap.add_argument("--dets", nargs="*", default=["marigold_res", "marigold_gloss", "dms_gloss", "twoview"])
ap.add_argument("--scenes", nargs="*", default=None)
ap.add_argument("--scene_file", default=None)
ap.add_argument("--dms_jit", default=None)
args = ap.parse_args()
OUT = Path(args.out_dir)
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
DEV = "cuda"
# DMS46 output index i is class dms46[i] of taxonomy.json; glossy ones listed by name in the plan.
DMS_GLOSSY = [6, 11, 18, 22, 23, 27, 36, 37, 39, 41]  # ceramic, engineered stone, glass, metal, mirror,
# clear plastic, polished stone, tile, water, whiteboard
THRESH = {"marigold_res": 0.1, "marigold_gloss": 0.7, "dms_gloss": 0.5, "twoview": 0.1}
MAPS = {"marigold_res": "luminance of the Marigold IID Lighting non-diffuse residual (linear, up to scale), clipped",
        "marigold_gloss": "1 - Marigold IID Appearance roughness",
        "dms_gloss": "DMS46 glossy material classes (binary)",
        "twoview": "|luminance residual| after warping the partner view with scaled Depth Anything V2 metric depth"}

scenes = None
if args.scenes:
    scenes = args.scenes
if args.scene_file:
    scenes = [s.strip() for s in open(args.scene_file) if s.strip()]
files = sorted(p for d in args.internals for p in Path(d).glob("*.npz"))
if scenes:
    files = [p for p in files if p.stem in scenes]

models = {}
if "marigold_res" in args.dets or "marigold_gloss" in args.dets:
    import diffusers
    for key, name in (("marigold_res", "prs-eth/marigold-iid-lighting-v1-1"), ("marigold_gloss", "prs-eth/marigold-iid-appearance-v1-1")):
        if key in args.dets:
            pipe = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(name, variant="fp16", torch_dtype=torch.float16).to(DEV)
            pipe.set_progress_bar_config(disable=True)
            models[key] = pipe
if "dms_gloss" in args.dets:
    models["dms_gloss"] = torch.jit.load(args.dms_jit).to(DEV).eval()
if "twoview" in args.dets:
    from transformers import AutoModelForDepthEstimation, AutoImageProcessor
    name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
    models["twoview"] = (AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).to(DEV).eval())


def marigold(key, img):
    out = models[key](Image.fromarray(img), ensemble_size=3, generator=torch.Generator(DEV).manual_seed(0)).prediction
    if key == "marigold_res":
        return np.clip((out[2] * LUMA).sum(-1), 0, 1)
    return np.clip(1 - out[1][..., 0], 0, 1)


@torch.no_grad()
def dms(img):
    x = torch.from_numpy(np.array(Image.fromarray(img).resize((512, 512), Image.LANCZOS)).transpose(2, 0, 1)).float()
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None] * 255
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None] * 255
    lab = models["dms_gloss"](((x - mean) / std)[None].to(DEV))[0][0, 0].cpu().numpy()
    m = np.isin(lab, DMS_GLOSSY).astype(np.float32)
    return F.interpolate(torch.from_numpy(m)[None, None], size=(256, 256), mode="area")[0, 0].numpy()


@torch.no_grad()
def depth(img):
    proc, net = models["twoview"]
    inp = proc(images=Image.fromarray(img), return_tensors="pt").to(DEV)
    d = net(**inp).predicted_depth
    return F.interpolate(d[None], size=(256, 256), mode="bilinear", align_corners=False)[0, 0].clamp(min=1e-3)


PIX = None


def warp(img_c, d_k, d_c, K_k, K_c, c2w_k, c2w_c, s):
    """Sample view c at the projection of every pixel of view k; return warped image and validity."""
    global PIX
    if PIX is None:
        ys, xs = torch.meshgrid(torch.arange(256, device=DEV), torch.arange(256, device=DEV), indexing="ij")
        PIX = torch.stack([(xs + 0.5) / 256, (ys + 0.5) / 256, torch.ones_like(xs, dtype=torch.float32)], 0).reshape(3, -1).float()
    cam = torch.linalg.inv(K_k) @ PIX * (s * d_k.reshape(1, -1))
    world = c2w_k[:3, :3] @ cam + c2w_k[:3, 3:]
    w2c = torch.linalg.inv(c2w_c)
    pc = w2c[:3, :3] @ world + w2c[:3, 3:]
    z = pc[2]
    uv = (K_c @ pc)[:2] / z.clamp(min=1e-6)
    grid = (uv * 2 - 1).T.reshape(1, 256, 256, 2)
    inside = (z > 1e-3) & (uv[0] > 0) & (uv[0] < 1) & (uv[1] > 0) & (uv[1] < 1)
    w = F.grid_sample(img_c[None], grid, align_corners=False)[0]
    dz = F.grid_sample((s * d_c)[None, None], grid, align_corners=False)[0, 0].reshape(-1)
    valid = inside & (z < 1.1 * dz)
    return w, valid.reshape(256, 256)


def residual(img_k, w, valid):
    v = valid & (w.mean(0) > 0.03) & (img_k.mean(0) > 0.03)
    if v.sum() < 500:
        return None, v
    gain = torch.stack([torch.median(img_k[c][v] / w[c][v].clamp(min=1e-3)) for c in range(3)])
    lum_w = torch.tensor(LUMA, device=DEV)
    r = ((img_k - gain[:, None, None] * w) * lum_w[:, None, None]).sum(0).abs()
    return torch.where(valid, r, torch.zeros_like(r)), valid


SCALES = torch.logspace(-2, 2, 81).tolist()


def twoview(img_k, img_c, d_k, d_c, K_k, K_c, c2w_k, c2w_c):
    best = (np.inf, None)
    for s in SCALES:
        w, valid = warp(img_c, d_k, d_c, K_k, K_c, c2w_k, c2w_c, s)
        r, _ = residual(img_k, w, valid)
        if r is None:
            continue
        cost = (r[valid].sum() + 0.15 * (~valid).sum()) / valid.numel()
        if cost < best[0]:
            best = (cost.item(), (r, s, valid.float().mean().item()))
    if best[1] is None:
        return np.zeros((256, 256), np.float32), np.nan, 0.0
    r, s, frac = best[1]
    return r.clamp(0, 1).cpu().numpy(), s, frac


stats = {k: {"n": 0, "t": 0.0} for k in args.dets}
tv_log = []
torch.cuda.reset_peak_memory_stats()
for n, p in enumerate(files):
    z = np.load(p)
    keys = ["ctx0", "ctx1"] + [f"t{int(t)}" for t in z["target_index"]]
    imgs = list(z["context"].transpose(0, 2, 3, 1)) + list(z["target_gt"].transpose(0, 2, 3, 1))
    frames = [int(c) for c in z["context_index"]] + [int(t) for t in z["target_index"]]
    Ks = [torch.tensor(k, device=DEV).float() for k in list(z["ctx_K"]) + list(z["tgt_K"])]
    c2ws = [torch.tensor(c, device=DEV).float() for c in list(z["ctx_c2w"]) + list(z["tgt_c2w"])]
    for det in args.dets:
        t0 = time.perf_counter()
        maps = {}
        if det == "twoview":
            ims = [torch.from_numpy(im.transpose(2, 0, 1).astype(np.float32) / 255).to(DEV) for im in imgs]
            ds = [depth(im) for im in imgs]
            for i, k in enumerate(keys):
                c = 1 if i == 0 else 0 if i == 1 else int(np.argmin([abs(frames[i] - frames[0]), abs(frames[i] - frames[1])]))
                m, s, frac = twoview(ims[i], ims[c], ds[i], ds[c], Ks[i], Ks[c], c2ws[i], c2ws[c])
                maps[k] = m
                tv_log.append({"scene": p.stem, "image": k, "partner": keys[c], "scale": s, "valid_frac": frac})
        else:
            for k, im in zip(keys, imgs):
                maps[k] = marigold(det, im) if det.startswith("marigold") else dms(im)
        (OUT / det).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / det / f"{p.stem}.npz", **{k: v.astype(np.float16) for k, v in maps.items()})
        stats[det]["n"] += len(keys)
        stats[det]["t"] += time.perf_counter() - t0
    if n in (0, 4) or (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(files)} scenes; " + ", ".join(f"{d} {v['t'] / max(v['n'], 1):.2f} s/img" for d, v in stats.items()), flush=True)

for det in args.dets:
    meta = {"threshold": THRESH[det], "threshold_source": "fixed in the plan before running", "n_images": stats[det]["n"],
            "seconds_per_image": stats[det]["t"] / max(stats[det]["n"], 1), "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            "map": MAPS[det], "subset": bool(scenes)}
    json.dump(meta, open(OUT / det / "meta.json", "w"), indent=1)
if tv_log:
    import csv
    with open(OUT / "twoview" / ("scale_log_subset.csv" if scenes else "scale_log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tv_log[0]))
        w.writeheader()
        w.writerows(tv_log)
print("done", {d: round(v["t"] / max(v["n"], 1), 2) for d, v in stats.items()})
