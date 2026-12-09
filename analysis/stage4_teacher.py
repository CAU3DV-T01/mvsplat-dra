"""Stage 4 (label-free lighting study), part 1: temporal "teacher" maps for each context view.

For every scene with stage 3 internals and for each context view a (L, R):
  1. take 16 frames evenly spaced strictly between the two context frames (the video in between);
  2. lift view a's pixels to 3D with MVSplat's final depth and the dataset pose, project them into
     each frame, and sample the frame's colour;
  3. fit a per-channel cubic polynomial colour map from each frame onto view a (trimmed least
     squares), so a global, possibly non-linear exposure change between frames does not count;
  4. variation = median absolute deviation of the mapped luminance over the frames that see the
     point (at least 8 of 16);
  5. norm = variation / (local luminance gradient + 0.05): misalignment from a slightly wrong depth
     changes brightness in proportion to the image gradient, while lighting changes also appear on
     smooth surfaces, so the ratio keeps lighting and suppresses edge misalignment.
Also saved: luminance, gradient, clipped pixels (any channel >= 0.98), and depth edges (pixels
near a depth discontinuity, where frames can see around objects).

Usage (from MVSplat/):  python ../analysis/stage4_teacher.py STAGE3_DIR OUT_DIR [--limit N]
"""

import argparse
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter, sobel

ap = argparse.ArgumentParser()
ap.add_argument("stage3_dir")
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
S3, OUT = Path(args.stage3_dir), Path(args.out_dir)
(OUT / "teacher").mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda")
S, NF = 256, 16
LUMA = torch.tensor([0.299, 0.587, 0.114], device=DEV)
chunk_of = json.load(open("datasets/re10k/test/index.json"))


def crop(jpeg):
    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = im.size
    s = S / min(w, h)
    ws, hs = round(w * s), round(h * s)
    im = im.resize((ws, hs), Image.LANCZOS)
    col, row = (ws - S) // 2, (hs - S) // 2
    img = torch.tensor(np.asarray(im.crop((col, row, col + S, row + S))), device=DEV).float().permute(2, 0, 1) / 255
    return img, (s, col, row, w, h)


def k_norm(cam, g):
    s, col, row, w, h = g
    fx, fy, cx, cy = cam[:4].tolist()
    return torch.tensor([[fx * w * s / S, 0, (cx * w * s - col) / S], [0, fy * h * s / S, (cy * h * s - row) / S], [0, 0, 1]], device=DEV)


def c2w_of(cam):
    m = torch.eye(4, device=DEV)
    m[:3] = cam[6:].reshape(3, 4).to(DEV)
    return torch.linalg.inv(m)


def colour_fit(src, dst, ok):
    """Per-channel cubic polynomial dst ~ p(src) on ok pixels; refit once without the worst 10 %."""
    out = torch.empty_like(src)
    basis = lambda x: torch.stack([x ** 3, x ** 2, x, torch.ones_like(x)], -1)  # noqa: E731
    for c in range(3):
        x, y = src[c][ok], dst[c][ok]
        keep = torch.ones_like(x, dtype=torch.bool)
        for _ in range(2):
            coef = torch.linalg.lstsq(basis(x[keep]), y[keep][:, None]).solution[:, 0]
            res = (basis(x) @ coef - y).abs()
            keep = res <= torch.quantile(res, 0.9)
        out[c] = (basis(src[c].reshape(-1)) @ coef).reshape(src[c].shape)
    return out


ys, xs = torch.meshgrid((torch.arange(S, device=DEV) + 0.5) / S, (torch.arange(S, device=DEV) + 0.5) / S, indexing="ij")
PIX = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)

scenes = sorted(p.stem for p in (S3 / "internals").glob("*.npz"))
if args.limit:
    scenes = scenes[: args.limit]
by_chunk = defaultdict(list)
for s in scenes:
    by_chunk[chunk_of[s]].append(s)
t0, n = time.time(), 0
for chunk, members in sorted(by_chunk.items()):
    examples = {e["key"]: e for e in torch.load(Path("datasets/re10k/test") / chunk) if e["key"] in members}
    for scene in members:
        z, ex = np.load(S3 / "internals" / f"{scene}.npz"), examples[scene]
        L, R = [int(i) for i in z["context_index"]]
        frames = np.unique(np.linspace(L + 1, R - 1, NF).round().astype(int))
        stack_imgs = [crop(ex["images"][k].numpy().tobytes()) for k in frames]
        cams = [(k_norm(ex["cameras"][k], g), c2w_of(ex["cameras"][k])) for k, (_, g) in zip(frames, stack_imgs)]
        out = {}
        for a in (0, 1):
            I = torch.tensor(z["context"][a], device=DEV).float() / 255
            D = torch.tensor(z["depth"][a].astype(np.float32), device=DEV)
            K, C = torch.tensor(z["ctx_K"][a], device=DEV), torch.tensor(z["ctx_c2w"][a], device=DEV)
            pts = (PIX @ torch.linalg.inv(K).T) * D.reshape(-1, 1)
            pts = pts @ C[:3, :3].T + C[:3, 3]
            lums, oks = [], []
            for (img, _), (Kk, Ck) in zip(stack_imgs, cams):
                w2c = torch.linalg.inv(Ck)
                pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
                uv = pc @ Kk.T
                uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
                ok = ((pc[:, 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)).reshape(S, S)
                if ok.sum() < 1000:
                    continue
                col = F.grid_sample(img[None], (uv * 2 - 1).reshape(1, S, S, 2), align_corners=False)[0]
                mapped = colour_fit(col, I, ok)
                lums.append((mapped * LUMA[:, None, None]).sum(0))
                oks.append(ok)
            lum = (I * LUMA[:, None, None]).sum(0).cpu().numpy()
            grad = gaussian_filter(np.hypot(sobel(lum, 0), sobel(lum, 1)), 2)
            if lums:
                st = torch.where(torch.stack(oks), torch.stack(lums), torch.full_like(torch.stack(lums), float("nan")))
                med = st.nanmedian(0).values
                mad = (st - med).abs().nanmedian(0).values
                nvalid = torch.stack(oks).sum(0)
                mad = torch.where(nvalid >= 8, mad, torch.full_like(mad, float("nan"))).cpu().numpy()
            else:
                mad, nvalid = np.full((S, S), np.nan), torch.zeros((S, S), device=DEV)
            logd = np.log(z["depth"][a].astype(np.float32))
            dedge = binary_dilation(np.hypot(sobel(logd, 0), sobel(logd, 1)) > 0.5, iterations=3)
            tag = "LR"[a]
            out.update({f"{tag}_var": mad.astype(np.float16), f"{tag}_norm": (mad / (grad + 0.05)).astype(np.float16),
                        f"{tag}_lum": lum.astype(np.float16), f"{tag}_grad": grad.astype(np.float16),
                        f"{tag}_clip": (z["context"][a] >= 250).any(0), f"{tag}_depth_edge": dedge,
                        f"{tag}_nframes": nvalid.cpu().numpy().astype(np.uint8)})
        np.savez_compressed(OUT / "teacher" / f"{scene}.npz", frames=frames, **out)
        n += 1
        if n in (1, 5) or n % 100 == 0:
            print(f"{n}/{len(scenes)} scenes, {(time.time() - t0) / n:.2f} s per scene", flush=True)
print(f"done: {n} scenes in {(time.time() - t0) / 60:.1f} min")
