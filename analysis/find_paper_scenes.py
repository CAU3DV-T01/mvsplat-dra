"""Find the RE10K test scenes shown in a paper figure by image matching.

The figure image has, per example, two input thumbnails (context views) and a ground-truth panel
(target view). Every scene of the official evaluation index is compared at low resolution:
frames are center-cropped to a square (as the data loader does after resizing the short side to
256) and reduced to 24 x 24; the score is the normalized cross-correlation (NCC) with the panel.
Scene score = mean NCC of the two inputs (best of the two orders); the GT panel (which carries red
boxes in the figure) is reported separately as a check.

Usage (mvsplat env, from team_project/):  python analysis/find_paper_scenes.py FIGURE.png OUT.json
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

FIG, OUT = sys.argv[1], sys.argv[2]
R = 24
# Panels found by detecting non-white rectangles in the figure: (left, top, right, bottom).
PANELS = {
    "example1": {"in_top": (25, 69, 160, 203), "in_bottom": (25, 208, 160, 342), "gt": (442, 69, 715, 342)},
    "example2": {"in_top": (1005, 69, 1140, 203), "in_bottom": (1005, 208, 1140, 342), "gt": (1420, 69, 1694, 342)},
}


def vec(img):
    a = np.asarray(img.convert("RGB").resize((R, R), Image.BILINEAR), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def frame_vec(jpeg):
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (im.size[0] // 4, im.size[1] // 4))  # fast reduced-size JPEG decode
    w, h = im.size
    s = min(w, h)
    return vec(im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)))


fig = Image.open(FIG).convert("RGB")
ref = {ex: {k: vec(fig.crop(b)) for k, b in p.items()} for ex, p in PANELS.items()}
index = {k: v for k, v in json.load(open("MVSplat/assets/evaluation_index_re10k.json")).items() if v is not None}
chunk_of = json.load(open("datasets/re10k/test/index.json"))
by_chunk = {}
for k in index:
    by_chunk.setdefault(chunk_of[k], []).append(k)

results, t0 = [], time.time()
for n, (chunk, keys) in enumerate(sorted(by_chunk.items())):
    data = {e["key"]: e for e in torch.load(Path("datasets/re10k/test") / chunk) if e["key"] in keys}
    for k in keys:
        e, ix = data[k], index[k]
        c = [frame_vec(e["images"][i].numpy().tobytes()) for i in ix["context"]]
        t = [frame_vec(e["images"][i].numpy().tobytes()) for i in ix["target"]]
        row = {"scene": k, "context": ix["context"], "target": ix["target"]}
        for ex, r in ref.items():
            s_in = max((c[0] @ r["in_top"] + c[1] @ r["in_bottom"]) / 2, (c[1] @ r["in_top"] + c[0] @ r["in_bottom"]) / 2)
            gt = [float(v @ r["gt"]) for v in t]
            row[ex] = {"inputs": float(s_in), "gt_best": max(gt), "gt_target": ix["target"][int(np.argmax(gt))]}
        results.append(row)
    if n % 50 == 0:
        print(f"{n + 1}/{len(by_chunk)} chunks, {len(results)} scenes, {time.time() - t0:.0f} s", flush=True)

json.dump(results, open(OUT, "w"))
for ex in PANELS:
    top = sorted(results, key=lambda r: -r[ex]["inputs"])[:5]
    print(f"\n{ex}: top scenes by input match")
    for r in top:
        print(f"  {r['scene']}  inputs NCC {r[ex]['inputs']:.3f}  GT NCC {r[ex]['gt_best']:.3f} (target {r[ex]['gt_target']})  context {r['context']}")
print(f"done in {(time.time() - t0) / 60:.1f} min")
