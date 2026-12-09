"""Two follow-up checks on the RoMa results (runs in the `roma` environment).

--matches SCENE [SCENE ...]: for each scene, take the pair with the largest Sampson distance in
    roma_outdoor.csv, re-match it, and draw the sampled matches on both images, coloured by their
    Sampson distance to the dataset epipolar geometry (green < 1 px, yellow 1-5 px, red > 5 px).
--resolution N: for N reference scenes, compare target coverage and context overlap computed
    from 256 x 256 crops (as in roma_checks.py and NoPoSplat) with the same field of view at the
    native resolution (central 360 x 360 crop of the 360 x 640 frame, no downscaling), to test
    whether low certainty on plain surfaces comes from the low input resolution. RoMa resizes
    inputs to a square, so the full 360 x 640 frame would be distorted and is not used.

Usage (from MVSplat/):  python ../analysis/roma_inspect.py STAGE2_DIR (--matches ... | --resolution N)
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from romatch import roma_outdoor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
ap = argparse.ArgumentParser()
ap.add_argument("stage2_dir")
ap.add_argument("--matches", nargs="*", default=[])
ap.add_argument("--resolution", type=int, default=0)
args = ap.parse_args()
D = Path(args.stage2_dir)
dev = torch.device("cuda")
torch.manual_seed(0)
model = roma_outdoor(device=dev, use_custom_corr=False)
index = json.load(open("assets/evaluation_index_re10k.json"))
chunk_of = json.load(open("datasets/re10k/test/index.json"))
S = 256


def example(scene):
    return next(e for e in torch.load(Path("datasets/re10k/test") / chunk_of[scene]) if e["key"] == scene)


def frame(ex, i, crop=True):
    im = Image.open(io.BytesIO(ex["images"][i].numpy().tobytes())).convert("RGB")
    w, h = im.size
    if not crop:  # same field of view as the 256 crop, at native resolution
        side = min(w, h)
        col, row = (w - side) // 2, (h - side) // 2
        return im.crop((col, row, col + side, row + side)), (1.0, col, row, w, h)
    scale = S / min(w, h)
    ws, hs = round(w * scale), round(h * scale)
    im = im.resize((ws, hs), Image.LANCZOS)
    col, row = (ws - S) // 2, (hs - S) // 2
    return im.crop((col, row, col + S, row + S)), (scale, col, row, w, h)


def K_of(cam, geom):
    scale, col, row, w, h = geom
    fx, fy, cx, cy = cam[:4].tolist()
    return np.array([[fx * w * scale, 0, cx * w * scale - col], [0, fy * h * scale, cy * h * scale - row], [0, 0, 1]])


def w2c(cam):
    m = np.eye(4)
    m[:3] = cam[6:].reshape(3, 4).numpy()
    return m


if args.matches:
    all_rows = list(csv.DictReader(open(D / "roma_outdoor.csv")))
    keys = sorted({r["scene"] for r in all_rows})
    args.matches = [next(k for k in keys if k.startswith(m)) for m in args.matches]  # accept key prefixes
    rows = [r for r in all_rows if r["scene"] in args.matches and r["pair"] in ("L-R", "T-L", "T-R")]
    fig, axes = plt.subplots(len(args.matches), 2, figsize=(9, 4.4 * len(args.matches)))
    for ax_row, scene in zip(np.atleast_2d(axes), args.matches):
        cand = [r for r in rows if r["scene"] == scene and r.get("sampson_med_px")]
        worst = max(cand, key=lambda r: float(r["sampson_med_px"]))
        ex, entry = example(scene), index[scene]
        L, R = entry["context"]
        a, b = (L, R) if worst["pair"] == "L-R" else (int(worst["target"]), L if worst["pair"] == "T-L" else R)
        (ia, ga), (ib, gb) = frame(ex, a), frame(ex, b)
        Ka, Kb = K_of(ex["cameras"][a], ga), K_of(ex["cameras"][b], gb)
        T = w2c(ex["cameras"][b]) @ np.linalg.inv(w2c(ex["cameras"][a]))
        with torch.no_grad():
            warp, cert = model.match(ia, ib, device=dev)
        m, _ = model.sample(warp, cert, num=1500)
        pa, pb = (x.cpu().numpy() for x in model.to_pixel_coordinates(m, S, S, S, S))
        t = T[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        Fm = np.linalg.inv(Kb).T @ tx @ T[:3, :3] @ np.linalg.inv(Ka)
        ha, hb = np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))]
        Fa, Ftb = ha @ Fm.T, hb @ Fm
        d = np.sqrt(np.sum(hb * Fa, 1) ** 2 / (Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2 + 1e-12))
        colors = np.where(d < 1, "#1baf7a", np.where(d < 5, "#eda100", "#e34948"))
        for ax, im, p, name in ((ax_row[0], ia, pa, f"frame {a}"), (ax_row[1], ib, pb, f"frame {b}")):
            ax.imshow(im)
            ax.scatter(p[:, 0], p[:, 1], s=4, c=colors, lw=0)
            ax.set_title(f"{scene[:8]} {worst['pair']} {name}", fontsize=9)
            ax.axis("off")
        ax_row[0].text(0, -18, f"median Sampson {np.median(d):.2f} px; > 5 px: {np.mean(d > 5) * 100:.0f}% of matches; rotation between frames "
                       f"{np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))):.1f}°", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(D / "roma_pose_inconsistent.png", dpi=80)
    print("wrote", D / "roma_pose_inconsistent.png")

if args.resolution:
    ref = json.load(open(D / "roma_scenes.json"))["reference"][: args.resolution]
    res = []
    for scene in ref:
        ex, entry = example(scene), index[scene]
        L, R = entry["context"]
        t = entry["target"][1]
        row = {"scene": scene}
        for crop in (True, False):
            ims = {i: frame(ex, i, crop)[0] for i in (L, R, t)}
            with torch.no_grad():
                _, c_lr = model.match(ims[L], ims[R], device=dev)
                _, c_tl = model.match(ims[t], ims[L], device=dev)
                _, c_tr = model.match(ims[t], ims[R], device=dev)
            W = c_lr.shape[-1] // 2
            ov = min((c_lr[..., :W] > 0.5).float().mean().item(), (c_lr[..., W:] > 0.5).float().mean().item())
            cov = (torch.maximum(c_tl[..., :W], c_tr[..., :W]) > 0.5).float().mean().item()
            tag = "crop256" if crop else "native360"
            row[f"overlap@0.5_{tag}"], row[f"coverage@0.5_{tag}"] = ov, cov
        res.append(row)
        print(scene[:8], {k: round(v, 3) for k, v in row.items() if k != "scene"}, flush=True)
    for k in ("overlap@0.5", "coverage@0.5"):
        a = np.array([r[f"{k}_crop256"] for r in res])
        b = np.array([r[f"{k}_native360"] for r in res])
        print(f"{k}: 256 crop median {np.median(a):.3f}, native 360 crop median {np.median(b):.3f}, median ratio native/256 {np.median(b / np.maximum(a, 1e-3)):.2f}")
