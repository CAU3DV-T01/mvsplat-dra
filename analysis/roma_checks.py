"""RoMa checks for selected and reference RE10K test scenes (runs in the `roma` environment).

Per scene (official evaluation index: contexts L, R and three targets):
  1. Context overlap as in NoPoSplat (Appendix): symmetric RoMa matching L<->R, a pixel counts
     as matched if certainty > 0.005, overlap = min of the two directions. Also reported at
     stricter thresholds to test how much the result depends on that choice.
  2. Target coverage: for each target T, certainty of T->L and T->R; a target pixel is covered
     if either context matches it. Maps are saved for targets listed in selection.csv.
  3. Ground-truth pose check for L-R and each T-L, T-R pair: Sampson distance of sampled
     matches to the epipolar geometry implied by the dataset poses (pixels, 256 x 256 image),
     and the relative pose estimated from the matches alone (essential matrix with RANSAC)
     compared with the dataset relative pose.
Images get MVSplat's preprocessing: Lanczos resize to height 256, then a 256 x 256 centre crop.

Usage (from MVSplat/):
  python ../analysis/roma_checks.py STAGE2_DIR [--weights outdoor|indoor] [--limit N] [--tag NAME]
"""

import argparse
import csv
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from romatch import roma_indoor, roma_outdoor

ap = argparse.ArgumentParser()
ap.add_argument("stage2_dir")
ap.add_argument("--weights", default="outdoor", choices=["outdoor", "indoor"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--tag", default="")
args = ap.parse_args()
OUT = Path(args.stage2_dir)
TAG = args.tag or args.weights
dev = torch.device("cuda")
torch.manual_seed(0)  # RoMa samples matches at random
cv2.setRNGSeed(0)  # RANSAC
THRESHOLDS = (0.005, 0.05, 0.5)
S = 256  # evaluation image size

# use_custom_corr=False: the fused CUDA correlation kernel (optional extra) is not installed;
# the PyTorch path computes the same local correlation.
model = (roma_outdoor if args.weights == "outdoor" else roma_indoor)(device=dev, use_custom_corr=False)
index = json.load(open("assets/evaluation_index_re10k.json"))
chunk_of = json.load(open("datasets/re10k/test/index.json"))
scenes = json.load(open(OUT / "roma_scenes.json"))
order = [(s, "selected") for s in scenes["selected"]] + [(s, "reference") for s in scenes["reference"]]
if args.limit:
    order = order[: args.limit]
save_maps = {}
for r in csv.DictReader(open(OUT / "selection.csv")):
    save_maps.setdefault(r["scene"], set()).add(int(r["target"]))
(OUT / f"roma_maps_{TAG}").mkdir(parents=True, exist_ok=True)


def crop_image(jpeg_bytes):
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    scale = S / min(w, h)
    ws, hs = round(w * scale), round(h * scale)
    im = im.resize((ws, hs), Image.LANCZOS)
    col, row = (ws - S) // 2, (hs - S) // 2
    return im.crop((col, row, col + S, row + S)), (scale, col, row, w, h)


def pixel_intrinsics(cam, geom):
    """Exact pinhole matrix of the 256 x 256 crop, from normalized RE10K intrinsics."""
    scale, col, row, w, h = geom
    fx, fy, cx, cy = cam[:4].tolist()
    return np.array([[fx * w * scale, 0, cx * w * scale - col], [0, fy * h * scale, cy * h * scale - row], [0, 0, 1]])


def w2c(cam):
    m = np.eye(4)
    m[:3] = cam[6:].reshape(3, 4).numpy()
    return m


def match(im_a, im_b):
    warp, cert = model.match(im_a, im_b, device=dev)
    return warp[0], cert[0]  # (H, 2W, 4), (H, 2W); left half: A->B, right half: B->A


def pose_check(warp, cert, K_a, K_b, T_ab):
    """Sampson error of RoMa matches against the dataset relative pose, and the pose RoMa implies."""
    matches, _ = model.sample(warp[None] if warp.dim() == 3 else warp, cert[None] if cert.dim() == 2 else cert, num=4000)
    if len(matches) < 50:
        return {"n": len(matches)}
    ka, kb = model.to_pixel_coordinates(matches, S, S, S, S)
    pa, pb = ka.cpu().numpy().astype(np.float64), kb.cpu().numpy().astype(np.float64)
    R, t = T_ab[:3, :3], T_ab[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Fm = np.linalg.inv(K_b).T @ tx @ R @ np.linalg.inv(K_a)
    ha, hb = np.c_[pa, np.ones(len(pa))], np.c_[pb, np.ones(len(pb))]
    Fa, Ftb = ha @ Fm.T, hb @ Fm
    num = np.sum(hb * Fa, 1) ** 2
    sampson = np.sqrt(num / (Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2 + 1e-12))
    out = {"n": len(pa), "sampson_med_px": float(np.median(sampson)), "sampson_frac_gt2px": float(np.mean(sampson > 2))}
    # Relative pose from matches alone (normalized coordinates, so both intrinsics are honoured).
    na = cv2.undistortPoints(pa[:, None], K_a, None)[:, 0]
    nb = cv2.undistortPoints(pb[:, None], K_b, None)[:, 0]
    E, inl = cv2.findEssentialMat(na, nb, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=1.0 / K_a[0, 0])
    if E is None or E.shape != (3, 3):
        return out
    _, R_est, t_est, _ = cv2.recoverPose(E, na, nb, np.eye(3), mask=inl)
    rot_err = np.degrees(np.arccos(np.clip((np.trace(R_est.T @ R) - 1) / 2, -1, 1)))
    tn = np.linalg.norm(t)
    tr_err = np.degrees(np.arccos(np.clip(abs(float(t_est[:, 0] @ t) / tn), -1, 1))) if tn > 1e-9 else float("nan")
    out.update({"rot_err_deg": float(rot_err), "trans_dir_err_deg": float(tr_err), "inlier_frac": float(inl.mean())})
    return out


rows, t0 = [], time.time()
cache = {}
for n_done, (scene, kind) in enumerate(order):
    path = Path("datasets/re10k/test") / chunk_of[scene]
    if path not in cache:
        cache = {path: {e["key"]: e for e in torch.load(path)}}
    ex = cache[path][scene]
    entry = index[scene]
    L, Rr = entry["context"]
    ims, Ks, poses = {}, {}, {}
    for i in [L, Rr, *entry["target"]]:
        ims[i], geom = crop_image(ex["images"][i].numpy().tobytes())
        Ks[i], poses[i] = pixel_intrinsics(ex["cameras"][i], geom), w2c(ex["cameras"][i])
    rel = lambda a, b: poses[b] @ np.linalg.inv(poses[a])  # camera a -> camera b  # noqa: E731

    with torch.no_grad():
        warp, cert = match(ims[L], ims[Rr])
    W = cert.shape[1] // 2
    row = {"scene": scene, "kind": kind, "pair": "L-R", "target": -1}
    for th in THRESHOLDS:
        r_lr, r_rl = (cert[:, :W] > th).float().mean().item(), (cert[:, W:] > th).float().mean().item()
        row[f"overlap@{th}"] = round(min(r_lr, r_rl), 4)
        row[f"overlap_max_dir@{th}"] = round(max(r_lr, r_rl), 4)
    row.update({k: round(v, 4) for k, v in pose_check(warp, cert, Ks[L], Ks[Rr], rel(L, Rr)).items()})
    rows.append(row)

    for t in entry["target"]:
        certs = []
        for c in (L, Rr):
            prow = {"scene": scene, "kind": kind, "pair": f"T-{'L' if c == L else 'R'}", "target": t}
            if t == c:  # target is this context frame: no baseline, pose check not applicable
                certs.append(None)
                prow["same_frame"] = 1
                rows.append(prow)
                continue
            with torch.no_grad():
                warp, cert = match(ims[t], ims[c])
            W = cert.shape[1] // 2
            certs.append(cert[:, :W])
            prow.update({k: round(v, 4) for k, v in pose_check(warp, cert, Ks[t], Ks[c], rel(t, c)).items()})
            rows.append(prow)
        ref = next(c for c in certs if c is not None)
        certs = [torch.ones_like(ref) if c is None else c for c in certs]  # identical frame covers everything
        cov = torch.maximum(certs[0], certs[1])
        crow = {"scene": scene, "kind": kind, "pair": "T-coverage", "target": t}
        for th in THRESHOLDS:
            crow[f"coverage@{th}"] = round((cov > th).float().mean().item(), 4)
        rows.append(crow)
        if t in save_maps.get(scene, ()):
            small = F.interpolate(cov[None, None].float(), size=(S, S), mode="area")[0, 0]
            np.save(OUT / f"roma_maps_{TAG}" / f"{scene}_{t:04d}_coverage.npy", small.cpu().numpy().astype(np.float16))
    if n_done in (0, 4) or (n_done + 1) % 50 == 0:
        print(f"{n_done + 1}/{len(order)} scenes, {(time.time() - t0) / (n_done + 1):.2f} s per scene", flush=True)

keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("scene", "kind", "pair", "target"), k))
with open(OUT / f"roma_{TAG}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(f"done: {len(order)} scenes in {(time.time() - t0) / 60:.1f} min; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
