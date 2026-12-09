"""Oracle pair selection, part 1: render the same targets from many valid context pairs.

Question: how much could the choice of the context pair improve MVSplat (frozen), and how much of
that does geometry alone already explain? This bounds what any selection cue (for example the
light-shape cue) can add.

Per scene of the stage 3 index:
  targets T   the official targets strictly between the official context frames (a target equal to
              a context frame is dropped, since it is copied rather than rendered).
  pool        frame pairs (i, j) on a 5-frame grid anchored at the official pair, with i < min T,
              j > max T, 45 <= j - i <= 135 and frustum overlap >= 0.6. These are the rules the
              benchmark used to draw the official pair (config/generate_evaluation_index.yaml,
              src/evaluation/evaluation_index_generator.py), so every pair in the pool is one the
              benchmark could have chosen. At most MAX_POOL pairs: the official pair plus a seeded
              random subset.
Per pair (one row of pairs.csv):
  geometry    gap, overlap, translation, rotation_deg, proximity = mean over T of the distance from
              the target camera to the nearer context camera (all known before rendering)
  quality     PSNR (src/evaluation/metrics.compute_psnr) and LPIPS (VGG) per target and mean over T
  internals   per context view (L = i, R = j), from MVSplat's final depth distribution
              p = softmax(depth_head_lowres) at 64 x 64: secondary mass (p more than 4 bins from the
              argmax) and shift = |softmax average - argmax| in candidate bins (the "average lands
              between two modes" signature), each averaged over the bright light region (stage 5
              rule: luminance >= 0.92, components >= 150 px, reduced to 64 x 64 cells), its 3-cell
              ring and the rest, using only cells whose final point lands inside the other view.

Usage (mvsplat env, from MVSplat/):  python ../analysis/oracle_pairs.py STAGE3_DIR OUT_DIR [--limit N]
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from scipy.ndimage import binary_dilation, binary_opening, label
from torch.utils.data import default_collate

ap = argparse.ArgumentParser()
ap.add_argument("stage3_dir")
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
S3, OUT = Path(args.stage3_dir).resolve(), Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, ".")
REPO = Path(".").resolve()

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.dataset import get_dataset
    from src.dataset.shims.crop_shim import apply_crop_shim
    from src.evaluation.metrics import compute_psnr
    from src.geometry.epipolar_lines import project_rays
    from src.geometry.projection import get_world_rays, sample_image_grid
    from src.global_cfg import set_cfg
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder

import lpips  # noqa: E402

torch.set_float32_matmul_precision("high")  # same as src/main.py
DEV = torch.device("cuda")
STEP, MIN_GAP, MAX_GAP, MIN_OVERLAP, MAX_POOL = 5, 45, 135, 0.6, 40
WINDOW = 4  # bins around the argmax counted as the main mode (as in stage3_internals.py)
LUMA = np.array([0.299, 0.587, 0.114])
XY = rearrange(sample_image_grid((180, 320), DEV)[0], "h w xy -> (h w) xy")  # grid of the index generator


def overlap(ext, k, i, j):
    """min of the two directions, as in the evaluation index generator."""
    oi, di = get_world_rays(XY, ext[i], k[i])
    oj, dj = get_world_rays(XY, ext[j], k[j])
    onto_j = project_rays(oi, di, ext[j], k[j])["overlaps_image"].float().mean()
    onto_i = project_rays(oj, dj, ext[i], k[i])["overlaps_image"].float().mean()
    return min(onto_i.item(), onto_j.item())


def rotation_deg(a, b):
    r = a[:3, :3].T @ b[:3, :3]
    return torch.rad2deg(torch.arccos(((torch.trace(r) - 1) / 2).clamp(-1, 1))).item()


def bright64(img_u8):
    """Stage 5 bright light region at 256 x 256, reduced to the 64 x 64 cost-volume cells."""
    lum = (img_u8.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)
    m = binary_opening(lum >= 0.92, iterations=1)
    lab, n = label(m)
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        m = np.isin(lab, np.flatnonzero(sizes >= 150) + 1)
    return m.reshape(64, 4, 64, 4).any((1, 3)), float(m.mean())


def covisible64(depth, K, c2w):
    """1 where the final point of a 64 x 64 cell centre lands inside the other context view."""
    d = F.avg_pool2d(depth[:, None], 4)[:, 0]  # (2, 64, 64)
    g = (torch.arange(64, device=DEV) + 0.5) / 64
    ys, xs = torch.meshgrid(g, g, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    out = []
    for a, b in ((0, 1), (1, 0)):
        pts = (pix @ torch.linalg.inv(K[a]).T) * d[a].reshape(-1, 1)
        pts = pts @ c2w[a][:3, :3].T + c2w[a][:3, 3]
        w2c = torch.linalg.inv(c2w[b])
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ K[b].T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        out.append(((pc[:, 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)).reshape(64, 64))
    return torch.stack(out).cpu().numpy()


def main():
    index = json.load(open(S3 / "evaluation_index_stage3.json"))
    scenes = sorted(index)
    if args.limit:
        scenes = scenes[: args.limit]
    chunk_of = json.load(open(REPO / "datasets/re10k/test/index.json"))
    by_chunk = defaultdict(list)
    for s in scenes:
        by_chunk[chunk_of[s]].append(s)

    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                              f"dataset.roots=[{REPO / 'datasets/re10k'}]",
                                              f"dataset.view_sampler.index_path={S3 / 'evaluation_index_stage3.json'}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    ds = get_dataset(cfg.dataset, "test", None)  # only its pose and image conversion are used
    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    state = torch.load(REPO / "checkpoints/re10k.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    encoder, decoder = encoder.to(DEV).eval(), decoder.to(DEV).eval()
    shim = encoder.get_data_shim()
    lp_net = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    cap = {}
    dp = encoder.depth_predictor
    dp.depth_head_lowres.register_forward_hook(lambda m, i, o: cap.__setitem__("logits", o.detach()))
    dp.register_forward_hook(lambda m, i, o: cap.__setitem__("depths", o[0].detach()))
    n_cand = dp.num_depth_candidates
    bins = torch.arange(n_cand, device=DEV, dtype=torch.float32)[None, :, None, None]

    fh = open(OUT / "pairs.csv", "w", newline="")
    writer, n_done, n_pairs, t0 = None, 0, 0, time.time()
    with torch.no_grad():
        for chunk, keys in sorted(by_chunk.items()):
            data = {e["key"]: e for e in torch.load(REPO / "datasets/re10k/test" / chunk) if e["key"] in keys}
            for key in keys:
                ex, entry = data[key], index[key]
                c0, c1 = entry["context"]
                T = [t for t in entry["target"] if c0 < t < c1]
                if not T:
                    continue
                ext, K = ds.convert_poses(ex["cameras"])  # camera-to-world, normalized K
                ext_g, K_g = ext.to(DEV), K.to(DEV)
                nf = len(ext)
                cand = [(c0 + STEP * a, c1 + STEP * b) for a in range(-MAX_GAP // STEP - 1, MAX_GAP // STEP + 2)
                        for b in range(-MAX_GAP // STEP - 1, MAX_GAP // STEP + 2)]
                cand = [(i, j) for i, j in cand if 0 <= i < min(T) and max(T) < j < nf and MIN_GAP <= j - i <= MAX_GAP]
                pool = []
                for i, j in cand:
                    ov = 1.0 if (i, j) == (c0, c1) else overlap(ext_g, K_g, i, j)  # the official pair passed the rule
                    if (i, j) == (c0, c1) or ov >= MIN_OVERLAP:
                        pool.append((i, j, ov))
                rest = [p for p in pool if (p[0], p[1]) != (c0, c1)]
                rng = np.random.default_rng(int(key[:8], 16))
                if len(rest) > MAX_POOL - 1:
                    rest = [rest[k] for k in sorted(rng.choice(len(rest), MAX_POOL - 1, replace=False))]
                official_ov = overlap(ext_g, K_g, c0, c1)
                pool = [(c0, c1, official_ov)] + rest

                cache = {}
                def imgs(frames):  # noqa: E306
                    for f in frames:
                        if f not in cache:
                            cache[f] = ds.convert_images([ex["images"][f]])[0]
                    return torch.stack([cache[f] for f in frames])
                tgt_img = imgs(T)
                for i, j, ov in pool:
                    ci, ti = torch.tensor([i, j]), torch.tensor(T)
                    views = lambda idx, im: {"extrinsics": ext[idx], "intrinsics": K[idx], "image": im,  # noqa: E731
                                             "near": ds.get_bound("near", len(idx)), "far": ds.get_bound("far", len(idx)), "index": idx}
                    example = apply_crop_shim({"context": views(ci, imgs([i, j])), "target": views(ti, tgt_img), "scene": key}, (256, 256))
                    batch = default_collate([example])  # contiguous copies, as the DataLoader makes; strided crops change the numerics
                    batch = shim({k: ({kk: vv.to(DEV) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
                    ctx, tgt = batch["context"], batch["target"]
                    gs = encoder(ctx, 0, deterministic=False)
                    out = decoder.forward(gs, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (256, 256))
                    pred, gt = out.color[0], tgt["image"][0]
                    psnr = compute_psnr(gt, pred).cpu().numpy()
                    lp = lp_net(gt * 2 - 1, pred * 2 - 1).flatten().cpu().numpy()

                    p = F.softmax(cap["logits"], dim=1)  # (2, D, 64, 64)
                    k_ = p.argmax(1, keepdim=True)
                    secondary = (p * ((bins - k_).abs() > WINDOW)).sum(1).cpu().numpy()
                    shift = ((p * bins).sum(1) - k_[:, 0].float()).abs().cpu().numpy()
                    depth = rearrange(cap["depths"], "b v (h w) s d -> (b v s d) h w", h=256, w=256)
                    covis = covisible64(depth, ctx["intrinsics"][0], ctx["extrinsics"][0])
                    c_img = (ctx["image"][0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)

                    proximity = np.mean([min((ext[t][:3, 3] - ext[c][:3, 3]).norm().item() for c in (i, j)) for t in T])
                    row = {"scene": key, "i": i, "j": j, "official": int((i, j) == (c0, c1)), "n_pool": len(pool),
                           "targets": " ".join(map(str, T)), "gap": j - i, "overlap": round(ov, 4),
                           "translation": round((ext[i][:3, 3] - ext[j][:3, 3]).norm().item(), 5),
                           "rotation_deg": round(rotation_deg(ext[i], ext[j]), 3), "proximity": round(float(proximity), 5),
                           "psnr": round(float(psnr.mean()), 4), "lpips": round(float(lp.mean()), 5),
                           "psnr_targets": " ".join(f"{x:.4f}" for x in psnr)}
                    for v, tag in enumerate("LR"):
                        b64, frac = bright64(c_img[v])
                        row[f"bright_{tag}"] = round(frac, 5)
                        ring = binary_dilation(b64, iterations=3) & ~b64
                        rest_m = ~binary_dilation(b64, iterations=3)
                        for name, m in (("region", b64), ("ring", ring), ("rest", rest_m)):
                            m = m & covis[v]
                            ok = m.sum() >= (5 if name != "rest" else 50)
                            row[f"sec_{name}_{tag}"] = round(float(secondary[v][m].mean()), 5) if ok else ""
                            row[f"shift_{name}_{tag}"] = round(float(shift[v][m].mean()), 4) if ok else ""
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
                        writer.writeheader()
                    writer.writerow(row)
                    n_pairs += 1
                fh.flush()
                n_done += 1
                if n_done in (1, 5) or n_done % 25 == 0:
                    el = time.time() - t0
                    print(f"{n_done}/{len(scenes)} scenes, {n_pairs} pairs, {el / 60:.1f} min, {el / n_pairs:.3f} s per pair", flush=True)
    fh.close()
    print(f"done: {n_done} scenes, {n_pairs} pairs in {(time.time() - t0) / 60:.1f} min; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
