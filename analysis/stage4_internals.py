"""Stage 4 (label-free lighting study), part 2: per-pixel cost volume statistics and features.

For each scene in the stage 3 evaluation index and each context view, at 64 x 64:
  inview        number of depth candidates whose 3D point projects inside the other context view
                (outside, MVSplat's warp reads zeros, so those candidates carry no evidence)
  covis         1 if the final depth's 3D point projects inside the other view
  raw_h1, raw_h2  height of the main and of the strongest separate (> 8 bins away) local peak of
                the raw feature correlation, above the curve median, in units of the curve's
                standard deviation, using in-view candidates only (curve smoothed, sigma 1.5 bins).
                Two high peaks = two competing depths; a flat curve with small bumps = two low values.
  raw_sep       distance in bins between those two peaks
  pdf_h1, pdf_h2  the same statistics for the U-Net output distribution (did the U-Net keep the split?)
  wta, coarse, fine  candidate positions of the raw maximum, the softmax-weighted average used by
                MVSplat, and the final refined disparity (0 = far, 127 = near)
  feat          backbone (multi-view transformer) features, 128 x 64 x 64, input of the cost volume

Usage (from MVSplat/):  python ../analysis/stage4_internals.py STAGE3_DIR OUT_DIR [--limit N]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

ap = argparse.ArgumentParser()
ap.add_argument("stage3_dir")
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
S3, OUT = Path(args.stage3_dir).resolve(), Path(args.out_dir).resolve()
sys.path.insert(0, ".")
REPO = Path(".").resolve()

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.model.encoder import get_encoder

torch.set_float32_matmul_precision("high")
DEV = torch.device("cuda")
SEP = 8


def peak_stats(curve, valid):
    """curve, valid: (P, D). Main peak and strongest separate local peak, as z-scores above the median."""
    P, Dn = curve.shape
    kern = torch.exp(-0.5 * (torch.arange(-4, 5, device=DEV) / 1.5) ** 2)
    c = F.conv1d(F.pad(curve[:, None], (4, 4), mode="replicate"), (kern / kern.sum())[None, None])[:, 0]
    cn = torch.where(valid, c, torch.full_like(c, float("nan")))
    med = cn.nanmedian(1, keepdim=True).values
    std = torch.sqrt(torch.nanmean((cn - torch.nanmean(cn, 1, keepdim=True)) ** 2, 1, keepdim=True)).clamp(min=1e-6)
    z = (c - med) / std
    z = torch.where(valid, z, torch.full_like(z, -1e9))
    h1, k1 = z.max(1)
    is_max = z >= F.max_pool1d(z[:, None], 5, 1, 2)[:, 0]
    far = (torch.arange(Dn, device=DEV)[None] - k1[:, None]).abs() > SEP
    z2 = torch.where(is_max & far & valid, z, torch.full_like(z, -1e9))
    h2, k2 = z2.max(1)
    enough = valid.sum(1) >= 2 * SEP + 4
    nan = torch.full_like(h1, float("nan"))
    h2 = torch.where(enough & (h2 > -1e8), h2, nan)
    return torch.where(enough, h1, nan), h2, torch.where(torch.isfinite(h2), (k1 - k2).abs().float(), nan)


def main():
    scenes = sorted(p.stem for p in (S3 / "internals").glob("*.npz"))
    if args.limit:
        scenes = scenes[: args.limit]
    official = json.load(open(REPO / "assets/evaluation_index_re10k.json"))
    (OUT / "internals").mkdir(parents=True, exist_ok=True)
    index_path = OUT / "evaluation_index_stage4.json"
    json.dump({s: official[s] for s in scenes}, open(index_path, "w"))
    os.chdir(REPO)
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                              f"dataset.roots=[{REPO / 'datasets/re10k'}]", f"dataset.view_sampler.index_path={index_path}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    encoder, _ = get_encoder(cfg.model.encoder)
    state = torch.load("checkpoints/re10k.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    encoder = encoder.to(DEV).eval()
    shim = encoder.get_data_shim()
    cap = {}
    dp = encoder.depth_predictor
    encoder.backbone.register_forward_hook(lambda m, i, o: cap.__setitem__("feat", o[0].detach()))
    dp.depth_head_lowres.register_forward_hook(lambda m, i, o: cap.__setitem__("logits", o.detach()))
    dp.regressor_residual.register_forward_hook(lambda m, i, o: cap.__setitem__("raw_in", i[0].detach()))
    dp.register_forward_hook(lambda m, i, o: cap.__setitem__("depths", o[0].detach()))
    nd = dp.num_depth_candidates
    g = (torch.arange(64, device=DEV) + 0.5) / 64
    ys, xs = torch.meshgrid(g, g, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    n = 0
    with torch.no_grad():
        for batch in DataModule(cfg.dataset, cfg.data_loader, None).test_dataloader():
            batch = shim({k: ({kk: vv.to(DEV) if torch.is_tensor(vv) else vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
            ctx = batch["context"]
            encoder(ctx, 0, deterministic=False)
            near, far = float(ctx["near"][0, 0]), float(ctx["far"][0, 0])
            lo, hi = 1 / far, 1 / near
            disp = lo + torch.linspace(0, 1, nd, device=DEV) * (hi - lo)
            pos = lambda d: ((d - lo) / (hi - lo) * (nd - 1)).clamp(0, nd - 1)  # noqa: E731
            raw = cap["raw_in"][:, :nd].float()
            pdf = F.softmax(cap["logits"].float(), 1)
            depth = rearrange(cap["depths"], "b v (h w) s d -> (b v s d) h w", h=256, w=256)
            fine = pos(F.avg_pool2d((1 / depth)[:, None], 4)[:, 0])
            K, c2w = ctx["intrinsics"][0].float(), ctx["extrinsics"][0].float()
            res = {k: [] for k in ("inview", "covis", "raw_h1", "raw_h2", "raw_sep", "pdf_h1", "pdf_h2", "wta", "coarse", "fine")}
            for a, b in ((0, 1), (1, 0)):
                rays = pix @ torch.linalg.inv(K[a]).T
                w2c_b = torch.linalg.inv(c2w[b])

                def inside(dep):
                    pts = rays[:, None, :] * dep[..., None]
                    pts = pts @ c2w[a][:3, :3].T + c2w[a][:3, 3]
                    pc = pts @ w2c_b[:3, :3].T + w2c_b[:3, 3]
                    uv = pc @ K[b].T
                    uv = uv[..., :2] / uv[..., 2:3].clamp(min=1e-6)
                    return (pc[..., 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)

                valid = inside((1 / disp)[None].expand(64 * 64, nd))  # (P, D)
                rc = rearrange(raw[a], "d h w -> (h w) d")
                pc_ = rearrange(pdf[a], "d h w -> (h w) d")
                h1, h2, sep = peak_stats(rc, valid)
                p1, p2, _ = peak_stats(pc_, torch.ones_like(valid))
                res["inview"].append(valid.sum(1).reshape(64, 64))
                res["covis"].append(inside((1 / (lo + fine[a] / (nd - 1) * (hi - lo))).reshape(-1, 1))[:, 0].reshape(64, 64))
                for k, v in (("raw_h1", h1), ("raw_h2", h2), ("raw_sep", sep), ("pdf_h1", p1), ("pdf_h2", p2)):
                    res[k].append(v.reshape(64, 64))
                res["wta"].append(raw[a].argmax(0))
                res["coarse"].append(pos((pdf[a] * disp[:, None, None]).sum(0)))
                res["fine"].append(fine[a])
            arrs = {k: torch.stack(v).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
            arrs["feat"] = cap["feat"][0].float().cpu().numpy().astype(np.float16)
            np.savez_compressed(OUT / "internals" / f"{batch['scene'][0]}.npz", **arrs)
            n += 1
            if n in (1, 5) or n % 100 == 0:
                print(f"{n} scenes", flush=True)
    print(f"done: {n} scenes")


if __name__ == "__main__":
    main()
