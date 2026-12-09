"""Stage 3 (lighting study), part 1: MVSplat internals per context view, and target renders.

For the scenes in roma_scenes.json (viewer scenes plus RoMa reference scenes) this records, per
context view:
  pdf_max, pdf_sigma, pdf_secondary   from the final depth distribution p = softmax(depth_head_lowres)
                                      (64 x 64). sigma = std of disparity under p; secondary = mass
                                      more than 4 bins (about 0.031 disparity) from the main peak.
  raw_peak_z, raw_second_ratio,       raw feature correlation before the cost-volume U-Net (pure
  raw_override                        matching evidence), without any softmax temperature:
                                      peak_z = (max - mean) / std over candidates; second_ratio =
                                      best local peak more than 4 bins from the top peak, as a fraction
                                      of the top peak above the curve minimum (near 1 = two equally good
                                      depths); override = |disparity of final pdf argmax - disparity of
                                      raw correlation argmax| (did the U-Net move the match?).
  refine_delta                        |fine disparity - upsampled coarse disparity| (256 x 256).
  depth, opacity                      final depth and Gaussian opacity (256 x 256).
  depth_inconsistency                 signed relative difference when this view's depth is projected
                                      into the other context view: (z_other - D_other) / D_other.
                                      Large positive = occluded there; large negative = this view's
                                      points float in front of what the other view sees.
and for each target: GT, prediction, |error| and spatial LPIPS maps. Same model and precision as
src/main.py.

Usage (from MVSplat/):  python ../analysis/stage3_internals.py OUT_DIR SCENES_JSON [--limit N]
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
ap.add_argument("out_dir")
ap.add_argument("scenes_json")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
sys.path.insert(0, ".")
REPO = Path(".").resolve()

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.global_cfg import set_cfg
    from src.model.decoder import get_decoder
    from src.model.encoder import get_encoder

import lpips  # noqa: E402

torch.set_float32_matmul_precision("high")  # same as src/main.py
DEV = torch.device("cuda")
WINDOW = 4  # bins around the main peak counted as "main mode"


def dist_stats(logits, disp):
    """std of disparity and mass outside the main peak, for p = softmax(logits) over D candidates."""
    p = F.softmax(logits, dim=1)  # (v, D, h, w)
    mean = (p * disp).sum(1, keepdim=True)
    sigma = ((p * (disp - mean) ** 2).sum(1)).sqrt()
    k = p.argmax(1, keepdim=True)
    idx = torch.arange(p.shape[1], device=p.device)[None, :, None, None]
    secondary = (p * ((idx - k).abs() > WINDOW)).sum(1)
    return p.max(1).values, sigma, secondary


def raw_stats(corr, disp):
    """Temperature-free statistics of the raw correlation curve over D candidates."""
    mean, std = corr.mean(1), corr.std(1).clamp(min=1e-6)
    top, k = corr.max(1)
    peak_z = (top - mean) / std
    idx = torch.arange(corr.shape[1], device=corr.device)[None, :, None, None]
    is_local_max = (corr >= F.max_pool1d(corr.permute(0, 2, 3, 1).reshape(-1, 1, corr.shape[1]), 3, 1, 1)
                    .reshape(corr.shape[0], corr.shape[2], corr.shape[3], corr.shape[1]).permute(0, 3, 1, 2))
    far_from_top = (idx - k[:, None]).abs() > WINDOW
    second = torch.where(is_local_max & far_from_top, corr, torch.full_like(corr, -float("inf"))).max(1).values
    cmin = corr.min(1).values
    ratio = ((second - cmin) / (top - cmin).clamp(min=1e-6)).clamp(0, 1)
    ratio = torch.where(torch.isfinite(second), ratio, torch.zeros_like(ratio))
    return peak_z, ratio, disp[0, :, 0, 0][k]


def depth_inconsistency(depth, K, c2w):
    """Signed relative depth disagreement of each view's points as seen by the other view."""
    v, h, w = depth.shape
    ys, xs = torch.meshgrid((torch.arange(h, device=DEV) + 0.5) / h, (torch.arange(w, device=DEV) + 0.5) / w, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    out = []
    for a, b in ((0, 1), (1, 0)):
        pts = (pix @ torch.linalg.inv(K[a]).T) * depth[a].reshape(-1, 1)
        pts = pts @ c2w[a][:3, :3].T + c2w[a][:3, 3]
        w2c = torch.linalg.inv(c2w[b])
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ K[b].T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        grid = (uv * 2 - 1).reshape(1, h, w, 2)
        d_other = F.grid_sample(depth[b][None, None], grid, mode="bilinear", align_corners=False)[0, 0].reshape(-1)
        rel = (pc[:, 2] - d_other) / d_other.clamp(min=1e-6)
        valid = (pc[:, 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
        out.append(torch.where(valid, rel, torch.full_like(rel, float("nan"))).reshape(h, w))
    return torch.stack(out)


def main():
    scenes = json.load(open(args.scenes_json))
    scenes = scenes["selected"] + scenes["reference"]
    if args.limit:
        scenes = scenes[: args.limit]
    official = json.load(open(REPO / "assets/evaluation_index_re10k.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "internals").mkdir(exist_ok=True)
    index_path = OUT / "evaluation_index_stage3.json"
    json.dump({s: official[s] for s in scenes}, open(index_path, "w"))

    os.chdir(REPO)
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                              f"dataset.roots=[{REPO / 'datasets/re10k'}]", f"dataset.view_sampler.index_path={index_path}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    state = torch.load("checkpoints/re10k.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    encoder, decoder = encoder.to(DEV).eval(), decoder.to(DEV).eval()
    shim = encoder.get_data_shim()
    lp_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV)

    cap = {}
    dp = encoder.depth_predictor
    dp.depth_head_lowres.register_forward_hook(lambda m, i, o: cap.__setitem__("logits", o.detach()))
    dp.regressor_residual.register_forward_hook(lambda m, i, o: cap.__setitem__("raw_in", i[0].detach()))
    dp.register_forward_hook(lambda m, i, o: cap.update(depths=o[0].detach(), densities=o[1].detach()))
    n_cand = dp.num_depth_candidates

    done = 0
    with torch.no_grad():
        for batch in DataModule(cfg.dataset, cfg.data_loader, None).test_dataloader():
            batch = shim({k: ({kk: vv.to(DEV) if torch.is_tensor(vv) else vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
            ctx, tgt = batch["context"], batch["target"]
            _, nv, _, h, w = tgt["image"].shape
            gs = encoder(ctx, 0, deterministic=False)
            out = decoder.forward(gs, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (h, w))
            pred, gt = out.color[0], tgt["image"][0]

            near, far = float(ctx["near"][0, 0]), float(ctx["far"][0, 0])
            disp = (1 / far + torch.linspace(0, 1, n_cand, device=DEV) * (1 / near - 1 / far))[None, :, None, None]
            pmax, sigma, second = dist_stats(cap["logits"], disp)
            raw_z, raw_ratio, raw_disp = raw_stats(cap["raw_in"][:, :n_cand], disp)
            final_disp = disp[0, :, 0, 0][F.softmax(cap["logits"], 1).argmax(1)]
            coarse = (F.softmax(cap["logits"], 1) * disp).sum(1, keepdim=True)
            coarse_full = F.interpolate(coarse, scale_factor=h // coarse.shape[-1], mode="bilinear", align_corners=True)[:, 0]
            depth = rearrange(cap["depths"], "b v (h w) s d -> (b v s d) h w", h=h, w=w)
            opacity = rearrange(cap["densities"], "b v (h w) s d -> (b v s d) h w", h=h, w=w)
            refine = (1 / depth - coarse_full).abs()
            K = ctx["intrinsics"][0]  # normalized: pixel grid and projections are in [0, 1]
            incons = depth_inconsistency(depth, K, ctx["extrinsics"][0])
            err = (pred.clamp(0, 1) - gt).abs().mean(1)
            lp = lp_net(gt * 2 - 1, pred * 2 - 1)[:, 0]

            f16 = lambda t: t.float().cpu().numpy().astype(np.float16)  # noqa: E731
            u8 = lambda t: (t.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)  # noqa: E731
            np.savez_compressed(
                OUT / "internals" / f"{batch['scene'][0]}.npz",
                context=u8(ctx["image"][0]), context_index=ctx["index"][0].cpu().numpy(),
                target_gt=u8(gt), target_pred=u8(pred), target_index=tgt["index"][0].cpu().numpy(),
                target_err=f16(err), target_lpips=f16(lp),
                pdf_max=f16(pmax), pdf_sigma=f16(sigma), pdf_secondary=f16(second),
                raw_peak_z=f16(raw_z), raw_second_ratio=f16(raw_ratio), raw_override=f16((final_disp - raw_disp).abs()),
                refine_delta=f16(refine), depth=f16(depth), opacity=f16(opacity), depth_inconsistency=f16(incons),
                ctx_K=K.cpu().numpy(), ctx_c2w=ctx["extrinsics"][0].cpu().numpy(),
                tgt_K=tgt["intrinsics"][0].cpu().numpy(), tgt_c2w=tgt["extrinsics"][0].cpu().numpy(),
            )
            done += 1
            if done in (1, 5) or done % 100 == 0:
                print(f"{done} scenes", flush=True)
    print(f"done: {done} scenes; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
