"""Model pass for criteria calibration: per-target diagnostics and per-pixel alpha statistics.

Runs the released RE10K checkpoint on the complete RE10K test chunks (official evaluation
index), with the same precision setting as src/main.py, and writes:
  per_target.csv      one row per (scene, target) with metrics and diagnostics
  alpha_bins.json     per-pixel statistics grouped by accumulated opacity (alpha)
  maps/*.npz          full maps for targets with many low-alpha pixels plus a random sample

Usage (from MVSplat/):  python ../analysis/calib_model_pass.py OUT_DIR
"""

import csv
import datetime
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from einops import rearrange, repeat

OUT = Path(sys.argv[1]).resolve()
sys.path.insert(0, ".")
REPO = Path(".").resolve()

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.dataset.data_module import DataModule
    from src.evaluation.metrics import compute_psnr
    from src.global_cfg import set_cfg
    from src.model.decoder import get_decoder
    from src.model.decoder.cuda_splatting import render_cuda
    from src.model.encoder import get_encoder

import lpips  # noqa: E402
from skimage.metrics import structural_similarity  # noqa: E402

torch.set_float32_matmul_precision("high")  # same as src/main.py; changes metrics by ~0.01 dB otherwise
DEVICE = torch.device("cuda")
ALPHA_EDGES = [0.0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]
LUMA = torch.tensor([0.299, 0.587, 0.114], device=DEVICE)


def build_partial_root() -> str:
    """Symlink the fully written test chunks into a root the loader can use, with an index.json."""
    root = OUT / "re10k_partial"
    test = root / "test"
    test.mkdir(parents=True, exist_ok=True)
    index = {}
    today = datetime.date.today()
    for p in sorted((REPO / "datasets/re10k/test").glob("*.torch")):
        if datetime.date.fromtimestamp(p.stat().st_mtime) >= today:
            continue  # still being written by the stream extractor
        link = test / p.name
        if not link.exists():
            link.symlink_to(p.resolve())
        for ex in torch.load(p):
            index[ex["key"]] = p.name
    json.dump(index, open(test / "index.json", "w"))
    print(f"partial root: {len(set(index.values()))} chunks, {len(index)} scenes")
    return str(root)


def in_context_frusta(depth, t_ext, t_int, c_ext, c_int):
    """True where the target pixel's surface point projects inside at least one context image."""
    h, w = depth.shape
    ys, xs = torch.meshgrid((torch.arange(h, device=DEVICE) + 0.5) / h, (torch.arange(w, device=DEVICE) + 0.5) / w, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    pts = (pix @ torch.linalg.inv(t_int).T) * depth.reshape(-1, 1)
    pts = pts @ t_ext[:3, :3].T + t_ext[:3, 3]
    inside = torch.zeros(h * w, dtype=torch.bool, device=DEVICE)
    for e, k in zip(c_ext, c_int):
        w2c = torch.linalg.inv(e)
        pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ k.T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        inside |= (pc[:, 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
    return inside.reshape(h, w)


def color_corrected_psnr(gt, pred):
    """PSNR after fitting gt ~ a * pred + b per channel (removes a global exposure or colour shift)."""
    out = torch.empty_like(pred)
    for c in range(3):
        a = torch.stack([pred[c].flatten(), torch.ones_like(pred[c].flatten())], -1)
        coef = torch.linalg.lstsq(a, gt[c].flatten()[:, None]).solution
        out[c] = (a @ coef).reshape(pred[c].shape)
    return compute_psnr(gt[None], out[None]).item()


def main():
    root = build_partial_root()
    os.chdir(REPO)
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation", f"dataset.roots=[{root}]"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)

    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    state = torch.load("checkpoints/re10k.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    encoder, decoder = encoder.to(DEVICE).eval(), decoder.to(DEVICE).eval()
    shim = encoder.get_data_shim()
    lp_net = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEVICE)

    nb = len(ALPHA_EDGES) - 1
    acc = {k: torch.zeros(nb, dtype=torch.float64, device=DEVICE) for k in ("count", "abs_err", "signed_luma", "pred_luma", "gt_luma", "over1")}
    edges = torch.tensor(ALPHA_EDGES, device=DEVICE)
    rows, rng = [], random.Random(0)
    (OUT / "maps").mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for batch in DataModule(cfg.dataset, cfg.data_loader, None).test_dataloader():
            batch = shim({k: ({kk: vv.to(DEVICE) if torch.is_tensor(vv) else vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
            ctx, tgt = batch["context"], batch["target"]
            _, v, _, h, w = tgt["image"].shape
            gs = encoder(ctx, 0, deterministic=False)
            out = decoder.forward(gs, tgt["extrinsics"], tgt["intrinsics"], tgt["near"], tgt["far"], (h, w), depth_mode="depth")
            g = gs.means.shape[1]
            alpha = render_cuda(
                rearrange(tgt["extrinsics"], "b v i j -> (b v) i j"), rearrange(tgt["intrinsics"], "b v i j -> (b v) i j"),
                rearrange(tgt["near"], "b v -> (b v)"), rearrange(tgt["far"], "b v -> (b v)"), (h, w),
                torch.zeros((v, 3), device=DEVICE), repeat(gs.means, "b g xyz -> (b v) g xyz", v=v),
                repeat(gs.covariances, "b g i j -> (b v) g i j", v=v), torch.ones((v, g, 3, 1), device=DEVICE),
                repeat(gs.opacities, "b g -> (b v) g", v=v), use_sh=False,
            )[:, 0]
            depth = out.depth[0] / alpha.clamp(min=1e-3)
            pred, gt = out.color[0], tgt["image"][0]  # unclamped prediction, as in test_step
            psnr = compute_psnr(gt, pred)
            lp_map = lp_net(gt * 2 - 1, pred * 2 - 1)[:, 0]
            scene = batch["scene"][0]
            ctx_idx = ctx["index"][0].tolist()

            # Per-pixel statistics by alpha bin, over all targets.
            pc = pred.clamp(0, 1)
            err = (pc - gt).abs().mean(1)
            signed = torch.einsum("vchw,c->vhw", pc - gt, LUMA)
            b = (torch.bucketize(alpha.contiguous(), edges, right=True) - 1).clamp(0, nb - 1).flatten()
            for key, val in (("count", torch.ones_like(err)), ("abs_err", err), ("signed_luma", signed),
                             ("pred_luma", torch.einsum("vchw,c->vhw", pc, LUMA)), ("gt_luma", torch.einsum("vchw,c->vhw", gt, LUMA)),
                             ("over1", (pred > 1).any(1).float())):
                acc[key] += torch.bincount(b, weights=val.flatten().double(), minlength=nb)

            for i in range(v):
                g_np, p_np = gt[i].cpu().numpy(), pred[i].cpu().numpy()
                ssim_val, ssim_map = structural_similarity(g_np, p_np, win_size=11, gaussian_weights=True, channel_axis=0, data_range=1.0, full=True)
                covered = in_context_frusta(depth[i], tgt["extrinsics"][0, i], tgt["intrinsics"][0, i], ctx["extrinsics"][0], ctx["intrinsics"][0])
                low = alpha[i] < 0.5
                t_index = tgt["index"][0, i].item()
                row = {
                    "scene": scene, "target": t_index, "ctx_left": ctx_idx[0], "ctx_right": ctx_idx[1],
                    "gap": ctx_idx[1] - ctx_idx[0], "target_is_context": int(t_index in ctx_idx),
                    "psnr": round(psnr[i].item(), 4), "ssim": round(float(ssim_val), 4), "lpips": round(lp_map[i].mean().item(), 4),
                    "psnr_color_corrected": round(color_corrected_psnr(gt[i], pred[i]), 4),
                    "outside_frusta_frac": round(1 - covered.float().mean().item(), 4),
                    "err_share_outside_frusta": round((err[i] * ~covered).sum().item() / max(err[i].sum().item(), 1e-8), 4),
                    "alpha_mean": round(alpha[i].mean().item(), 4),
                    "alpha_lt_0.5_frac": round(low.float().mean().item(), 4),
                    "alpha_lt_0.9_frac": round((alpha[i] < 0.9).float().mean().item(), 4),
                    "depth_median": round(depth[i][~low].median().item() if (~low).any() else float("nan"), 4),
                    "depth_p05": round(depth[i][~low].quantile(0.05).item() if (~low).any() else float("nan"), 4),
                }
                rows.append(row)
                if row["alpha_lt_0.5_frac"] >= 0.02 or rng.random() < 0.03:
                    np.savez_compressed(
                        OUT / "maps" / f"{scene}_{t_index:04d}.npz",
                        context=(ctx["image"][0].cpu().numpy() * 255).astype(np.uint8),
                        gt=(g_np * 255).astype(np.uint8), pred=(p_np.clip(0, 1) * 255).astype(np.uint8),
                        err=err[i].cpu().numpy().astype(np.float16), ssim=ssim_map.mean(0).astype(np.float16),
                        lpips=lp_map[i].cpu().numpy().astype(np.float16), depth=depth[i].cpu().numpy().astype(np.float16),
                        alpha=alpha[i].cpu().numpy().astype(np.float16), covered=covered.cpu().numpy(),
                    )

    with open(OUT / "per_target.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    a = {k: v.cpu().tolist() for k, v in acc.items()}
    a["edges"] = ALPHA_EDGES
    json.dump(a, open(OUT / "alpha_bins.json", "w"), indent=1)
    print(f"targets: {len(rows)}, maps saved: {len(list((OUT / 'maps').glob('*.npz')))}")


if __name__ == "__main__":
    main()
