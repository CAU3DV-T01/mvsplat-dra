"""Export MVSplat cost volumes of the viewer scenes for the interactive cost volume explorer.

For each scene in roma_scenes.json["selected"] and each context view (L, R), at the cost volume
resolution (64 x 64, 128 inverse-depth candidates from 1/far = 0.01 to 1/near = 1.0):
  raw   feature correlation before the cost-volume U-Net (pure matching evidence), normalized
        to [0, 255] per pixel (curve shape kept, absolute scale dropped)
  pdf   final depth distribution softmax(depth_head_lowres), divided by its per-pixel maximum
  pmax  per-pixel maximum of the final distribution (matching confidence), x 255
  wta   candidate index of the raw correlation maximum (winner takes all, no learning after
        the features)
  coarse  candidate position of the softmax-weighted average (what MVSplat uses), x 2
  fine    candidate position of the final refined disparity (area-averaged to 64 x 64), x 2
  inview  1 bit per pixel and candidate: does the candidate's 3D point project inside the other
          context image? Outside, MVSplat's warp samples zeros, so the raw curve is truncated by
          visibility, not by matching (packed with numpy.packbits along the candidate axis)
  covis   does the final depth's 3D point project inside the other context image (x 255)
Positions are on the candidate axis (0 = far, 127 = near). Data is written as one JavaScript
file per scene (costvolume/<scene>.js) so the page works when opened from disk.

Usage (from MVSplat/):  python ../analysis/costvolume_export.py STAGE2_DIR
"""

import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image

D2 = Path(sys.argv[1]).resolve()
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
OUT = D2 / "costvolume"
OUT.mkdir(exist_ok=True)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def jpeg(chw):
    buf = io.BytesIO()
    Image.fromarray(chw.transpose(1, 2, 0)).save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    scenes = json.load(open(D2 / "roma_scenes.json"))["selected"]
    official = json.load(open(REPO / "assets/evaluation_index_re10k.json"))
    index_path = OUT / "evaluation_index_costvolume.json"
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
    dp.depth_head_lowres.register_forward_hook(lambda m, i, o: cap.__setitem__("logits", o.detach()))
    dp.regressor_residual.register_forward_hook(lambda m, i, o: cap.__setitem__("raw_in", i[0].detach()))
    dp.register_forward_hook(lambda m, i, o: cap.__setitem__("depths", o[0].detach()))
    nd = dp.num_depth_candidates
    listing = []
    with torch.no_grad():
        for batch in DataModule(cfg.dataset, cfg.data_loader, None).test_dataloader():
            batch = shim({k: ({kk: vv.to(DEV) if torch.is_tensor(vv) else vv for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
            ctx = batch["context"]
            encoder(ctx, 0, deterministic=False)
            near, far = float(ctx["near"][0, 0]), float(ctx["far"][0, 0])
            lo, hi = 1 / far, 1 / near
            raw = cap["raw_in"][:, :nd].float()  # (v, D, 64, 64)
            pdf = F.softmax(cap["logits"].float(), 1)
            disp = (lo + torch.linspace(0, 1, nd, device=DEV) * (hi - lo))[None, :, None, None]
            pos = lambda d: ((d - lo) / (hi - lo) * (nd - 1)).clamp(0, nd - 1)  # noqa: E731  disparity -> candidate position
            coarse = pos((pdf * disp).sum(1))
            depth = rearrange(cap["depths"], "b v (h w) s d -> (b v s d) h w", h=256, w=256)
            fine = pos(F.avg_pool2d((1 / depth)[:, None], 4)[:, 0])
            rmin, rmax = raw.min(1, keepdim=True).values, raw.max(1, keepdim=True).values
            raw_n = ((raw - rmin) / (rmax - rmin).clamp(min=1e-6) * 255).round()
            pdf_n = (pdf / pdf.max(1, keepdim=True).values * 255).round()
            to_hwd = lambda t: t.permute(0, 2, 3, 1).cpu().numpy()  # noqa: E731  (v, y, x, D): a pixel's curve is contiguous
            K, c2w = ctx["intrinsics"][0].float(), ctx["extrinsics"][0].float()  # normalized intrinsics, camera to world
            g = (torch.arange(64, device=DEV) + 0.5) / 64
            ys, xs = torch.meshgrid(g, g, indexing="ij")
            pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
            depth_c = 1 / (lo + torch.linspace(0, 1, nd, device=DEV) * (hi - lo))  # candidate depths
            fine_depth64 = 1 / F.avg_pool2d((1 / depth)[:, None], 4)[:, 0]
            inview, covis = [], []
            for a, b in ((0, 1), (1, 0)):
                rays = pix @ torch.linalg.inv(K[a]).T  # (P, 3), z = 1
                w2c_b = torch.linalg.inv(c2w[b])
                def inside(dep):  # dep: (P, ...) depths along each ray
                    pts = rays[:, None, :] * dep[..., None]
                    pts = pts @ c2w[a][:3, :3].T + c2w[a][:3, 3]
                    pc = pts @ w2c_b[:3, :3].T + w2c_b[:3, 3]
                    uv = pc @ K[b].T
                    uv = uv[..., :2] / uv[..., 2:3].clamp(min=1e-6)
                    return (pc[..., 2] > 0) & (uv >= 0).all(-1) & (uv <= 1).all(-1)
                inview.append(inside(depth_c[None, :].expand(64 * 64, nd)).reshape(64, 64, nd))
                covis.append(inside(fine_depth64[a].reshape(-1, 1))[:, 0].reshape(64, 64))
            inview_bits = np.packbits(torch.stack(inview).cpu().numpy(), axis=-1)  # (v, 64, 64, nd / 8)
            scene = batch["scene"][0]
            ctx_img = (ctx["image"][0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            data = {
                "scene": scene, "nd": nd, "h": 64, "w": 64, "near": near, "far": far,
                "context_index": ctx["index"][0].tolist(),
                "img": [jpeg(ctx_img[0]), jpeg(ctx_img[1])],
                "raw": b64(to_hwd(raw_n)), "pdf": b64(to_hwd(pdf_n)),
                "pmax": b64((pdf.max(1).values * 255).round().cpu().numpy()),
                "wta": b64(raw.argmax(1).cpu().numpy()),
                "coarse": b64((coarse * 2).round().clamp(0, 255).cpu().numpy()),
                "fine": b64((fine * 2).round().clamp(0, 255).cpu().numpy()),
                "inview": b64(inview_bits), "covis": b64(torch.stack(covis).cpu().numpy().astype(np.uint8) * 255),
            }
            (OUT / f"{scene}.js").write_text("window.CV = window.CV || {}; window.CV[" + json.dumps(scene) + "] = " + json.dumps(data) + ";\n")
            listing.append(scene)
            if len(listing) in (1, 5) or len(listing) % 50 == 0:
                print(f"{len(listing)} scenes", flush=True)
    print(f"done: {len(listing)} scenes")


if __name__ == "__main__":
    main()
