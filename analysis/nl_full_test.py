"""Full benchmark (official index; RE10K 6,474 scenes, or ACID with --dataset acid and its own checkpoint) for the
view-dependent blending variants on the frozen model.

Same data path as the released test (dataset conversion, crop shim, patch shim) and the repository's own metric
functions, so the 'base' column must reproduce the paper numbers (PSNR 26.39, SSIM 0.869, LPIPS 0.128).

Variants: base, ulr (angular weights, no parameters), ulr_gain (angular weights after exposure interpolation),
head (the learned blending head, if --head is given).
Output: OUT_DIR/full_test.csv (one row per scene: mean over its targets) and a printed summary.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_full_test.py OUT_DIR [--head HEAD_DIR] [--limit N]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--head", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--dataset", default="re10k", choices=["re10k", "acid"])
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)

from nl_common import DEV, REPO, blend_buffers, reweight, ulr_gain  # noqa: E402

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.dataset import get_dataset
    from src.dataset.shims.crop_shim import apply_crop_shim
    from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
    from src.global_cfg import set_cfg
    from src.model.encoder import get_encoder


def main():
    D = args.dataset
    index = json.load(open(REPO / f"assets/evaluation_index_{D}.json"))
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=[f"+experiment={D}", "mode=test", "dataset/view_sampler=evaluation",
                                              f"dataset.roots=[{REPO / 'datasets' / D}]",
                                              f"dataset.view_sampler.index_path={REPO / f'assets/evaluation_index_{D}.json'}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    ds = get_dataset(cfg.dataset, "test", None)
    encoder, _ = get_encoder(cfg.model.encoder)
    state = torch.load(REPO / f"checkpoints/{D}.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    encoder = encoder.to(DEV).eval()
    shim = encoder.get_data_shim()
    head = None
    if args.head:
        sys.argv = [sys.argv[0], "eval", args.head]  # the head module parses its own arguments on import
        import nl_loop3_blend_head as H
        ck = torch.load(Path(args.head) / "head.pt", map_location="cpu")
        head = H.BlendHead(residual=ck["residual"]).to(DEV).eval()
        head.load_state_dict(ck["state"])

    chunks = sorted((REPO / "datasets" / D / "test").glob("*.torch"))
    fh = open(OUT / "full_test.csv", "w", newline="")
    w, n, t0 = None, 0, time.time()
    with torch.no_grad():
        for chunk in chunks:
            for ex in torch.load(chunk):
                entry = index.get(ex["key"])
                if entry is None:
                    continue
                ext, K = ds.convert_poses(ex["cameras"])
                ci, ti = torch.tensor(entry["context"]), torch.tensor(entry["target"])
                views = lambda idx: {"extrinsics": ext[idx], "intrinsics": K[idx], "image": ds.convert_images([ex["images"][i] for i in idx.tolist()]),  # noqa: E731
                                     "near": ds.get_bound("near", len(idx)), "far": ds.get_bound("far", len(idx)), "index": idx}
                example = apply_crop_shim({"context": views(ci), "target": views(ti), "scene": ex["key"]}, (256, 256))
                batch = default_collate([example])
                batch = shim({k: ({kk: vv.to(DEV) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
                ctx, tgt = batch["context"], batch["target"]
                b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
                gt = tgt["image"][0]
                variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]), "ulr_gain": ulr_gain(b)}
                if head is not None:
                    variants["head"] = H.apply_head(head, b)[0]
                row = {"scene": ex["key"], "n_targets": gt.shape[0], "w_pos_offcentre": float((b["w_pos"] - 0.5).abs().mean())}
                for name, img in variants.items():
                    row[f"psnr_{name}"] = float(compute_psnr(gt, img).mean())
                    row[f"ssim_{name}"] = float(compute_ssim(gt, img).mean())
                    row[f"lpips_{name}"] = float(compute_lpips(gt, img).mean())
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                n += 1
                if n in (1, 20) or n % 500 == 0:
                    fh.flush()
                    print(f"{n} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
    fh.close()
    rows = list(csv.DictReader(open(OUT / "full_test.csv")))
    rng = np.random.default_rng(0)
    names = [k[5:] for k in rows[0] if k.startswith("psnr_")]
    lines = [f"{len(rows)} scenes in {(time.time() - t0) / 60:.1f} min"]
    for name in names:
        s = f"  {name:5s}"
        for m in ("psnr", "ssim", "lpips"):
            a = np.array([float(r[f"{m}_{name}"]) for r in rows])
            a0 = np.array([float(r[f"{m}_base"]) for r in rows])
            d = a - a0
            bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            s += f" | {m} {a.mean():.4f} ({d.mean():+.4f}, {np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f})"
        p, p0 = np.array([float(r[f"psnr_{name}"]) for r in rows]), np.array([float(r["psnr_base"]) for r in rows])
        s += f" | scenes with higher PSNR {100 * np.mean(p > p0 + 1e-9):.0f} %"
        lines.append(s)
    print("\n".join(lines))
    (OUT / "full_test_summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
