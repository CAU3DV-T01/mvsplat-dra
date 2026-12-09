"""Calibrate what a context frame gap means physically (no model needed).

For every RE10K evaluation pair in the complete test chunks, and for training pairs
sampled the way the training sampler does at gaps 25 and 45, compute:
  gap (frames), dt (seconds), rotation between the context cameras (degrees),
  camera translation (scene units), and image overlap measured exactly like
  src/evaluation/evaluation_index_generator.py (min of the two directions).

Usage (from MVSplat/):  python ../analysis/calib_pairs.py OUT_DIR
"""

import csv
import datetime
import json
import sys
from pathlib import Path

import torch
from einops import rearrange, repeat

sys.path.insert(0, ".")
from src.geometry.epipolar_lines import project_rays  # noqa: E402
from src.geometry.projection import get_world_rays, sample_image_grid  # noqa: E402

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda")
GRID = (180, 320)  # image_shape the evaluation index generator ran with
TODAY = datetime.date.today()


def complete_chunks(folder: Path) -> list[Path]:
    """bsdtar restores the archive mtime once a file is fully written; today's mtime means partial."""
    return sorted(p for p in folder.glob("*.torch") if datetime.date.fromtimestamp(p.stat().st_mtime) < TODAY)


def convert_poses(cameras):
    """Same as DatasetRE10k.convert_poses: normalized K and camera-to-world extrinsics."""
    b = cameras.shape[0]
    k = repeat(torch.eye(3), "h w -> b h w", b=b).clone()
    k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2] = cameras[:, :4].T
    w2c = repeat(torch.eye(4), "h w -> b h w", b=b).clone()
    w2c[:, :3] = rearrange(cameras[:, 6:], "b (h w) -> b h w", h=3, w=4)
    return w2c.inverse(), k


def rotation_deg(c2w_a, c2w_b):
    r = c2w_a[:3, :3].T @ c2w_b[:3, :3]
    return torch.rad2deg(torch.arccos(((torch.trace(r) - 1) / 2).clamp(-1, 1))).item()


XY, _ = sample_image_grid(GRID, DEVICE)
XY = rearrange(XY, "h w xy -> (h w) xy")


def overlap(ext, k, i, j):
    """min(overlap_a, overlap_b) as in the evaluation index generator."""
    oi, di = get_world_rays(XY, ext[i], k[i])
    oj, dj = get_world_rays(XY, ext[j], k[j])
    onto_j = project_rays(oi, di, ext[j], k[j])["overlaps_image"].float().mean()
    onto_i = project_rays(oj, dj, ext[i], k[i])["overlaps_image"].float().mean()
    return min(onto_i.item(), onto_j.item())


def pair_row(example, ext, k, left, right, **extra):
    ts = example["timestamps"].double() / 1e6
    return {
        "scene": example["key"],
        "left": left,
        "right": right,
        "gap": right - left,
        "dt_s": round((ts[right] - ts[left]).item(), 3),
        "rotation_deg": round(rotation_deg(ext[left], ext[right]), 3),
        "translation": round((ext[left][:3, 3] - ext[right][:3, 3]).norm().item(), 5),
        "overlap": round(overlap(ext, k, left, right), 4),
        **extra,
    }


def write(rows, name):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT / name}")


if __name__ == "__main__":
    index = json.load(open("assets/evaluation_index_re10k.json"))

    # Test: the official evaluation pairs present in complete chunks.
    chunks = complete_chunks(Path("datasets/re10k/test")) + sorted(Path("datasets/re10k_subset/test").glob("*.torch"))
    test_rows, seen = [], set()
    for path in chunks:
        for ex in torch.load(path):
            entry = index.get(ex["key"])
            if entry is None or ex["key"] in seen:
                continue
            seen.add(ex["key"])
            ext, k = (t.to(DEVICE) for t in convert_poses(ex["cameras"]))
            left, right = entry["context"]
            test_rows.append(pair_row(ex, ext, k, left, right, source="test_index", chunk=path.name))
    write(test_rows, "pairs_test.csv")

    # Train: pairs drawn like ViewSamplerBounded at the start (gap 25) and end (gap 45) of warm up.
    gen = torch.Generator().manual_seed(0)
    train_rows = []
    for path in sorted(Path("datasets/re10k_subset/train").glob("*.torch")):
        for ex in torch.load(path):
            n = ex["cameras"].shape[0]
            ext, k = (t.to(DEVICE) for t in convert_poses(ex["cameras"]))
            for gap in (25, 45):
                if n - 1 < gap:
                    continue
                for left in torch.randint(n - gap, (5,), generator=gen).tolist():
                    train_rows.append(pair_row(ex, ext, k, left, left + gap, source=f"train_gap{gap}", chunk=path.name))
    write(train_rows, "pairs_train.csv")
