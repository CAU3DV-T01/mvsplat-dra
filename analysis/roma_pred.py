"""RoMa on MVSplat predictions (runs in the `roma` environment; reads stage 2 maps).

For each selected target:
  1. prediction <-> GT: dense displacement (pixels, 256 x 256) from each prediction pixel to the
     matching GT pixel, with RoMa certainty. Displacement measures geometric misalignment of the
     rendered content; low certainty marks content RoMa cannot match at all (blur, garbage).
  2. prediction -> context L and R: coverage of the prediction, computed like the GT coverage in
     roma_checks.py (max certainty over the two contexts).
  3. coverage drop: pixels matched with certainty > 0.5 in the GT but not in the prediction.
Matching the prediction against the contexts cannot reveal depth errors by itself: MVSplat places
each Gaussian on a context pixel ray, so a wrongly placed point still renders on the epipolar
line of its context pixel. Depth errors show up in the prediction <-> GT displacement instead.

Usage (from MVSplat/):  python ../analysis/roma_pred.py STAGE2_DIR [--keys KEY ...] [--figure NAME]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from romatch import roma_outdoor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("stage2_dir")
ap.add_argument("--keys", nargs="*", default=None, help="scene_target keys (prefix of scene allowed: a9b3ff60_0068)")
ap.add_argument("--figure", default="")
args = ap.parse_args()
D = Path(args.stage2_dir)
OUT = D / "roma_pred"
OUT.mkdir(exist_ok=True)
dev = torch.device("cuda")
torch.manual_seed(0)
model = roma_outdoor(device=dev, use_custom_corr=False)
S = 256

all_keys = [f"{r['scene']}_{int(r['target']):04d}" for r in csv.DictReader(open(D / "selection.csv"))]
group = {f"{r['scene']}_{int(r['target']):04d}": r["group"] for r in csv.DictReader(open(D / "selection.csv"))}
if args.keys:
    keys = [next(k for k in all_keys if k.split("_")[0].startswith(q.split("_")[0]) and k.endswith(q.split("_")[1])) for q in args.keys]
else:
    keys = list(dict.fromkeys(all_keys))


def pil(chw):
    return Image.fromarray(np.ascontiguousarray(chw.transpose(1, 2, 0)))


def down(x):
    return F.interpolate(x[None, None].float(), size=(S, S), mode="area")[0, 0]


rows, maps = [], {}
for key in keys:
    z = np.load(D / "maps" / f"{key}.npz")
    gt, pred, ctx = pil(z["gt"]), pil(z["pred"]), [pil(c) for c in z["context"]]
    with torch.no_grad():
        warp, cert = model.match(pred, gt, device=dev)
        warp, cert = warp[0], cert[0]
        W = cert.shape[1] // 2
        c_pg = cert[:, :W]
        disp = (warp[:, :W, 2:] - warp[:, :W, :2]) * (S / 2)  # normalized [-1, 1] -> 256-pixel units
        disp_mag = down(disp.norm(dim=-1))
        c_pg = down(c_pg)
        cov_pred = None
        for c in ctx:
            _, cc = model.match(pred, c, device=dev)
            cc = down(cc[0][:, : cc.shape[-1] // 2])
            cov_pred = cc if cov_pred is None else torch.maximum(cov_pred, cc)
    cov_gt = torch.tensor(np.load(D / "roma_maps_outdoor" / f"{key}_coverage.npy").astype(np.float32), device=dev)
    conf = c_pg > 0.5
    drop = (cov_gt > 0.5) & (cov_pred <= 0.5)
    d = disp_mag[conf]
    rows.append({
        "key": key, "group": group[key],
        "pred_gt_confident_frac": round(conf.float().mean().item(), 4),
        "disp_median_px": round(d.median().item(), 3) if len(d) else float("nan"),
        "disp_frac_gt2px": round((d > 2).float().mean().item(), 4) if len(d) else float("nan"),
        "coverage_gt@0.5": round((cov_gt > 0.5).float().mean().item(), 4),
        "coverage_pred@0.5": round((cov_pred > 0.5).float().mean().item(), 4),
        "coverage_drop_frac": round(drop.float().mean().item(), 4),
    })
    maps[key] = {"gt": np.asarray(gt), "pred": np.asarray(pred), "err": z["err"].astype(float),
                 "c_pg": c_pg.cpu().numpy(), "disp": np.where(conf.cpu().numpy(), disp_mag.cpu().numpy(), np.nan),
                 "cov_gt": cov_gt.cpu().numpy(), "cov_pred": cov_pred.cpu().numpy(), "drop": drop.cpu().numpy()}
    np.savez_compressed(OUT / f"{key}.npz", **{k: (v.astype(np.float16) if v.dtype.kind == "f" else v) for k, v in maps[key].items() if k not in ("gt", "pred", "err")})
    print(rows[-1], flush=True)

name = "roma_pred_summary.csv" if not args.keys else "roma_pred_summary_examples.csv"
with open(OUT / name, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

if args.figure:
    cols = [("gt", "GT", None), ("pred", "prediction", None), ("err", "|error| 0–0.5", (0, 0.5)),
            ("c_pg", "RoMa certainty pred↔GT", (0, 1)), ("disp", "displacement pred→GT (px, 0–8)", (0, 8)),
            ("cov_gt", "GT coverage", (0, 1)), ("cov_pred", "prediction coverage", (0, 1)), ("drop", "matched in GT, lost in prediction", (0, 1))]
    fig, axes = plt.subplots(len(keys), len(cols), figsize=(2.3 * len(cols), 2.5 * len(keys)))
    cmap = matplotlib.colormaps["magma"].copy()
    cmap.set_bad("#b8b7b2")  # grey = RoMa not confident (displacement undefined)
    for ax_row, key, r in zip(np.atleast_2d(axes), keys, rows):
        for ax, (k, title, lim) in zip(ax_row, cols):
            m = maps[key][k]
            ax.imshow(m) if lim is None else ax.imshow(m, cmap=cmap, vmin=lim[0], vmax=lim[1])
            ax.set_title(title, fontsize=8)
            ax.axis("off")
        ax_row[0].text(-0.06, 0.5, f"{key[:8]} t{int(key[-4:])}\n{r['group']}\nmedian disp {r['disp_median_px']} px\ncoverage drop {r['coverage_drop_frac'] * 100:.0f}%",
                       transform=ax_row[0].transAxes, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"{args.figure}.png", dpi=75)
    print("figure:", OUT / f"{args.figure}.png")
