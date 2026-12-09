"""Is a failure case really a non-Lambertian failure? (12/9) Per target of the frozen MVSplat render:

  loss_X      dB the image PSNR would rise if the pixels of region X had the mean squared error of the rest region
              (X = nlnew: Marigold IID Lighting residual >= 0.1 outside saturated light; lum: saturated light (Y >= 0.92),
              band: 8 px ring around lum ("next to a light source"); hole: A < 0.5, frozen render (almost) empty)
  rough_nl    roughness of the rendered depth in nlnew relative to rest, mean |grad log depth| ratio (a collapsed,
              scattered geometry is rough)
  edge_enr    error enrichment on GT edges (top 10 % luminance gradient): misalignment of geometry anywhere
Each value is followed by its percentile among held-out targets (--ref scenes x 3 targets). Writes a table and panels.

Usage (from MVSplat/, PYTHONPATH=../analysis): python ../analysis/nl_case_diag.py OUT_DIR [--ref 100] [--cases key:t ...]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch
from scipy.ndimage import binary_dilation, sobel

import nl_dra as D
from nl_common import PROJ, blend_buffers, load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXTRA = ("0190fe72a727c853:74", "44be029ec85609c5:74", "a9aa153e56d42a24:158", "d8107498918cb3ee:146")
ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--ref", type=int, default=100)
ap.add_argument("--cases", nargs="*", default=list(D.CASES) + list(EXTRA))
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
enc, _ = load_model()
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)[:, None, None]


def stats(gt, base, A, depth, reg):
    se = ((base - gt) ** 2).mean(0)
    lum = reg["lum"]
    band = binary_dilation(lum, iterations=8) & ~lum
    hole = A < 0.5
    rest = reg["rest"] & ~band & ~hole
    r_mse = se[rest].mean() if rest.sum() > 500 else se.mean()
    psnr = lambda s: -10 * np.log10(max(s, 1e-10))  # noqa: E731
    s = {"psnr": psnr(se.mean())}
    for name, m in (("nlnew", reg["nlnew"] & ~hole), ("lum", lum & ~hole), ("band", band & ~reg["nlnew"] & ~hole), ("hole", hole)):
        cf = se.copy()
        cf[m] = r_mse
        s[f"area_{name}"] = float(m.mean())
        s[f"loss_{name}"] = psnr(cf.mean()) - s["psnr"]
    ld = np.log(np.clip(depth, 1e-3, None))
    gr = np.hypot(sobel(ld, 0), sobel(ld, 1))
    nl = reg["nlnew"] & ~hole
    s["rough_nl"] = float(gr[nl].mean() / max(gr[rest].mean(), 1e-6)) if nl.sum() > 300 and rest.sum() > 500 else np.nan
    y = (gt * LUMA).sum(0)
    g = np.hypot(sobel(y, 0), sobel(y, 1))
    edge = g >= np.quantile(g, 0.9)
    s["edge_enr"] = float((se[edge].sum() / se.sum()) / edge.mean())
    return s


def targets(it, pick=None):
    with torch.no_grad():
        for key, ctx, tgt, e in it:
            b = blend_buffers(enc(ctx, 0, deterministic=False), ctx, tgt)
            gt = tgt["image"][0]
            regions, _ = D.scene_regions(key, gt)
            vs = range(gt.shape[0]) if pick is None else [[int(q) for q in e["target"]].index(pick[key])]
            for v in vs:
                yield key, int(e["target"][v]), ctx, gt[v].cpu().numpy(), b["base"][v].clamp(0, 1).cpu().numpy(), \
                    b["A"][v, 0].cpu().numpy(), b["depth"][v, 0].cpu().numpy(), regions[v]


ref = [stats(gt, base, A, dep, reg) for _, _, _, gt, base, A, dep, reg in targets(D.heldout_iter(enc, a.ref))]
keys = [k for k in ref[0]]
pct = lambda k, x: float(np.mean([r[k] <= x for r in ref if not np.isnan(r[k])]) * 100) if not np.isnan(x) else np.nan  # noqa: E731
pick = {c.split(":")[0]: int(c.split(":")[1]) for c in a.cases}
rows = []
for key, t, ctx, gt, base, A, dep, reg in targets(D.heldout_iter(enc, 0, keys=set(pick), root=str(PROJ / "datasets/re10k_cases/test"), any_parity=True), pick):
    s = stats(gt, base, A, dep, reg)
    rows.append({"case": f"{key}:{t}", **{k: round(v, 3) for k, v in s.items()}, **{f"pct_{k}": round(pct(k, v), 0) for k, v in s.items() if not k.startswith("area")}})
    fig, axs = plt.subplots(1, 7, figsize=(17, 2.8))
    ov = gt.transpose(1, 2, 0).copy()
    ov[reg["nlnew"]] = 0.5 * ov[reg["nlnew"]] + 0.5 * np.array([0.0, 1.0, 0.0])
    ov[reg["lum"]] = 0.5 * ov[reg["lum"]] + 0.5 * np.array([1.0, 1.0, 0.0])
    err = (np.abs(base - gt).mean(0) * 4).clip(0, 1)
    panels = [("context 1", ctx["image"][0][0].permute(1, 2, 0).cpu().numpy()), ("context 2", ctx["image"][0][1].permute(1, 2, 0).cpu().numpy()),
              ("target GT", gt.transpose(1, 2, 0)), (f"MVSplat {s['psnr']:.2f} dB", base.transpose(1, 2, 0)), ("|err| x4", err),
              ("GT + Marigold NL (green), light (yellow)", ov), ("rendered depth (log)", np.log(np.clip(dep, 1e-3, None)))]
    for ax, (ti, arr) in zip(axs, panels):
        ax.imshow(np.clip(arr, 0, 1) if arr.ndim == 3 else arr, cmap="magma" if ti.startswith("|err") else ("viridis" if arr.ndim == 2 else None))
        ax.set_title(ti, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{key}:{t}  loss nl {s['loss_nlnew']:.2f} dB (p{pct('loss_nlnew', s['loss_nlnew']):.0f}), light {s['loss_lum']:.2f}, "
                 f"band {s['loss_band']:.2f}, hole {s['loss_hole']:.2f}, depth roughness nl/rest {s['rough_nl']:.2f}, edge enrichment {s['edge_enr']:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"diag_{key}_{t}.png", dpi=130)
    plt.close(fig)

with open(out / "case_diag.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
cols = ["psnr", "area_nlnew", "loss_nlnew", "pct_loss_nlnew", "area_lum", "loss_lum", "loss_band", "pct_loss_band", "loss_hole", "rough_nl", "pct_rough_nl", "edge_enr", "pct_edge_enr"]
lines = ["case".ljust(22) + " ".join(c[:11].rjust(11) for c in cols)]
lines += [r["case"].ljust(22) + " ".join(f"{r[c]:11.3f}" if isinstance(r[c], float) else f"{r[c]:>11}" for c in cols) for r in rows]
lines.append("ref median".ljust(22) + " ".join(f"{np.nanmedian([x[c] for x in ref]):11.3f}" if c in ref[0] else " " * 11 for c in cols))
print("\n".join(lines))
(out / "case_diag.txt").write_text("\n".join(lines) + "\n")
