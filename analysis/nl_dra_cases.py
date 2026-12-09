"""The team's representative failure cases (mvsplat_viewer g0_reference / g5_diagnostic, nl_dra.CASES): per-target PSNR and
LPIPS of MVSplat, the angular rule and every given DRA run, and one qualitative panel per case.

Panel columns: context 1, context 2, GT, MVSplat, ULR, each run, |error| of MVSplat and of the last run (x4, clipped),
and the error change map |e_MVSplat| - |e_last run| (green: the last run is closer to GT, purple: farther).
A run that saw the scene in training is marked '(seen)'.

Usage (from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_dra_cases.py OUT_DIR RUN [RUN ...] [--root ../datasets/re10k_cases/test] [--cases key:target ...]
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch

import nl_dra as D
from nl_common import DEV, PROJ, blend_buffers, load_model, psnr_t, reweight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("runs", nargs="+")
ap.add_argument("--root", default=str(PROJ / "datasets/re10k_cases/test"))
ap.add_argument("--cases", nargs="*", default=list(D.CASES))
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)

import lpips  # noqa: E402
lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
encoder, _ = load_model()
nets = [(Path(r).name, *D.load_net(r)) for r in a.runs]
cases = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cases]
data = {k: (ctx, tgt, e) for k, ctx, tgt, e in D.heldout_iter(encoder, 0, keys={k for k, _ in cases}, root=a.root, any_parity=True)}

im = lambda x: x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # noqa: E731
rows, panels = [], []
ZOOM = 64


def zoom(key, t, gt, outs, nlc, eb, el):
    """12/9 qualitative crop, fixed rule: the ZOOM x ZOOM window (stride 8) whose covered non-Lambertian pixels lose the
    most |error| from MVSplat to the last run (window score = mean error reduction over all its pixels, counting only
    covered NL pixels). Writes zoom_<case>.png: GT with the window, then the crops of GT, MVSplat, ULR and every run."""
    import matplotlib.patches as mpatches
    red = ((eb - el) * nlc.float())[None, None]
    sc = torch.nn.functional.avg_pool2d(red, ZOOM, 8)[0, 0]
    iy, ix = divmod(int(sc.argmax()), sc.shape[1])
    y0, x0 = iy * 8, ix * 8
    names = list(outs)
    fig, axs = plt.subplots(1, len(names) + 2, figsize=(2.3 * (len(names) + 2), 2.6))
    axs[0].imshow(im(gt))
    axs[0].add_patch(mpatches.Rectangle((x0, y0), ZOOM, ZOOM, fill=False, ec="yellow", lw=1.5))
    axs[0].set_title(f"{key[:8]}:{t} GT", fontsize=7)
    crop = lambda x: im(x[:, y0:y0 + ZOOM, x0:x0 + ZOOM])  # noqa: E731
    axs[1].imshow(crop(gt))
    axs[1].set_title("GT (crop)", fontsize=7)
    for ax, n in zip(axs[2:], names):
        e = ((outs[n].clamp(0, 1) - gt) ** 2).mean(0)[y0:y0 + ZOOM, x0:x0 + ZOOM].mean()
        ax.imshow(crop(outs[n]))
        ax.set_title(f"{n} | crop {float(-10 * torch.log10(e.clamp(min=1e-10))):.2f} dB", fontsize=7)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out / f"zoom_{key}_{t}.png", dpi=150)
    plt.close(fig)
with torch.no_grad():
    for key, t in cases:
        if key not in data:
            print("missing", key)
            continue
        ctx, tgt, e = data[key]
        v = [int(q) for q in e["target"]].index(t)
        b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt)
        outs = {"MVSplat": b["base"][v], "ULR": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])[v]}
        seen = {}
        for name, net, ck in nets:
            x, cands, oks, _ = D.gbuffer(b, ctx, tgt, ck["feats"])
            seen[name] = " (seen)" if key in set(ck.get("train_keys", [])) else ""
            outs[name] = D.compose(net(x), b, cands, oks)[0][v]
        gt = tgt["image"][0][v]
        # 12/9: NL region of the target (Marigold residual >= 0.1, not bright) restricted to covered pixels (A >= 0.95)
        nlc = torch.from_numpy(D.scene_regions(key, tgt["image"][0])[0][v]["nlnew"]).to(gt.device) & (b["A"][v, 0] >= 0.95)
        row = {"case": f"{key}:{t}"}
        for n, img in outs.items():
            row[f"psnr_{n}"] = round(psnr_t(gt[None], img[None]).item(), 3)
            row[f"lpips_{n}"] = round(lp(img[None].clamp(0, 1) * 2 - 1, gt[None] * 2 - 1).item(), 4)
            se = ((img.clamp(0, 1) - gt) ** 2).mean(0)[nlc]
            row[f"nlcov_{n}"] = round(float(-10 * torch.log10(se.mean().clamp(min=1e-10))), 3) if nlc.sum() >= 300 else float("nan")
        rows.append(row)
        print(row, flush=True)
        names = list(outs)
        eb = (outs["MVSplat"].clamp(0, 1) - gt).abs().mean(0)
        el = (outs[names[-1]].clamp(0, 1) - gt).abs().mean(0)
        cols = [("context 1", im(ctx["image"][0][0])), ("context 2", im(ctx["image"][0][1])), ("target (GT)", im(gt))]
        cols += [(f"{n}{seen.get(n, '')}\n{row[f'psnr_{n}']:.2f} dB / {row[f'lpips_{n}']:.3f}", im(img)) for n, img in outs.items()]
        cols += [("|err| MVSplat x4", (eb * 4).clamp(0, 1).cpu().numpy()), (f"|err| {names[-1]} x4", (el * 4).clamp(0, 1).cpu().numpy()),
                 ("err change (green = closer)", (eb - el).cpu().numpy())]
        panels.append((f"{key[:8]}:{t}", cols))
        zoom(key, t, gt, outs, nlc, eb, el)

        fig, axs = plt.subplots(1, len(cols), figsize=(2.2 * len(cols), 2.6))
        for ax, (title, arr) in zip(axs, cols):
            if title.startswith("err change"):
                ax.imshow(arr, cmap="PiYG", vmin=-0.15, vmax=0.15)
            else:
                ax.imshow(arr, cmap="magma" if arr.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_title(title, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
        axs[0].set_ylabel(f"{key[:8]}:{t}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"case_{key}_{t}.png", dpi=150)
        plt.close(fig)

with open(out / "cases.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
names = [k[5:] for k in rows[0] if k.startswith("psnr_")]
lines = [f"{len(rows)} cases; mean PSNR / LPIPS"] + [f"  {n:28s} {np.mean([r['psnr_' + n] for r in rows]):.3f} / {np.mean([r['lpips_' + n] for r in rows]):.4f}" for n in names]
lines += [f"  {n:28s} PSNR above MVSplat in {sum(r['psnr_' + n] > r['psnr_MVSplat'] for r in rows)} of {len(rows)} cases" for n in names[1:]]
nl_rows = [r for r in rows if not np.isnan(r["nlcov_MVSplat"])]
lines += [f"covered NL region (Marigold, A >= 0.95), {len(nl_rows)} cases: mean PSNR difference to MVSplat"]
lines += [f"  {n:28s} {np.mean([r['nlcov_' + n] - r['nlcov_MVSplat'] for r in nl_rows]):+.3f} dB, above MVSplat in "
          f"{sum(r['nlcov_' + n] > r['nlcov_MVSplat'] for r in nl_rows)}" for n in names[1:]]
print("\n".join(lines))
(out / "cases_summary.txt").write_text("\n".join(lines) + "\n")
