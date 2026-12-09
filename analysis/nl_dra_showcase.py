"""12/9 showcase figure: targets where frozen MVSplat breaks on non-Lambertian content (reflection, transmission, light
sources) and DRA repairs it, with boxes on the regions of largest improvement.

Box rule (fixed, no hand placement): on the covered non-Lambertian mask (Marigold nlnew or bright light-source pixels,
restricted to A >= 0.95 so hole filling never counts) take the per-pixel |error| reduction from MVSplat to DRA; the box is
the BOX x BOX window (stride 4) with the largest mean reduction; a second box is the best window that does not overlap
the first, kept only if its score is at least half of the first.

Modes
  sheet: candidate contact sheets (8 rows a page) with the NL mask and the error-change map, to check by eye that the
         repaired region really is reflective / transmissive / emissive.
  final: one figure per chosen target and a montage (columns MVSplat | DRA (ours) | GT with the boxes, then the crops),
         plus the plain PNGs (full images x2, crops x4) for slides, and showcase.csv.

Usage (from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_dra_showcase.py OUT_DIR RUN --mode sheet --cases key:target ...
  python ../analysis/nl_dra_showcase.py OUT_DIR RUN --mode final --cases key:target ...
Targets of the team's cases (nl_dra.CASES) load from --case_root, all others from the held-out split.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

import nl_dra as D
from nl_common import DEV, PROJ, load_model, psnr_t

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("run")
ap.add_argument("--mode", choices=["sheet", "final", "scan"], default="sheet")
ap.add_argument("--cases", nargs="+", default=[])
ap.add_argument("--case_root", default=str(PROJ / "datasets/re10k_cases/test"))
ap.add_argument("--box", type=int, default=64)
# zone 'light' (12/9 follow-up): the surroundings of light sources and highlights, whatever the material: pixels with
# luminance >= lum_thr (components of >= 50 px), dilated by dil px, restricted to covered pixels (A >= 0.95)
ap.add_argument("--zone", choices=["nl", "light", "all"], default="nl")
# --sign -1 (failure figures): boxes on the largest error INCREASE from MVSplat to DRA instead of the largest decrease
ap.add_argument("--sign", type=float, default=1.0)
ap.add_argument("--lum_thr", type=float, default=0.85)
ap.add_argument("--dil", type=int, default=8)
a = ap.parse_args()
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
BOX, COLORS = a.box, ("#ffd400", "#00e5ff")
ZLAB = {"nl": "NL", "light": "light", "all": "covered"}[a.zone]

import lpips  # noqa: E402
from scipy.ndimage import binary_opening, label  # noqa: E402
from nl_common import lum_np  # noqa: E402
lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
encoder, _ = load_model()
net, ck = D.load_net(a.run)
trained = set(ck.get("train_keys", []))
cases = [(c.split(":")[0], int(c.split(":")[1])) for c in a.cases]
keys = {k for k, _ in cases}
if a.mode == "scan":
    data = None
else:
    data = {k: (ctx, tgt, e) for k, ctx, tgt, e in D.heldout_iter(encoder, 0, keys=keys - D.CASE_KEYS)}
    if keys & D.CASE_KEYS:
        data.update({k: (ctx, tgt, e) for k, ctx, tgt, e in D.heldout_iter(encoder, 0, keys=keys & D.CASE_KEYS, root=a.case_root, any_parity=True)})

im = lambda x: x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # noqa: E731


def light_zone(gt, cov):
    u8 = (gt.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    m = binary_opening(lum_np(u8) >= a.lum_thr, iterations=1)
    lab, n = label(m)
    if n:
        m = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel())[1:] >= 50) + 1)
    z = torch.from_numpy(m).float().to(gt.device)[None, None]
    return (F.max_pool2d(z, 2 * a.dil + 1, 1, a.dil)[0, 0] > 0) & cov


def zone_mask(key, tgts, v, cov):
    if a.zone == "light":
        return light_zone(tgts[v], cov)
    if a.zone == "all":
        return cov
    reg = D.scene_regions(key, tgts)[0][v]
    return torch.from_numpy(reg["nlnew"] | reg["lum"]).to(tgts.device) & cov


def boxes(red):
    sc = F.avg_pool2d(red[None, None], BOX, 4)[0, 0]
    picks = []
    for _ in range(2):
        iy, ix = divmod(int(sc.argmax()), sc.shape[1])
        s = float(sc[iy, ix])
        if s <= 0 or (picks and s < 0.5 * picks[0][2]):
            break
        y0, x0 = iy * 4, ix * 4
        picks.append((y0, x0, s))
        # windows overlapping this box can no longer be picked
        sc[max(0, (y0 - BOX) // 4 + 1):(y0 + BOX) // 4, max(0, (x0 - BOX) // 4 + 1):(x0 + BOX) // 4] = -1
    return picks


def region_psnr(img, gt, m):
    se = ((img.clamp(0, 1) - gt) ** 2).mean(0)[m]
    return float(-10 * torch.log10(se.mean().clamp(min=1e-10)))


if a.mode == "scan":
    # every held-out target: zone / rest / image PSNR and the fixed-rule box, no images (ranking for the sheets)
    fields = ["case", "zone_px", "img_b", "img_d", "zone_b", "zone_d", "rest_b", "rest_d", "box", "box_score", "box_b", "box_d"]
    fh = open(out / f"scan_{a.zone}.csv", "w", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    import time
    t0 = time.time()
    with torch.no_grad():
        for si, (key, ctx, tgt, e) in enumerate(D.heldout_iter(encoder, 0)):
            C, aux, b, _ = D.run_dra(net, ck["feats"], encoder(ctx, 0, deterministic=False), ctx, tgt)
            tg = tgt["image"][0]
            for v, t in enumerate(int(q) for q in e["target"]):
                gt, base, dra = tg[v], b["base"][v], C[v]
                cov = b["A"][v, 0] >= 0.95
                z = zone_mask(key, tg, v, cov)
                ps = lambda img, m: float(-10 * torch.log10(((img.clamp(0, 1) - gt) ** 2).mean(0)[m].mean().clamp(min=1e-10))) if m.sum() >= 50 else float("nan")  # noqa: E731
                row = {"case": f"{key}:{t}", "zone_px": int(z.sum()), "img_b": ps(base, torch.ones_like(cov)), "img_d": ps(dra, torch.ones_like(cov)),
                       "zone_b": ps(base, z), "zone_d": ps(dra, z), "rest_b": ps(base, cov & ~z), "rest_d": ps(dra, cov & ~z)}
                eb, ed = (base.clamp(0, 1) - gt).abs().mean(0), (dra.clamp(0, 1) - gt).abs().mean(0)
                sc = F.avg_pool2d(((eb - ed) * z.float())[None, None], BOX, 4)[0, 0]
                iy, ix = divmod(int(sc.argmax()), sc.shape[1])
                y0, x0 = iy * 4, ix * 4
                cm = torch.zeros_like(cov)
                cm[y0:y0 + BOX, x0:x0 + BOX] = True
                row.update({"box": f"{x0},{y0},{BOX}", "box_score": float(sc[iy, ix]), "box_b": ps(base, cm), "box_d": ps(dra, cm)})
                w.writerow({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()})
            if si + 1 in (1, 5) or (si + 1) % 100 == 0:
                print(f"{si + 1} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
                fh.flush()
    fh.close()
    print("done", out)
    raise SystemExit

recs = []
with torch.no_grad():
    for key, t in cases:
        if key not in data:
            print("missing", key)
            continue
        ctx, tgt, e = data[key]
        v = [int(q) for q in e["target"]].index(t)
        C, aux, b, _ = D.run_dra(net, ck["feats"], encoder(ctx, 0, deterministic=False), ctx, tgt)
        gt = tgt["image"][0][v]
        base, dra = b["base"][v], C[v]
        cov = b["A"][v, 0] >= 0.95
        nlm = zone_mask(key, tgt["image"][0], v, cov)
        eb, ed = (base.clamp(0, 1) - gt).abs().mean(0), (dra.clamp(0, 1) - gt).abs().mean(0)
        picks = boxes(a.sign * (eb - ed) * nlm.float())
        r = {"case": f"{key}:{t}", "seen": key in trained, "nl_px": int(nlm.sum()),
             "psnr_mvsplat": psnr_t(gt[None], base[None]).item(), "psnr_dra": psnr_t(gt[None], dra[None]).item(),
             "lpips_mvsplat": lp(base[None].clamp(0, 1) * 2 - 1, gt[None] * 2 - 1).item(),
             "lpips_dra": lp(dra[None].clamp(0, 1) * 2 - 1, gt[None] * 2 - 1).item(),
             "nl_mvsplat": region_psnr(base, gt, nlm), "nl_dra": region_psnr(dra, gt, nlm),
             "rest_mvsplat": region_psnr(base, gt, cov & ~nlm), "rest_dra": region_psnr(dra, gt, cov & ~nlm)}
        for i, (y0, x0, _) in enumerate(picks):
            cm = torch.zeros_like(nlm)
            cm[y0:y0 + BOX, x0:x0 + BOX] = True
            r[f"box{i + 1}"] = f"{x0},{y0},{BOX}"
            r[f"box{i + 1}_mvsplat"], r[f"box{i + 1}_dra"] = region_psnr(base, gt, cm), region_psnr(dra, gt, cm)
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
        recs.append((r, picks, {"ctx1": im(ctx["image"][0][0]), "ctx2": im(ctx["image"][0][1]), "MVSplat": im(base),
                                "DRA (ours)": im(dra), "GT": im(gt), "nl": nlm.cpu().numpy(), "chg": (eb - ed).cpu().numpy()}))


def draw_boxes(ax, picks, lw=1.6):
    for i, (y0, x0, _) in enumerate(picks):
        ax.add_patch(mpatches.Rectangle((x0 - 0.5, y0 - 0.5), BOX, BOX, fill=False, ec=COLORS[i], lw=lw))


def clean(ax, color=None):
    ax.set_xticks([])
    ax.set_yticks([])
    if color:
        for s in ax.spines.values():
            s.set_edgecolor(color)
            s.set_linewidth(2.2)


def crop(arr, y0, x0):
    return arr[y0:y0 + BOX, x0:x0 + BOX]


if a.mode == "sheet":
    cols = ["ctx1", "ctx2", "MVSplat", "DRA (ours)", "GT", f"{ZLAB} zone (covered)", "err change", "crop MVSplat", "crop DRA", "crop GT"]
    for p0 in range(0, len(recs), 8):
        page = recs[p0:p0 + 8]
        fig, axs = plt.subplots(len(page), len(cols), figsize=(1.9 * len(cols), 2.0 * len(page)), squeeze=False)
        for ri, (r, picks, im_) in enumerate(page):
            y0, x0 = picks[0][:2] if picks else (0, 0)
            show = [im_["ctx1"], im_["ctx2"], im_["MVSplat"], im_["DRA (ours)"], im_["GT"], im_["nl"], im_["chg"],
                    crop(im_["MVSplat"], y0, x0), crop(im_["DRA (ours)"], y0, x0), crop(im_["GT"], y0, x0)]
            for ci, arr in enumerate(show):
                ax = axs[ri, ci]
                if ci == 6:
                    ax.imshow(arr, cmap="PiYG", vmin=-0.15, vmax=0.15)
                else:
                    ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest")
                if ci in (2, 3, 4, 6):
                    draw_boxes(ax, picks, lw=1)
                clean(ax)
                if ri == 0:
                    ax.set_title(cols[ci], fontsize=8)
            axs[ri, 2].set_xlabel(f"{r['psnr_mvsplat']:.2f} | {ZLAB} {r['nl_mvsplat']:.2f}", fontsize=7)
            axs[ri, 3].set_xlabel(f"{r['psnr_dra']:.2f} | {ZLAB} {r['nl_dra']:.2f}", fontsize=7)
            if picks:
                axs[ri, 7].set_xlabel(f"{r['box1_mvsplat']:.2f} dB", fontsize=7)
                axs[ri, 8].set_xlabel(f"{r['box1_dra']:.2f} dB", fontsize=7)
            axs[ri, 0].set_ylabel(f"#{p0 + ri} {r['case'][:8]}:{r['case'].split(':')[1]}" + (" SEEN" if r["seen"] else ""), fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"sheet_{p0 // 8}.png", dpi=110)
        plt.close(fig)
else:
    from PIL import Image, ImageDraw

    def save_png(arr, path, scale, picks=()):
        img = Image.fromarray((np.clip(arr, 0, 1) * 255).round().astype(np.uint8)).resize(
            (arr.shape[1] * scale, arr.shape[0] * scale), Image.NEAREST if scale >= 4 else Image.LANCZOS)
        d = ImageDraw.Draw(img)
        for i, (y0, x0, _) in enumerate(picks):
            d.rectangle([x0 * scale, y0 * scale, (x0 + BOX) * scale - 1, (y0 + BOX) * scale - 1], outline=COLORS[i], width=2 * scale)
        img.save(path)

    names = ["MVSplat", "DRA (ours)", "GT"]

    def draw_row(fig, cell, r, picks, im_, header):
        nb = max(1, len(picks))
        g = GridSpecFromSubplotSpec(nb, 3 + 3, subplot_spec=cell, width_ratios=[2, 2, 2, 1, 1, 1], wspace=0.04, hspace=0.12)
        for ci, n in enumerate(names):
            ax = fig.add_subplot(g[:, ci])
            ax.imshow(im_[n], interpolation="lanczos")
            draw_boxes(ax, picks)
            clean(ax)
            if n != "GT":
                k = "mvsplat" if n == "MVSplat" else "dra"
                ax.set_xlabel(f"{r['psnr_' + k]:.2f} dB  ({ZLAB} {r['nl_' + k]:.2f} dB)", fontsize=8)
            else:
                ax.set_xlabel(f"{r['case'][:8]}:{r['case'].split(':')[1]}", fontsize=8)
            if header:
                ax.set_title(n, fontsize=10, fontweight="bold" if n.startswith("DRA") else None)
        for bi, (y0, x0, _) in enumerate(picks):
            for ci, n in enumerate(names):
                ax = fig.add_subplot(g[bi, 3 + ci])
                ax.imshow(crop(im_[n], y0, x0), interpolation="nearest")
                clean(ax, COLORS[bi])
                if n != "GT":
                    k = "mvsplat" if n == "MVSplat" else "dra"
                    ax.set_xlabel(f"{r[f'box{bi + 1}_' + k]:.2f} dB", fontsize=7, labelpad=1)
                if header and bi == 0:
                    ax.set_title(n.split(" ")[0], fontsize=8)

    for r, picks, im_ in recs:
        tag = r["case"].replace(":", "_")
        d = out / tag
        d.mkdir(exist_ok=True)
        for n, f in zip(names, ("mvsplat", "dra", "gt")):
            save_png(im_[n], d / f"{f}_full.png", 2, picks)
            save_png(im_[n], d / f"{f}_plain.png", 1)  # native 256 px, no boxes (figures draw their own vector boxes)
            for bi, (y0, x0, _) in enumerate(picks):
                save_png(crop(im_[n], y0, x0), d / f"{f}_crop{bi + 1}.png", 4)
        for c in ("ctx1", "ctx2"):
            save_png(im_[c], d / f"{c}.png", 1)
        fig = plt.figure(figsize=(12, 3.2))
        draw_row(fig, GridSpec(1, 1, left=0.01, right=0.99, top=0.9, bottom=0.08)[0], r, picks, im_, True)
        fig.savefig(out / f"showcase_{tag}.png", dpi=200)
        plt.close(fig)
    for p0 in range(0, len(recs), 6):  # montage pages of at most 6 rows
        page = recs[p0:p0 + 6]
        hgt = 2.95 * len(page) + 0.3
        fig = plt.figure(figsize=(12, hgt))
        gs = GridSpec(len(page), 1, left=0.01, right=0.99, top=1 - 0.3 / hgt, bottom=0.02, hspace=0.18)
        for i, (r, picks, im_) in enumerate(page):
            draw_row(fig, gs[i], r, picks, im_, i == 0)
        fig.savefig(out / (f"showcase_montage_{p0 // 6}.png" if len(recs) > 6 else "showcase_montage.png"), dpi=200)
        plt.close(fig)

with open(out / f"{a.mode}.csv", "w", newline="") as f:
    fields = list(dict.fromkeys(k for r, _, _ in recs for k in r))
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows([r for r, _, _ in recs])
print("done", out)
