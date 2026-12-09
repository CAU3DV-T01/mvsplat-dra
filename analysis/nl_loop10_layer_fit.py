"""Loop 10: can the reflection structures of loop 9 represent what is wrong, when their parameters are fitted per scene?

The adapters of loop 9 have to learn two things at once: a representation (reflection layer, specular lobe) and a
predictor of its parameters from two images. This test separates the two. For each scene, free per-pixel parameters
of one design are optimised so that the Gaussians of the frozen model reproduce the two outer targets, and the result
is measured on the middle target, which the fit never sees. The fit therefore uses four views (two context, two extra).

  veil / layer   reflection layer at a virtual depth (share, colour, depth ratio per pixel)
  lobe           specular lobe per Gaussian (amplitude, axis, sharpness)
  generic        control without reflection structure (colour offset, opacity, depth scale per Gaussian)
  xlay           explicit reflection layer of loop 13: the reflected radiance is gate * R, with R computed from the two
                 context views (see nl_adapter.evidence); only the gate and the depth ratio are fitted

Reading: if a reflection structure is the right model of the error in the non-Lambertian region, its fit must improve
the held-out middle target there by more than the generic control does. The held-out result is also an upper bound of
what a feed-forward adapter with the same outputs can reach, because the adapter sees two views instead of four.

Parameters live at half resolution (128 x 128; the depth ratio and the lobe axis at 64 x 64) and are upsampled, 150
Adam steps, loss = mean squared error on the two outer targets.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop10_layer_fit.py OUT_DIR [--limit 80] [--kinds veil generic lobe] [--min_nl 0.10]
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

import nl_adapter
from nl_adapter import N_HI, N_LO, apply, explicit_x, matched_excess, render_pack
from nl_common import DEV, HW, NPIX, PROJ, THRESH, blend_buffers, context_regions, detector_maps, load_model, load_scene, psnr_t, render, reweight, scenes_all, target_regions

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=80)
ap.add_argument("--kinds", nargs="*", default=["veil", "generic", "lobe"])
ap.add_argument("--min_nl", type=float, default=0.10, help="smallest share of the unsaturated non-Lambertian region in the middle target")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--veil_bias", type=float, default=-2.0, help="start of the reflected share of the veil design (logit)")
ap.add_argument("--sparse", type=float, default=0.0, help="penalty on the mean reflected share")
ap.add_argument("--xlay_bias", type=float, default=-2.0, help="start of the gate of the explicit layer (logit)")
ap.add_argument("--content", default="twoview", help="content R of the explicit layer: twoview (nl_adapter.evidence), or a single-image detector map "
                "of the context views, for example marigold_res (non-diffuse residual of Marigold IID Lighting) or intrinsic")
ap.add_argument("--content_scale", type=float, default=2.0, help="the detector map times this factor is the largest reflected radiance (white)")
ap.add_argument("--gate_masks", nargs="*", default=[], help="detector maps of the context views used as the gate of the explicit layer (gate = a value of "
                "--const inside the thresholded mask, 0 outside), without any fit")
ap.add_argument("--const_m", type=float, default=2.0, help="depth ratio of the variants without fit")
ap.add_argument("--fit_on", choices=["targets", "context"], default="targets",
                help="context: the fit sees only the two context images (joint render of all Gaussians into the two context cameras)")
ap.add_argument("--hi_res", type=int, default=128, help="resolution of the fitted full resolution maps")
ap.add_argument("--lo_res", type=int, default=64, help="resolution of the fitted smooth maps")
ap.add_argument("--const", type=float, nargs="*", default=[], help="explicit layer with these constant gates and depth ratio 2, without any fit")
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
nl_adapter.VEIL_BIAS = args.veil_bias
nl_adapter.XLAY_BIAS = args.xlay_bias


def sub(tgt, idx):
    return {k: v[:, idx] for k, v in tgt.items()}


def expand(hi, lo, kind):
    f = lambda t: F.interpolate(t, size=(HW, HW), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(2 * NPIX, -1)  # noqa: E731
    return {kind: {"hi": f(hi), "lo": f(lo) if lo is not None else None}}


def fit(g, x, tgt_fit, kind):
    """kind may combine designs with '+', for example 'generic+veil': all their parameters are fitted jointly."""
    parts = kind.split("+")
    hi = {k: torch.zeros((2, N_HI[k], args.hi_res, args.hi_res), device=DEV, requires_grad=True) for k in parts}
    lo = {k: torch.zeros((2, N_LO[k], args.lo_res, args.lo_res), device=DEV, requires_grad=True) if N_LO[k] else None for k in parts}
    opt = torch.optim.Adam([p for p in (*hi.values(), *lo.values()) if p is not None], lr=args.lr)
    gt = tgt_fit["image"][0]
    out = lambda: {k: expand(hi[k], lo[k], k)[k] for k in parts}  # noqa: E731
    for _ in range(args.steps):
        p = apply(g, x, out())
        loss = ((render_pack(p, tgt_fit) - gt) ** 2).mean()
        if args.sparse and "beta" in p["stats"]:
            loss = loss + args.sparse * p["stats"]["beta"].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return apply(g, x, out())


def main():
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"))}
    encoder, _ = load_model()
    fh = open(OUT / "fit.csv", "w", newline="")
    wr, done, t0 = None, 0, time.time()
    for scene in scenes_all():
        if origin.get(scene) != "random" or done >= args.limit:
            continue
        ctx, tgt, meta = load_scene(scene)
        if tgt["image"].shape[1] != 3:
            continue
        regions = target_regions(scene, meta)
        nl, lm = regions[1]["nl"], regions[1]["lum"]
        if regions[1]["nlnew"].mean() < args.min_nl:
            continue
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            b = blend_buffers(g, ctx, tgt)
            x = explicit_x(g, ctx)
        if args.content != "twoview":  # explicit reflection estimate of a pretrained single-image decomposition
            z = detector_maps(scene, (args.content,))[args.content]
            R = torch.tensor(np.stack([z["ctx0"], z["ctx1"]]).astype(np.float32), device=DEV)
            x["R"] = (args.content_scale * R).reshape(2 * NPIX, 1).expand(-1, 3)
        variants = {"base": b["base"][1], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])[1]}
        lo_const = torch.full((2 * NPIX, 1), float(np.log(np.expm1(args.const_m - 1))) - 0.54, device=DEV)
        masks = {"const": torch.ones((2 * NPIX, 1), dtype=torch.bool, device=DEV)}
        for mk in args.gate_masks:
            zm = detector_maps(scene, (mk,))[mk]
            masks[mk] = torch.tensor(np.stack([zm["ctx0"], zm["ctx1"]]).astype(np.float32) >= THRESH[mk], device=DEV).reshape(2 * NPIX, 1)
        for mk, mask in masks.items():  # the explicit layer with a gate that is not fitted: constant, or constant inside a detector mask
            for gate in args.const:
                raw = float(np.log(gate / (1 - gate))) - nl_adapter.XLAY_BIAS if gate < 1 else 20.0
                with torch.no_grad():
                    pc = apply(g, x, {"xlay": {"hi": torch.where(mask, raw, -20.0), "lo": lo_const}})
                    variants[f"{mk}{gate:g}"] = render_pack(pc, tgt)[1]
        fit_psnr, stats = {}, {}
        cr = context_regions(scene, meta)
        rest_c = ~cr["nl"] & ~cr["lum"]
        tgt_fit = sub(tgt, [0, 2]) if args.fit_on == "targets" else {k: ctx[k] for k in ("image", "extrinsics", "intrinsics", "near", "far")}
        for kind in args.kinds:
            p = fit(g, x, tgt_fit, kind)
            with torch.no_grad():
                img = render_pack(p, tgt)
                fit_psnr[kind] = psnr_t(tgt_fit["image"][0], render_pack(p, tgt_fit)).mean().item()
            variants[kind] = img[1]
            for name, val in p["stats"].items():
                a = val.reshape(2, HW, HW).cpu().numpy()
                stats[f"{kind}_{name}_nlnew"], stats[f"{kind}_{name}_rest"] = float(a[cr["nlnew"]].mean()), float(a[rest_c].mean())
                if name == "m":
                    wgt = p["stats"]["beta"].reshape(2, HW, HW).cpu().numpy()
                    stats[f"{kind}_m_weighted_nlnew"] = float((a * wgt)[cr["nlnew"]].sum() / max(wgt[cr["nlnew"]].sum(), 1e-9))
        gt = tgt["image"][0][1]
        new, rest = nl & ~binary_dilation(lm, iterations=3), ~binary_dilation(nl | lm, iterations=12)
        ok = new.sum() >= 150 and rest.sum() >= 500
        row = {"scene": scene, "nlnew_frac": float(regions[1]["nlnew"].mean()), "w_pos_mid": float(b["w_pos"][1]),
               "base_fit_targets": psnr_t(tgt_fit["image"][0], render(g, tgt_fit)).mean().item()}
        for name, img in variants.items():
            sq = ((img.clamp(0, 1) - gt) ** 2).mean(0).cpu().numpy()
            err = (img.clamp(0, 1) - gt).abs().mean(0).cpu().numpy()
            row[f"psnr_{name}"] = float(-10 * np.log10(sq.mean()))
            for rn in ("nlnew", "rest"):
                m = regions[1][rn]
                row[f"psnr_{rn}_{name}"] = float(-10 * np.log10(max(sq[m].mean(), 1e-10))) if m.sum() >= 500 else ""
            row[f"mx_{name}"] = matched_excess(err, meta["target_gt_u8"][1], new, rest) if ok else ""
        row.update({f"fitpsnr_{k}": v for k, v in fit_psnr.items()})
        row.update(stats)
        if wr is None:
            wr = csv.DictWriter(fh, fieldnames=list(row))
            wr.writeheader()
        wr.writerow(row)
        fh.flush()
        done += 1
        if done in (1, 5) or done % 10 == 0:
            print(f"{done} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()
    summarize()
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def summarize():
    rows = list(csv.DictReader(open(OUT / "fit.csv")))
    names = [k[5:] for k in rows[0] if k.startswith("psnr_") and not k.startswith(("psnr_nlnew", "psnr_rest"))]
    rng = np.random.default_rng(0)

    def col(key):
        return np.array([float(r[key]) if r[key] not in ("", "nan") else np.nan for r in rows])

    def ci(a):
        a = a[~np.isnan(a)]
        bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
        return f"{a.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}), better in {100 * np.mean(a > 0):.0f} %"

    lines = [f"{len(rows)} scenes (random origin, unsaturated non-Lambertian share of the middle target >= {args.min_nl}); mean share {col('nlnew_frac').mean():.3f}",
             "held-out middle target: difference to the released model, mean over scenes (95 % interval)"]
    for label, key in (("image PSNR", "psnr_"), ("non-Lambertian region PSNR", "psnr_nlnew_"), ("rest region PSNR", "psnr_rest_")):
        lines.append(f"[{label}: base {np.nanmean(col(key + 'base')):.3f}]")
        for n in names[1:]:
            lines.append(f"  {n:8s} {ci(col(key + n) - col(key + 'base'))}")
    mb = col("mx_base")
    lines.append(f"[matched excess in the non-Lambertian region: base {np.nanmean(mb):+.5f}; negative change = smaller excess]")
    for n in names[1:]:
        a = col(f"mx_{n}") - mb
        a = a[~np.isnan(a)]
        bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
        lines.append(f"  {n:8s} change {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to {np.quantile(bs, 0.975):+.5f}), {100 * a.mean() / np.nanmean(mb):+.1f} %")
    lines.append(f"[fitted outer targets, PSNR: base {col('base_fit_targets').mean():.3f}]")
    for k in [k[8:] for k in rows[0] if k.startswith("fitpsnr_")]:
        lines.append(f"  {k:8s} {col('fitpsnr_' + k).mean():.3f} ({col('fitpsnr_' + k).mean() - col('base_fit_targets').mean():+.3f})")
    for key in [k for k in rows[0] if k.endswith("_nlnew") and not k.startswith(("psnr", "mx"))]:
        other = key[:-6] + "_rest"
        extra = f", over the rest {np.nanmean(col(other)):.4f}; larger in non-Lambertian pixels in {100 * np.mean(col(key) > col(other)):.0f} % of scenes" if other in rows[0] else ""
        lines.append(f"[fitted {key[:-6]}: mean over non-Lambertian context pixels {np.nanmean(col(key)):.4f}{extra}]")
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
