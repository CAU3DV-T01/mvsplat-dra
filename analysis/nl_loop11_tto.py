"""Loop 11: fit the reflection layer from the two input views alone (test-time fit, no target, no training data).

Loop 10 showed that a reflection layer fitted with two extra views removes a large part of the non-Lambertian excess
on a held-out view. Here the fit sees only what the model sees: the two context images. The supervision is the
cross-view render. The Gaussians of view a alone are rendered into the camera of view b and compared with image b:

    L = sum over (a, b) of  mean over covered pixels | gain_ab * R_{a->b} - I_b |      (cross-view term)
      + sum over a of       mean | R_{a->a} - I_a |                                    (own-view term)

  where R is the colour divided by the accumulated opacity of the Gaussians of view a (they are not opaque alone).

A highlight painted on the surface in view a lands at the wrong place in view b; a reflection layer at the right
virtual depth lands at the right place. This is layered stereo (Sinha et al. 2012, NeRFReN) reduced to two views, with
the frozen feed-forward Gaussians as the starting point. The own-view term keeps every design from simply repainting
view a with the colours of view b (the layer designs satisfy it by construction).

Designs (see nl_adapter.py): glow (low-frequency reflection layer, starts exactly at the released model), generic
(colour, opacity and depth scale of the existing Gaussians), and combinations with '+'.
Evaluation: all three targets of the scene, none of which is used by the fit.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop11_tto.py OUT_DIR [--limit 80] [--kinds glow generic generic+glow] [--min_nl 0.10] [--all]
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
from nl_adapter import N_HI, N_LO, apply, matched_excess, render_pack
from nl_common import (DEV, HW, NPIX, PROJ, blend_buffers, context_regions, load_model, load_scene, render_per_view_colors, reweight, scenes_all,
                       target_regions, with_fields)

nl_adapter.GLOW_START = 0.0  # the test-time fit starts exactly at the released model

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=80)
ap.add_argument("--kinds", nargs="+", default=["glow", "generic", "generic+glow"])
ap.add_argument("--min_nl", type=float, default=0.10)
ap.add_argument("--all", action="store_true", help="all analysis scenes instead of the random-origin scenes with a large non-Lambertian region")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--own", type=float, default=1.0, help="weight of the own-view term")
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)


def cam(ctx, v):
    return {k: ctx[k][:, v : v + 1] for k in ("extrinsics", "intrinsics", "near", "far")}


def only(p, a):
    """The pack with the Gaussians of the other source view removed."""
    g = p["g"]
    return {**p, "g": with_fields(g, opacities=g.opacities * (p["view"] == a)[None])}


def expand(hi, lo, kind):
    f = lambda t: F.interpolate(t, size=(HW, HW), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(2 * NPIX, -1)  # noqa: E731
    return {"hi": f(hi), "lo": f(lo) if lo is not None else None}


def solo(p, a, camera):
    """Colour of the Gaussians of source view a alone, divided by their accumulated opacity, and that opacity.

    The Gaussians of one view are not opaque on their own (the two views share the opacity in the joint render), so the
    raw render is darker than the image; the normalised colour is what can be compared with an image."""
    pa = only(p, a)
    al = render_per_view_colors(pa["g"], camera, torch.ones((1, pa["view"].shape[0], 3), device=DEV))[0, 0]
    return render_pack(pa, camera)[0] / al.clamp(min=0.05), al


def fit(g, x, ctx, kind):
    parts = kind.split("+")
    img = ctx["image"][0]
    p0 = {"g": g, "view": torch.arange(2, device=DEV).repeat_interleave(NPIX), "lobe": None}
    cover, gain = {}, {}
    with torch.no_grad():  # coverage and exposure gain of the cross-view render of the released model
        for a, b in ((0, 1), (1, 0)):
            r, al = solo(p0, a, cam(ctx, b))
            cover[a] = al > 0.5
            m = cover[a] & (r.min(0).values > 0.05)
            gain[a] = torch.stack([(img[b, c][m] / r[c][m]).median() if m.sum() > 500 else torch.tensor(1.0, device=DEV) for c in range(3)]).clamp(0.7, 1.4)
    hi = {k: torch.zeros((2, N_HI[k], 128, 128), device=DEV, requires_grad=True) for k in parts}
    lo = {k: torch.zeros((2, N_LO[k], 64, 64), device=DEV, requires_grad=True) if N_LO[k] else None for k in parts}
    opt = torch.optim.Adam([q for q in (*hi.values(), *lo.values()) if q is not None], lr=args.lr)
    out = lambda: {k: expand(hi[k], lo[k], k) for k in parts}  # noqa: E731
    first = last = None
    for _ in range(args.steps):
        p = apply(g, x, out())
        loss = 0.0
        for a, b in ((0, 1), (1, 0)):
            r, _ = solo(p, a, cam(ctx, b))
            loss = loss + (gain[a][:, None, None] * r - img[b]).abs().mean(0)[cover[a]].mean()
            if args.own:
                r, _ = solo(p, a, cam(ctx, a))
                loss = loss + args.own * (r - img[a]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    with torch.no_grad():
        return apply(g, x, out()), first, last


def main():
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"))}
    encoder, _ = load_model()
    fh = open(OUT / "tto.csv", "w", newline="")
    wr, done, t0 = None, 0, time.time()
    for scene in scenes_all():
        if done >= args.limit and not args.all:
            break
        ctx, tgt, meta = load_scene(scene)
        regions = target_regions(scene, meta)
        V = tgt["image"].shape[1]
        if not args.all and (origin.get(scene) != "random" or V != 3 or regions[1]["nlnew"].mean() < args.min_nl):
            continue
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            b = blend_buffers(g, ctx, tgt)
        x = {"o": ctx["extrinsics"][0][:, :3, 3]}
        variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])}
        cr, info = context_regions(scene, meta), {}
        rest_c = ~cr["nl"] & ~cr["lum"]
        for kind in args.kinds:
            p, first, last = fit(g, x, ctx, kind)
            with torch.no_grad():
                variants[kind] = render_pack(p, tgt)
            info[f"loss0_{kind}"], info[f"loss1_{kind}"] = first, last
            for name, val in p["stats"].items():
                a = val.reshape(2, HW, HW).cpu().numpy()
                info[f"{kind}_{name}_nlnew"] = float(a[cr["nlnew"]].mean()) if cr["nlnew"].any() else ""
                info[f"{kind}_{name}_rest"] = float(a[rest_c].mean()) if rest_c.any() else ""
        gt = tgt["image"][0]
        for v in range(V):
            nl, lm = regions[v]["nl"], regions[v]["lum"]
            new, rest = nl & ~binary_dilation(lm, iterations=3), ~binary_dilation(nl | lm, iterations=12)
            ok = new.sum() >= 150 and rest.sum() >= 500
            row = {"scene": scene, "origin": origin.get(scene, ""), "target": meta["target_index"][v], "w_pos": float(b["w_pos"][v]), **info}
            for name, img in variants.items():
                sq = ((img[v].clamp(0, 1) - gt[v]) ** 2).mean(0).cpu().numpy()
                err = (img[v].clamp(0, 1) - gt[v]).abs().mean(0).cpu().numpy()
                row[f"psnr_{name}"] = float(-10 * np.log10(sq.mean()))
                for rn in ("nlnew", "rest"):
                    m = regions[v][rn]
                    row[f"n_{rn}"] = int(m.sum())
                    row[f"sse_{rn}_{name}"] = float(sq[m].sum())
                row[f"mx_{name}"] = matched_excess(err, meta["target_gt_u8"][v], new, rest) if ok else ""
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
    rows = list(csv.DictReader(open(OUT / "tto.csv")))
    names = [k[5:] for k in rows[0] if k.startswith("psnr_")]
    rng, lines = np.random.default_rng(0), []
    for grp in sorted({r["origin"] for r in rows}):
        rs = [r for r in rows if r["origin"] == grp]
        sc = sorted({r["scene"] for r in rs})
        lines.append(f"=== {grp}-origin scenes (n = {len(sc)}, {len(rs)} targets): difference to the released model, mean over scenes (95 % interval) ===")

        def per_scene(key):
            acc = {}
            for r in rs:
                if r[key] not in ("", "nan"):
                    acc.setdefault(r["scene"], []).append(float(r[key]))
            return {s: float(np.mean(v)) for s, v in acc.items()}

        def region_psnr(rn, name):
            sse, cnt = {}, {}
            for r in rs:
                sse[r["scene"]] = sse.get(r["scene"], 0) + float(r[f"sse_{rn}_{name}"])
                cnt[r["scene"]] = cnt.get(r["scene"], 0) + int(r[f"n_{rn}"])
            return {s: -10 * np.log10(max(sse[s] / cnt[s], 1e-10)) for s in sse if cnt[s] >= 500}

        def ci(a):
            bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
            return f"{a.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}), better in {100 * np.mean(a > 0):.0f} %"

        for label, get in (("image PSNR", lambda n: per_scene(f"psnr_{n}")), ("non-Lambertian region PSNR", lambda n: region_psnr("nlnew", n)),
                           ("rest region PSNR", lambda n: region_psnr("rest", n))):
            base = get("base")
            ss = [s for s in sc if s in base]
            lines.append(f"[{label}: base {np.mean([base[s] for s in ss]):.3f}, {len(ss)} scenes]")
            for n in names[1:]:
                d = get(n)
                lines.append(f"  {n:13s} {ci(np.array([d[s] - base[s] for s in ss]))}")
        mb = per_scene("mx_base")
        ss = [s for s in sc if s in mb]
        mean_b = np.mean([mb[s] for s in ss])
        lines.append(f"[matched excess in the non-Lambertian region: base {mean_b:+.5f}, {len(ss)} scenes; negative change = smaller excess]")
        for n in names[1:]:
            d = per_scene(f"mx_{n}")
            a = np.array([d[s] - mb[s] for s in ss])
            bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
            lines.append(f"  {n:13s} change {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to {np.quantile(bs, 0.975):+.5f}), {100 * a.mean() / mean_b:+.1f} %")
        for key in [k for k in rows[0] if k.endswith("_nlnew") and not k.startswith(("psnr", "mx", "sse", "n_"))]:
            a, c = per_scene(key), per_scene(key[:-6] + "_rest")
            ss = [s for s in sc if s in a and s in c]
            lines.append(f"[fitted {key[:-6]}: non-Lambertian context pixels {np.mean([a[s] for s in ss]):.4f}, rest {np.mean([c[s] for s in ss]):.4f}, "
                         f"larger in non-Lambertian pixels in {100 * np.mean([a[s] > c[s] for s in ss]):.0f} % of scenes]")
        for k in [k[6:] for k in rows[0] if k.startswith("loss0_")]:
            l0, l1 = per_scene(f"loss0_{k}"), per_scene(f"loss1_{k}")
            lines.append(f"[fit loss {k}: {np.mean(list(l0.values())):.4f} -> {np.mean(list(l1.values())):.4f}]")
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
