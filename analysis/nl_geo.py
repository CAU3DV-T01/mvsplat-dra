"""Loop 15 (12/9): Mono-prior Geometry Adapter (MGA) inside the frozen MVSplat encoder.

Why: on reflective, transparent and light-source pixels the two-view cost volume has no reliable match, so the per-pixel
depth of MVSplat scatters and the novel view smears. Screen-space correction after rendering cannot fix that (loop 14
oracle: even the best of all two-view candidate colours per 16 x 16 patch gains only +1.3 dB on the team's failure cases).
A monocular depth prior does not rely on two-view photo-consistency (DepthSplat, CVPR 2025, fuses Depth Anything into
an MVSplat-like cost volume; priors for transparent surfaces, ACM MM 2025, in the Awesome-3D-Non-Lambertian list).

What: for each context view, Depth Anything V2 (metric indoor, base) depth dm is aligned to the MVSplat depth d by one
scale per view (median of log d - log dm). A small U-Net (GroupNorm, ~0.47 M parameters) sees the image, log d, the aligned
log dm, their difference and the matching confidence of MVSplat, and outputs a gate g and a residual r per pixel:
    log d' = log d + sigmoid(o_g - 5) (log dm_aligned - log d) + 0.1 tanh(o_r),   clamped to [near, far]
The zero-initialised output starts at MVSplat (gate 0.7 %). d' replaces d in MVSplat's own Gaussian construction (means and
scales); everything else is frozen. Training: rendering loss on the 3 targets (MSE + 0.05 LPIPS) through the rasterizer.

Usage (from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_geo.py mono  CACHE_DIR                         # Depth Anything depth of every cached context view
  python ../analysis/nl_geo.py train OUT_DIR --cache CACHE_DIR [--steps 3000]
  python ../analysis/nl_geo.py eval  OUT_DIR [--limit 200]             # held-out scenes: base, MGA, MGA + angular rule
  python ../analysis/nl_geo.py cases OUT_DIR [--root ...]              # the team's failure cases, panels
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

import nl_dra as D
from nl_common import DEV, HW, PROJ, Gaussians, blend_buffers, load_model, psnr_t, render, reweight

DA_DIR = PROJ / "checkpoints/Depth-Anything-V2-Metric-Indoor-Base-hf"
EXTRA_CASES = ("0190fe72a727c853:74", "44be029ec85609c5:74", "a9aa153e56d42a24:158", "d8107498918cb3ee:146")
_DA = {}


@torch.no_grad()
def mono_depth(img):
    """img (N, 3, H, W) in [0, 1] on the GPU -> metric depth (N, 1, H, W) of Depth Anything V2 (input 518 x 518)."""
    if "m" not in _DA:
        from transformers import AutoModelForDepthEstimation
        _DA["m"] = AutoModelForDepthEstimation.from_pretrained(str(DA_DIR)).to(DEV).eval().half()
    x = F.interpolate(img, size=(518, 518), mode="bicubic", align_corners=False)
    x = (x - torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    d = _DA["m"](pixel_values=x.half()).predicted_depth.float()[:, None]
    return F.interpolate(d, size=img.shape[-2:], mode="bilinear", align_corners=False).clamp(min=1e-3)


class MGA(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = D.UNet(7, 2)

    def forward(self, depths, densities, ctx, dm):
        """depths, densities (1, V, H*W, 1, 1) from MVSplat; dm (V, 1, H, W) metric mono depth. Returns corrected depths and maps."""
        v = depths.shape[1]
        d = depths.reshape(v, 1, HW, HW)
        ld, lm = d.clamp(min=1e-3).log(), dm.clamp(min=1e-3).log()
        lma = lm + (ld - lm).flatten(1).median(1).values.view(v, 1, 1, 1)
        med = ld.flatten(1).median(1).values.view(v, 1, 1, 1)
        conf = densities.reshape(v, 1, HW, HW)
        x = torch.cat([ctx["image"][0], ld - med, lma - med, lma - ld, conf], 1).clamp(-4, 4)
        o = self.net(x)
        g = torch.sigmoid(o[:, :1] - 5)
        ldn = ld + g * (lma - ld) + 0.1 * torch.tanh(o[:, 1:2])
        near, far = ctx["near"][0].view(v, 1, 1, 1), ctx["far"][0].view(v, 1, 1, 1)
        dn = torch.minimum(torch.maximum(ldn.exp(), near), far)
        return dn.reshape(depths.shape), {"gate": g, "shift": (ldn - ld), "lma": lma, "ld": ld}


def encode_parts(encoder, ctx):
    """Frozen half of EncoderCostVolume.forward: depths, densities and raw Gaussian features."""
    e = encoder
    assert not e.cfg.use_epipolar_trans
    with torch.no_grad():
        trans, cnn = e.backbone(ctx["image"], attn_splits=e.cfg.multiview_trans_attn_split, return_cnn_features=True, epipolar_kwargs=None)
        extra = {"images": rearrange(ctx["image"], "b v c h w -> (v b) c h w"), "scene_names": None}
        return e.depth_predictor(trans, ctx["intrinsics"], ctx["extrinsics"], ctx["near"], ctx["far"],
                                 gaussians_per_pixel=e.cfg.gaussians_per_pixel, deterministic=False, extra_info=extra, cnn_features=cnn)


def gaussians_from(encoder, ctx, depths, densities, raw):
    """Second half of EncoderCostVolume.forward (same code path, depths may carry gradients)."""
    from src.geometry.projection import sample_image_grid
    e = encoder
    b, v, _, h, w = ctx["image"].shape
    xy_ray, _ = sample_image_grid((h, w), DEV)
    xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
    gs = rearrange(raw, "... (srf c) -> ... srf c", srf=e.cfg.num_surfaces)
    xy_ray = xy_ray + (gs[..., :2].sigmoid() - 0.5) / torch.tensor((w, h), dtype=torch.float32, device=DEV)
    g = e.gaussian_adapter.forward(rearrange(ctx["extrinsics"], "b v i j -> b v () () () i j"), rearrange(ctx["intrinsics"], "b v i j -> b v () () () i j"),
                                   rearrange(xy_ray, "b v r srf xy -> b v r srf () xy"), depths, e.map_pdf_to_opacity(densities, 0) / e.cfg.gaussians_per_pixel,
                                   rearrange(gs[..., 2:], "b v r srf c -> b v r srf () c"), (h, w))
    return Gaussians(rearrange(g.means, "b v r srf spp xyz -> b (v r srf spp) xyz"), rearrange(g.covariances, "b v r srf spp i j -> b (v r srf spp) i j"),
                     rearrange(g.harmonics, "b v r srf spp c d_sh -> b (v r srf spp) c d_sh"), rearrange(g.opacities, "b v r srf spp -> b (v r srf spp)"))


def run_mga(encoder, net, ctx, dm=None):
    """Base Gaussians, MGA Gaussians and the MGA maps for one context pair."""
    depths, dens, raw = encode_parts(encoder, ctx)
    dm = mono_depth(ctx["image"][0]) if dm is None else dm
    g0 = gaussians_from(encoder, ctx, depths, dens, raw)
    dn, aux = net(depths, dens, ctx, dm)
    return g0, gaussians_from(encoder, ctx, dn, dens, raw), aux


# --------------------------------------------------------------------------------------------------------------- modes


def mono(args):
    cdir = Path(args.out_dir)
    frames = np.load(cdir / "frames.npy", mmap_mode="r")
    n = int(np.load(cdir / "meta.npz")["n"])
    out = np.lib.format.open_memmap(cdir / "mono.npy", mode="w+", dtype=np.float16, shape=(n, 2, HW, HW))
    t0 = time.time()
    for i in range(0, n, 32):
        j = min(i + 32, n)
        x = torch.from_numpy(np.ascontiguousarray(frames[i:j, :2])).to(DEV).float().flatten(0, 1) / 255
        out[i:j] = mono_depth(x).reshape(-1, 2, HW, HW).cpu().numpy().astype(np.float16)
    out.flush()
    print(f"mono depth of {n} samples in {(time.time() - t0) / 60:.1f} min", flush=True)


def train(args):
    import lpips
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cdir = Path(args.cache)
    frames, meta = np.load(cdir / "frames.npy", mmap_mode="r"), dict(np.load(cdir / "meta.npz"))
    monos = np.load(cdir / "mono.npy", mmap_mode="r")
    n = int(meta["n"])
    keys = meta["keys"][:n]
    uk = list(dict.fromkeys(keys.tolist()))
    val_keys = set(uk[-args.n_val:])
    val_idx = [i for i in range(n) if keys[i] in val_keys][: args.n_val]
    excl = D.CASE_KEYS | {c.split(":")[0] for c in EXTRA_CASES}
    tr_idx = np.array([i for i in range(n) if keys[i] not in val_keys and keys[i] not in excl])
    encoder, _ = load_model()
    net = MGA().to(DEV)
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    print(f"MGA: {sum(p.numel() for p in net.parameters()):,} parameters; {len(tr_idx)} training samples, {len(val_idx)} validation", flush=True)

    def forward(i):
        ctx, tgt = D.cache_batch(frames, meta, i)
        dm = torch.from_numpy(np.ascontiguousarray(monos[i])).to(DEV).float()[:, None]
        g0, g1, aux = run_mga(encoder, net, ctx, dm)
        with torch.no_grad():
            base = render(g0, tgt)
        return render(g1, tgt), base, tgt["image"][0], aux

    def validate():
        net.eval()
        v = {"base": [], "mga": []}
        with torch.no_grad():
            for i in val_idx:
                C, base, gt, _ = forward(i)
                v["base"].append(psnr_t(gt, base).mean().item())
                v["mga"].append(psnr_t(gt, C).mean().item())
        net.train()
        return {f"val_{k}": float(np.mean(a)) for k, a in v.items()}

    log, run, t0 = [{"step": 0, **validate()}], {}, time.time()
    print(json.dumps(log[0]), flush=True)
    for step in range(1, args.steps + 1):
        C, base, gt, aux = forward(int(rng.choice(tr_idx)))
        loss = ((C - gt) ** 2).mean() + 0.05 * lp(C.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, x in (("loss", loss.item()), ("base", psnr_t(gt, base).mean().item()), ("mga", psnr_t(gt, C).mean().item()),
                         ("gate", aux["gate"].mean().item()), ("shift", aux["shift"].abs().mean().item())):
                run.setdefault(k, []).append(x)
        if step % args.val_every == 0 or step == args.steps:
            rec = {"step": step, "minutes": round((time.time() - t0) / 60, 2), **{f"train_{k}": round(float(np.mean(x)), 4) for k, x in run.items()}, **validate()}
            log.append(rec)
            print(json.dumps(rec), flush=True)
            run = {}
            torch.save({"state": net.state_dict(), "args": vars(args), "log": log, "train_keys": sorted(set(keys[tr_idx].tolist()))}, out / "mga.pt")


def load_mga(out_dir):
    ck = torch.load(Path(out_dir) / "mga.pt", map_location="cpu")
    net = MGA().to(DEV)
    net.load_state_dict(ck["state"])
    return net.eval(), ck


def evaluate(args):
    """Held-out scenes: per-scene PSNR of base, MGA, ULR and ULR on the MGA Gaussians; region PSNR (nlnew, lum, rest)."""
    out = Path(args.out_dir)
    net, ck = load_mga(out)
    encoder, _ = load_model()
    rows = []
    with torch.no_grad():
        for key, ctx, tgt, e in D.heldout_iter(encoder, args.limit):
            g0, g1, aux = run_mga(encoder, net, ctx)
            gt = tgt["image"][0]
            b0, b1 = blend_buffers(g0, ctx, tgt), blend_buffers(g1, ctx, tgt)
            V = {"base": b0["base"], "mga": b1["base"], "ulr": reweight(b0["K1"], b0["K2"], b0["W1"], b0["W2"], b0["A"], b0["w_ulr"]),
                 "mga_ulr": reweight(b1["K1"], b1["K2"], b1["W1"], b1["W2"], b1["A"], b1["w_ulr"])}
            regions, _ = D.scene_regions(key, gt)
            row = {"scene": key, "gate": float(aux["gate"].mean())}
            for n, img in V.items():
                se = ((img.clamp(0, 1) - gt) ** 2).mean(1).cpu().numpy()
                row[f"psnr_{n}"] = float(np.mean([-10 * np.log10(max(se[v].mean(), 1e-10)) for v in range(len(se))]))
                for rn in ("nlnew", "lum", "rest"):
                    m = np.stack([r[rn] for r in regions])
                    row[f"{rn}_{n}"] = -10 * np.log10(max(se[m].mean(), 1e-10)) if m.sum() >= 500 else np.nan
            rows.append(row)
    rng, lines = np.random.default_rng(0), [f"{len(rows)} held-out scenes, run {out.name}, mean gate {np.mean([r['gate'] for r in rows]):.4f}"]
    for key in ("psnr", "nlnew", "lum", "rest"):
        for a_, b_ in (("mga", "base"), ("ulr", "base"), ("mga_ulr", "ulr"), ("mga_ulr", "base")):
            d = np.array([r[f"{key}_{a_}"] - r[f"{key}_{b_}"] for r in rows if not np.isnan(r[f"{key}_{a_}"]) and not np.isnan(r[f"{key}_{b_}"])])
            lines.append(f"  {key:6s} {a_:8s} - {b_:5s} {D.boot(d, rng)} ({len(d)} scenes)")
    print("\n".join(lines))
    (out / f"eval{args.limit}.txt").write_text("\n".join(lines) + "\n")


def cases(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.out_dir)
    net, ck = load_mga(out)
    encoder, _ = load_model()
    pick = {c.split(":")[0]: int(c.split(":")[1]) for c in list(D.CASES) + list(EXTRA_CASES)}
    root = args.root or str(PROJ / "datasets/re10k_cases/test")
    rows = []
    im = lambda x: x.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # noqa: E731
    with torch.no_grad():
        for key, ctx, tgt, e in D.heldout_iter(encoder, 0, keys=set(pick), root=root, any_parity=True):
            v = [int(q) for q in e["target"]].index(pick[key])
            g0, g1, aux = run_mga(encoder, net, ctx)
            b0, b1 = blend_buffers(g0, ctx, tgt), blend_buffers(g1, ctx, tgt)
            gt = tgt["image"][0][v]
            V = {"MVSplat": b0["base"][v], "MGA": b1["base"][v], "ULR": reweight(b0["K1"], b0["K2"], b0["W1"], b0["W2"], b0["A"], b0["w_ulr"])[v],
                 "MGA+ULR": reweight(b1["K1"], b1["K2"], b1["W1"], b1["W2"], b1["A"], b1["w_ulr"])[v]}
            row = {"case": f"{key}:{pick[key]}", **{n: round(psnr_t(gt[None], x[None]).item(), 3) for n, x in V.items()}}
            rows.append(row)
            eb, el = (V["MVSplat"].clamp(0, 1) - gt).abs().mean(0), (V["MGA+ULR"].clamp(0, 1) - gt).abs().mean(0)
            cols = [("context 1", im(ctx["image"][0][0])), ("context 2", im(ctx["image"][0][1])), ("target (GT)", im(gt))]
            cols += [(f"{n} {row[n]:.2f} dB", im(x)) for n, x in V.items()]
            cols += [("gate ctx 1 / 2", torch.cat([aux["gate"][0, 0], aux["gate"][1, 0]], 1).cpu().numpy()),
                     ("err change (green = closer)", (eb - el).cpu().numpy())]
            fig, axs = plt.subplots(1, len(cols), figsize=(2.3 * len(cols), 2.6))
            for ax, (t, arr) in zip(axs, cols):
                ax.imshow(arr, cmap="PiYG" if t.startswith("err") else ("magma" if arr.ndim == 2 else None),
                          vmin=-0.15 if t.startswith("err") else 0, vmax=0.15 if t.startswith("err") else 1)
                ax.set_title(t, fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.tight_layout()
            fig.savefig(out / f"case_{key}_{pick[key]}.png", dpi=140)
            plt.close(fig)
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(f"{r['case']:22s} " + "  ".join(f"{k} {r[k]:.2f}" for k in list(r)[1:]) for r in rows))
    print("mean " + "  ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}" for k in list(rows[0])[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mono", "train", "eval", "cases"])
    ap.add_argument("out_dir")
    ap.add_argument("--cache", default="")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--n_val", type=int, default=16)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--root", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"mono": mono, "train": train, "eval": evaluate, "cases": cases}[a.mode](a)
