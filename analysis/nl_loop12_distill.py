"""Loop 12: teach the adapter with per-scene fits (distillation) instead of the photometric loss alone.

Loop 9: trained end to end on 35 scenes, every adapter falls back to the identity. Loop 10: fitted per scene with extra
views, the reflection layer works. The training scenes have many frames, so the fit of loop 10 can be run on them as a
teacher, and the adapter can be trained to predict the fitted parameters from two views:

  labels   for sampled context pairs of the training scenes, fit the parameters of one design to four frames between
           the two context frames (120 Adam steps, a small penalty on the reflected share keeps the layer off where
           it is not needed). The raw parameter maps are stored.
  train    adapter loss = photometric loss on three random frames between the context frames
                        + lambda * |raw parameters - fitted raw parameters|   (colour and depth weighted by the fitted share)
           Pixels the fit did not need keep the raw value 0, which is also where the adapter starts.

Loop 13 adds three switches to the training:
  --explicit    the adapter also receives the explicit two-view reflection estimate and its evidence (nl_adapter.evidence)
  --curriculum  coarse to fine: the adapter outputs and the teacher maps keep only the coarse Laplacian bands at the
                start (8 x 8 band), finer bands fade in during the first 60 % of the steps (window of Nerfies and BARF)
  --fade        the teacher term fades out between 40 % and 80 % of the steps, so that the last steps are trained with
                the photometric loss alone, from a state that is not the identity
  --labels DIR  reuse the teacher maps of another run
  --content F   explicit reflection maps of the training frames (nl_loop13_marigold_train.py). With --kind xlay the
                teacher fits only the gate and the depth ratio of this explicit layer, and the adapter receives the
                map as an input and predicts the same two quantities.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop12_distill.py labels OUT_DIR [--kind veil] [--pairs 6]
  python ../analysis/nl_loop12_distill.py train OUT_DIR [--kind veil] [--steps 4000] [--lam 1.0]
  python ../analysis/nl_adapter.py eval OUT_DIR
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import nl_adapter
from nl_adapter import (BANDS, N_HI, N_LO, Adapter, Taps, adapter_inputs, apply, band_limit, content_R, explicit_x, load_train_scenes, make_batch,
                        render_pack)
from nl_common import DEV, HW, NPIX, PROJ, load_model, psnr_t, render

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["labels", "train"])
ap.add_argument("out_dir")
ap.add_argument("--kind", default="veil")
ap.add_argument("--pairs", type=int, default=6)
ap.add_argument("--fit_steps", type=int, default=120)
ap.add_argument("--sparse", type=float, default=0.005)
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--explicit", action="store_true")
ap.add_argument("--curriculum", action="store_true")
ap.add_argument("--alpha_max", type=float, default=5.0)
ap.add_argument("--fade", action="store_true")
ap.add_argument("--labels", default="")
ap.add_argument("--content", default="")
ap.add_argument("--content_name", default="marigold_res", help="detector whose maps are used for the analysis scenes at evaluation")
ap.add_argument("--xlay_bias", type=float, default=-4.0, help="start of the gate of the explicit layer: -4 is 1.8 % of the content")
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
nl_adapter.VEIL_BIAS = -4.0  # the layer starts almost off (1.8 % of the white part), for the teacher and for the adapter
nl_adapter.GLOW_START = 0.0  # the low-frequency layer starts exactly off (projected gradient lets it come on)
nl_adapter.XLAY_BIAS = args.xlay_bias
CONTENT = torch.load(args.content) if args.content else None  # {(scene index, frame): map (256, 256)}


def content_of(s):
    global CONTENT
    if not CONTENT:
        return None
    keys = [(s["scene"], s["i"]), (s["scene"], s["j"])]
    while any(k not in CONTENT for k in keys):  # the maps are still being computed by nl_loop13_marigold_train.py: wait and read again
        time.sleep(30)
        try:
            CONTENT = torch.load(args.content)
        except Exception:
            pass
    return torch.stack([CONTENT[k] for k in keys]).float().to(DEV)
K = args.kind


def up(t, alpha=None):
    return band_limit(F.interpolate(t, size=(HW, HW), mode="bilinear", align_corners=False), alpha).permute(0, 2, 3, 1).reshape(2 * NPIX, -1)


def expand(hi, lo):
    return {K: {"hi": up(hi), "lo": up(lo) if lo is not None else None}}


def between(i, j, fracs):
    return sorted({int(round(i + f * (j - i))) for f in fracs} - {i, j})


def labels():
    rng = np.random.default_rng(args.seed)
    scenes = load_train_scenes(PROJ / "datasets/re10k_subset/train")
    encoder, _ = load_model()
    store, t0 = [], time.time()
    for si, sc in enumerate(scenes):
        n = sc["image"].shape[0]
        for _ in range(args.pairs if si < len(scenes) - 4 else 4):
            gap = int(rng.integers(min(45, n - 1), min(135, n - 1) + 1))
            i = int(rng.integers(0, n - gap))
            j = i + gap
            fit_t, test_t = between(i, j, (0.2, 0.4, 0.6, 0.8)), between(i, j, (0.3, 0.5, 0.7))
            ctx, tgt = make_batch(sc, i, j, fit_t)
            _, tst = make_batch(sc, i, j, test_t)
            with torch.no_grad():
                g = encoder(ctx, 0, deterministic=False)
            x = {"o": ctx["extrinsics"][0][:, :3, 3]}
            if K == "xlay":
                with torch.no_grad():
                    x = explicit_x(g, ctx)
                if CONTENT:
                    x["R"] = content_R(content_of({"scene": si, "i": i, "j": j}))
            hi = torch.zeros((2, N_HI[K], 128, 128), device=DEV, requires_grad=True)
            lo = torch.zeros((2, N_LO[K], 64, 64), device=DEV, requires_grad=True) if N_LO[K] else None
            opt = torch.optim.Adam([q for q in (hi, lo) if q is not None], lr=0.05)
            for _ in range(args.fit_steps):
                p = apply(g, x, expand(hi, lo))
                loss = ((render_pack(p, tgt) - tgt["image"][0]) ** 2).mean()
                if "beta" in p["stats"]:
                    loss = loss + args.sparse * p["stats"]["beta"].mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():  # how good is the teacher on frames it did not fit
                p = apply(g, x, expand(hi, lo))
                pb, pt = psnr_t(tst["image"][0], render(g, tst)).mean().item(), psnr_t(tst["image"][0], render_pack(p, tst)).mean().item()
            store.append({"scene": si, "i": i, "j": j, "hi": hi.detach().half().cpu(), "lo": lo.detach().half().cpu() if lo is not None else None,
                          "base": pb, "teacher": pt, "beta": float(p["stats"]["beta"].mean()) if "beta" in p["stats"] else 0.0})
        if (si + 1) % 5 == 0 or si + 1 == len(scenes):
            print(f"{si + 1}/{len(scenes)} scenes, {len(store)} pairs, {(time.time() - t0) / 60:.1f} min; held-out frames: base {np.mean([s['base'] for s in store]):.3f}, "
                  f"teacher {np.mean([s['teacher'] for s in store]):.3f}, mean share {np.mean([s['beta'] for s in store]):.4f}", flush=True)
            torch.save(store, OUT / "labels.pt")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def train():
    import lpips
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    scenes = load_train_scenes(PROJ / "datasets/re10k_subset/train")
    store = torch.load((Path(args.labels).resolve() if args.labels else OUT) / "labels.pt")
    n_val_sc = len(scenes) - 4
    tr, va = [s for s in store if s["scene"] < n_val_sc], [s for s in store if s["scene"] >= n_val_sc]
    print(f"{len(tr)} labelled training pairs, {len(va)} labelled held-out pairs; teacher on held-out frames: base {np.mean([s['base'] for s in store]):.3f}, "
          f"teacher {np.mean([s['teacher'] for s in store]):.3f}", flush=True)
    encoder, _ = load_model()
    taps = Taps(encoder)
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    adapter = None

    def forward(s, targets, alpha=None):
        nonlocal adapter
        ctx, tgt = make_batch(scenes[s["scene"]], s["i"], s["j"], targets)
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            x = adapter_inputs(g, ctx, taps, explicit=args.explicit, content=content_of(s))
            base = render(g, tgt)
        if adapter is None:
            adapter = Adapter(x["refine"].shape[1], [K], c_hi=x["hi"].shape[1]).to(DEV)
        adapter.alpha = alpha
        out = adapter(x)
        p = apply(g, x, out)
        t_hi, t_lo = up(s["hi"].float().to(DEV), alpha), (up(s["lo"].float().to(DEV)) if s["lo"] is not None else None)
        if K in ("veil", "layer"):  # share everywhere; colour and depth where the teacher uses the layer
            with torch.no_grad():
                w = (apply(g, x, {K: {"hi": t_hi, "lo": t_lo}})["stats"]["beta"] / 0.05).clamp(max=3.0)[:, None]
            sup = F.smooth_l1_loss(out[K]["hi"][:, :1], t_hi[:, :1]) + (w * (out[K]["hi"][:, 1:] - t_hi[:, 1:]).abs()).mean() + (w * (out[K]["lo"] - t_lo).abs()).mean()
        elif K == "xlay":  # the gate matters only where the explicit layer has content, the depth only where the teacher uses it
            with torch.no_grad():
                w_r = (x["R"].max(-1).values / 0.05).clamp(max=3.0)[:, None]
                w_b = (apply(g, x, {K: {"hi": t_hi, "lo": t_lo}})["stats"]["beta"] / 0.05).clamp(max=3.0)[:, None]
            sup = (w_r * F.smooth_l1_loss(out[K]["hi"], t_hi, reduction="none")).mean() + (w_b * (out[K]["lo"] - t_lo).abs()).mean()
        else:
            sup = F.smooth_l1_loss(out[K]["hi"], t_hi) + (F.smooth_l1_loss(out[K]["lo"], t_lo) if t_lo is not None else 0.0)
        return render_pack(p, tgt), base, tgt["image"][0], sup, p, (g, x, t_hi, t_lo)

    def rand_targets(s):
        return sorted(int(t) for t in rng.choice(np.arange(s["i"] + 1, s["j"]), size=min(3, s["j"] - s["i"] - 1), replace=False))

    val_rng = np.random.default_rng(1234)
    val_set = [(s, sorted(int(t) for t in val_rng.choice(np.arange(s["i"] + 1, s["j"]), size=min(3, s["j"] - s["i"] - 1), replace=False))) for s in va]

    def validate(alpha=None):
        adapter.eval()
        vb, vs, vt, sp = [], [], [], []
        with torch.no_grad():
            for s, targets in val_set:
                pred, base, gt, sup, _, (g, x, t_hi, t_lo) = forward(s, targets, alpha)
                ctx, tgt = make_batch(scenes[s["scene"]], s["i"], s["j"], targets)
                teacher = render_pack(apply(g, x, {K: {"hi": t_hi, "lo": t_lo}}), tgt)
                vb.append(psnr_t(gt, base).mean().item())
                vs.append(psnr_t(gt, pred).mean().item())
                vt.append(psnr_t(gt, teacher).mean().item())
                sp.append(sup.item())
        adapter.train()
        return {"val_base": float(np.mean(vb)), "val_adapter": float(np.mean(vs)), "val_teacher": float(np.mean(vt)), "val_sup": float(np.mean(sp))}

    forward(val_set[0][0], val_set[0][1])
    alpha_of = lambda step: min(args.alpha_max, (len(BANDS) - 1) * step / (0.6 * args.steps)) if args.curriculum else None  # noqa: E731
    lam_of = lambda step: args.lam * (0.5 * (1 + math.cos(math.pi * min(max((step / args.steps - 0.4) / 0.4, 0.0), 1.0))) if args.fade else 1.0)  # noqa: E731
    opt = torch.optim.Adam(adapter.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    print(json.dumps({"step": 0, **{k: round(v, 4) for k, v in validate(alpha_of(0)).items()}}), flush=True)
    log, run, t0 = [], {}, time.time()
    for step in range(1, args.steps + 1):
        s = tr[int(rng.integers(len(tr)))]
        alpha, lam = alpha_of(step), lam_of(step)
        pred, base, gt, sup, p, _ = forward(s, rand_targets(s), alpha)
        photo = ((pred - gt) ** 2).mean() + 0.05 * lp(pred.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean()
        loss = photo + lam * sup
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in (("photo", photo.item()), ("sup", sup.item()), ("base", psnr_t(gt, base).mean().item()), ("adapter", psnr_t(gt, pred).mean().item()),
                         *((k, v.mean().item()) for k, v in p["stats"].items())):
                run.setdefault(k, []).append(v)
        if step % 500 == 0 or step == args.steps:
            rec = {"step": step, "minutes": (time.time() - t0) / 60, "alpha": -1.0 if alpha is None else float(alpha), "lam": float(lam),
                   **{f"train_{k}": float(np.mean(v)) for k, v in run.items()}, **validate(alpha)}
            log.append(rec)
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            run = {}
    torch.save({"state": adapter.state_dict(), "kinds": [K], "c_ref": adapter.ref_hi.in_channels, "log": log, "args": vars(args), "veil_bias": nl_adapter.VEIL_BIAS, "glow_start": nl_adapter.GLOW_START,
                "c_hi": adapter.c_hi, "alpha": adapter.alpha, "xlay_bias": nl_adapter.XLAY_BIAS, "content": args.content_name if args.content else None},
               OUT / "adapter.pt")
    print(f"saved {OUT / 'adapter.pt'}", flush=True)


if __name__ == "__main__":
    {"labels": labels, "train": train}[args.mode]()
