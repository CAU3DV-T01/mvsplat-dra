"""Loop 3 (non-Lambertian methods): a small learned view-dependent blending head on the frozen model.

The frozen MVSplat gives, per target pixel, the colour contributed by each context view (K_1, K_2) and its
compositing weight (W_1, W_2). The head predicts one number per pixel, a correction delta to the logit of the
Unstructured Lumigraph weight, and the output is

    w = sigmoid(logit(w_ulr) + delta),    C = A (w K_1 + (1 - w) K_2) / (w W_1 + (1 - w) W_2).

The output colour is therefore always a mixture of what the two views already contribute: the head cannot paint
new content, it can only decide which view to trust at each pixel (delta = 0 is the angular rule of loop 1).
MVSplat itself is not updated.

Training data: the 39 RE10K training scenes on disk (datasets/re10k_subset/train); 4 of them are held out to
monitor over-fitting. Context gap uniform in [45, 135] frames (the range of the benchmark), 3 random targets between.
Loss: mean squared error + 0.05 LPIPS (the loss MVSplat was trained with).

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop3_blend_head.py train OUT_DIR [--steps 4000] [--residual]
  python ../analysis/nl_loop3_blend_head.py eval OUT_DIR [--limit N]
"""

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from nl_common import (DEV, EPS_W, PROJ, Recorder, blend_buffers, load_model, load_scene, psnr_t, reweight, scenes_all,
                       target_regions)

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["train", "eval"])
ap.add_argument("out_dir")
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--residual", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--init_std", type=float, default=0.0, help="standard deviation of the output layer at the start (0 = exactly the angular rule)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--const_lr", action="store_true")
ap.add_argument("--extra", action="store_true", help="add opacity and context-depth features per view")
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
N_IN = 15


def features(b):
    m1 = torch.where(b["W1"] > EPS_W, b["K1"] / b["W1"].clamp(min=EPS_W), torch.zeros_like(b["K1"]))
    m2 = torch.where(b["W2"] > EPS_W, b["K2"] / b["W2"].clamp(min=EPS_W), torch.zeros_like(b["K2"]))
    s1 = b["W1"] / b["A"].clamp(min=EPS_W)
    dz = torch.where((b["z1"] > 0) & (b["z2"] > 0), ((b["z1"] - b["z2"]) / b["depth"].clamp(min=1e-3)).clamp(-1, 1), torch.zeros_like(b["z1"]))
    x = [m1, m2, s1, b["A"], b["w_ulr"], b["th1"] * 5, b["th2"] * 5, dz, b["base"]]
    if "op1" in b:  # extra features: matching confidence and magnification of each view's contribution
        mag = lambda zc, z: torch.where((zc > 0) & (z > 0), torch.log(zc.clamp(min=1e-3) / z.clamp(min=1e-3)), torch.zeros_like(z))  # noqa: E731
        x += [b["op1"], b["op2"], mag(b["zc1"], b["z1"]), mag(b["zc2"], b["z2"])]
    return torch.cat(x, 1).clamp(-4, 4)


class BlendHead(nn.Module):
    def __init__(self, cin=N_IN, ch=32, residual=False, init_std=0.0):
        super().__init__()
        c = lambda i, o, s=1: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GELU())  # noqa: E731
        self.e1 = nn.Sequential(c(cin, ch), c(ch, ch))
        self.e2 = nn.Sequential(c(ch, 2 * ch, 2), c(2 * ch, 2 * ch))
        self.e3 = nn.Sequential(c(2 * ch, 2 * ch, 2), c(2 * ch, 2 * ch))
        self.d2 = nn.Sequential(c(4 * ch, 2 * ch), c(2 * ch, 2 * ch))
        self.d1 = nn.Sequential(c(3 * ch, ch), c(ch, ch))
        self.out = nn.Conv2d(ch, 4 if residual else 1, 3, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if init_std > 0:
            nn.init.normal_(self.out.weight, std=init_std)
        self.residual = residual

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        u2 = self.d2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], 1))
        return self.out(u1)


def apply_head(head, b):
    o = head(features(b))
    w0 = b["w_ulr"].clamp(0.02, 0.98)
    w = torch.sigmoid(torch.log(w0 / (1 - w0)) + o[:, :1])
    pred = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], w)
    if head.residual:
        pred = pred + 0.1 * torch.tanh(o[:, 1:]) * b["A"]
    return pred, w


def load_train_scenes():
    """All frames of the training subset at 256 x 256 (same resize and crop as the benchmark), kept in memory."""
    import sys
    sys.path.insert(0, ".")
    from src.dataset.shims.crop_shim import rescale_and_crop
    from torchvision.transforms import ToTensor
    tt, scenes = ToTensor(), []
    root = PROJ / "datasets/re10k_subset/train"
    for chunk in sorted(root.glob("*.torch")):
        for ex in torch.load(chunk):
            poses = ex["cameras"]
            n = poses.shape[0]
            K = torch.eye(3).repeat(n, 1, 1)
            K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = poses[:, 0], poses[:, 1], poses[:, 2], poses[:, 3]
            w2c = torch.eye(4).repeat(n, 1, 1)
            w2c[:, :3] = poses[:, 6:].reshape(n, 3, 4)
            imgs = torch.stack([tt(Image.open(BytesIO(im.numpy().tobytes()))) for im in ex["images"]])
            imgs, K = rescale_and_crop(imgs, K, (256, 256))
            scenes.append({"key": ex["key"], "image": (imgs * 255).round().to(torch.uint8), "K": K, "c2w": torch.linalg.inv(w2c)})
    return scenes


def make_batch(sc, i, j, targets):
    f = lambda a: a.to(DEV)  # noqa: E731
    ci, ti = torch.tensor([i, j]), torch.tensor(targets)
    ctx = {"image": f(sc["image"][ci]).float()[None] / 255, "extrinsics": f(sc["c2w"][ci])[None], "intrinsics": f(sc["K"][ci])[None],
           "near": torch.full((1, 2), 1.0, device=DEV), "far": torch.full((1, 2), 100.0, device=DEV)}
    tgt = {"image": f(sc["image"][ti]).float()[None] / 255, "extrinsics": f(sc["c2w"][ti])[None], "intrinsics": f(sc["K"][ti])[None],
           "near": torch.full((1, len(targets)), 1.0, device=DEV), "far": torch.full((1, len(targets)), 100.0, device=DEV)}
    return ctx, tgt


def sample(sc, rng):
    n = sc["image"].shape[0]
    gap = int(rng.integers(min(45, n - 1), min(135, n - 1) + 1))
    i = int(rng.integers(0, n - gap))
    j = i + gap
    targets = sorted(int(t) for t in rng.choice(np.arange(i + 1, j), size=min(3, gap - 1), replace=False))
    return i, j, targets


def train():
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    scenes = load_train_scenes()
    val_sc, train_sc = scenes[-4:], scenes[:-4]
    print(f"{len(train_sc)} training scenes, {len(val_sc)} held-out scenes, {sum(s['image'].shape[0] for s in scenes)} frames", flush=True)
    encoder, _ = load_model()
    head = BlendHead(cin=N_IN + (4 if args.extra else 0), residual=args.residual, init_std=args.init_std).to(DEV)
    print(f"head parameters: {sum(p.numel() for p in head.parameters()):,}", flush=True)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr if args.const_lr else 1e-5)
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    vrng = np.random.default_rng(1234)
    val_set = [(s, *sample(s, vrng)) for s in val_sc for _ in range(8)]
    log, run, t0 = [], {"loss": [], "base": [], "ulr": [], "head": []}, time.time()

    def forward(sc, i, j, targets):
        ctx, tgt = make_batch(sc, i, j, targets)
        with torch.no_grad():
            b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt, extra=args.extra)
        pred, _ = apply_head(head, b)
        return pred, b, tgt["image"][0]

    for step in range(1, args.steps + 1):
        sc = train_sc[int(rng.integers(len(train_sc)))]
        pred, b, gt = forward(sc, *sample(sc, rng))
        loss = ((pred - gt) ** 2).mean() + 0.05 * lp(pred.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            run["loss"].append(loss.item())
            run["base"].append(psnr_t(gt, b["base"]).mean().item())
            run["ulr"].append(psnr_t(gt, reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])).mean().item())
            run["head"].append(psnr_t(gt, pred).mean().item())
        if step % 250 == 0 or step == args.steps:
            head.eval()
            v = {"base": [], "ulr": [], "head": []}
            with torch.no_grad():
                for s, i, j, targets in val_set:
                    pred, b, gt = forward(s, i, j, targets)
                    v["base"].append(psnr_t(gt, b["base"]).mean().item())
                    v["ulr"].append(psnr_t(gt, reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])).mean().item())
                    v["head"].append(psnr_t(gt, pred).mean().item())
            head.train()
            rec = {"step": step, "minutes": (time.time() - t0) / 60, **{f"train_{k}": float(np.mean(x)) for k, x in run.items()},
                   **{f"val_{k}": float(np.mean(x)) for k, x in v.items()}}
            log.append(rec)
            print(json.dumps({k: round(x, 4) if isinstance(x, float) else x for k, x in rec.items()}), flush=True)
            run = {k: [] for k in run}
    torch.save({"state": head.state_dict(), "residual": args.residual, "extra": args.extra, "steps": args.steps, "log": log,
                "args": vars(args)}, OUT / "head.pt")
    print(f"saved {OUT / 'head.pt'}; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


def sharpen(w, gamma):
    return w**gamma / (w**gamma + (1 - w) ** gamma + 1e-8)


def evaluate():
    ck = torch.load(OUT / "head.pt", map_location="cpu")
    extra = ck.get("extra", False)
    head = BlendHead(cin=N_IN + (4 if extra else 0), residual=ck["residual"]).to(DEV).eval()
    head.load_state_dict(ck["state"])
    encoder, _ = load_model()
    (OUT / "eval").mkdir(exist_ok=True)
    rec = Recorder(OUT / "eval")
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    t0 = time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            b = blend_buffers(encoder(ctx, 0, deterministic=False), ctx, tgt, extra=extra)
            rw = lambda w: reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], w)  # noqa: E731
            pred, w = apply_head(head, b)
            variants = {"base": b["base"], "ulr": rw(b["w_ulr"]), "ulr_g2": rw(sharpen(b["w_ulr"], 2.0)),
                        "ulr_g3": rw(sharpen(b["w_ulr"], 3.0)), "head": pred}
            both = (b["W1"] > 0.2 * b["A"]) & (b["W2"] > 0.2 * b["A"])
            ex = [{"w_head_mean": float(w[v][both[v]].mean()) if both[v].any() else "",
                   "w_ulr_mean": float(b["w_ulr"][v][both[v]].mean()) if both[v].any() else "",
                   "w_shift_abs": float((w[v] - b["w_ulr"][v]).abs()[both[v]].mean()) if both[v].any() else ""} for v in range(w.shape[0])]
            rec.add(scene, meta, tgt["image"][0], variants, target_regions(scene, meta), extra=ex)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    train() if args.mode == "train" else evaluate()
