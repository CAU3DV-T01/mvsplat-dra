"""Loop 9: small adapters on the frozen MVSplat that carry the structure of reflection rendering methods.

MVSplat stays frozen. A small convolutional adapter (about 0.2 M parameters) reads quantities the frozen model already
computes (the matching distribution over the 128 depth candidates, the full resolution refinement features, the
predicted depth and opacity) together with the cross-view colour residual, and edits the predicted Gaussians. Three
designs, selected with --kinds:

  layer    Reflection layer at a virtual depth (NeRFReN: I = I_t + beta I_r; Sinha et al. 2012; MirrorGaussian).
           Every pixel Gaussian (opacity a, colour c, distance d) is split into a surface Gaussian and a reflection
           Gaussian on the same source ray, at distance m d with m > 1:
               a_s = a (1 - beta),   a_r = a beta / (1 - a_s),   (1 - beta) c_s + beta c_r = c.
           The split keeps the accumulated opacity and reproduces the source view exactly for every beta, c_r and m;
           from any other view the reflected part moves with the parallax of the virtual depth. The adapter predicts
           beta (share of the pixel colour that is reflected), c_r (colour of the reflected layer) and m.
  veil     The same split as 'layer' with the dichromatic model as the starting point (I = D + s L: the specular part
           has the colour of the light, not of the surface): the reflected layer starts as a white veil that takes
           a share of the white part min(R, G, B) of every pixel, and the surface keeps the texture. A smooth veil at
           a wrong depth changes little, so this start does not punish the split the way a displaced texture does.
  glow     The same split with the reflected radiance r predicted directly, at quarter resolution (a glossy highlight is
           low-frequency), and a full resolution gate that cuts it at object boundaries: the surface keeps c - r and
           the reflected layer carries r. A smooth r moved to a wrong depth leaves the image almost unchanged, so the
           start is harmless, and r uses a projected gradient so that it can return from zero.
  lobe     Specular lobe in the reflected-direction parameterisation (Ref-NeRF, GaussianShader: c = c_d + s L_s(w_r);
           Spec-Gaussian). With one dominant light the specular term is a spherical Gaussian around the mirror
           direction mu, so the colour of a Gaussian seen from direction w is
               c(w) = c_SH(w) + s [exp(kappa (w . mu - 1)) - exp(kappa (w_src . mu - 1))],
           which again reproduces the source view exactly. The adapter predicts s, mu and kappa. The lobe is far
           sharper than what the degree 4 harmonics of the frozen model can express.
  xlay     Explicit reflection layer (loop 13). The content of the layer is not predicted but computed from the two
           views: A = colour of the other view at the surface point of the pixel (after a global gain), and
               R = max(I - A, 0)
           is the part of the pixel colour that the other view does not confirm on the surface (the transmitted part
           is the minimum composite min(I, A) of two-layer separation, Sinha et al. 2012). The reflected radiance of
           the layer is r = gate * R, so the adapter decides only how much of this explicit estimate moves off the
           surface (gate, full resolution) and to which virtual depth (quarter resolution). R, the depth agreement of
           the two views and a sweep of the other view over virtual depths are also given to the adapter as inputs
           (--explicit). The content R can also come from a pretrained single-image decomposition instead of the two
           views: the non-diffuse residual of Marigold IID Lighting (content maps, see nl_loop13_marigold_train.py).
  generic  Control without reflection structure: colour offset, opacity change and depth scaling of the existing
           Gaussians (same inputs, same size). It tells whether the structure matters or any adapter would do.

Training: the 39 RE10K training scenes on disk (35 for training, 4 held out), loss = mean squared error + 0.05 LPIPS
on three targets between the two context frames; only the adapter is updated.
--curriculum opens the spatial frequencies from coarse to fine (the window of Nerfies and BARF applied to Laplacian
bands instead of positional encodings): the full resolution output maps of the adapter and the error image of the loss
start with the 8 x 8 band only, finer bands fade in one after the other during the first 60 % of the steps.
Evaluation: the 483 analysis scenes with the non-Lambertian regions and the matched excess of loop 4.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_adapter.py train OUT_DIR --kinds layer [--steps 5000] [--lr 1e-3] [--beta_reg 0]
  python ../analysis/nl_adapter.py eval OUT_DIR [--limit N]
"""

import argparse
import csv
import json
import math
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, sobel

from nl_common import (DEV, HW, NPIX, PROJ, SH_C0, Recorder, blend_buffers, context_regions, detector_maps, load_model, load_scene, lum_np,
                       psnr_t, render, render_per_view_colors, reweight, scenes_all, target_regions, with_fields, with_harmonics)

N_HI = {"layer": 4, "veil": 4, "glow": 1, "lobe": 3, "generic": 5, "xlay": 1}  # full resolution outputs per design
N_LO = {"layer": 1, "veil": 1, "glow": 4, "lobe": 3, "generic": 0, "xlay": 1}  # smooth outputs predicted at quarter resolution
RATIOS = (1.3, 1.7, 2.3, 3.5, 6.0)  # virtual depth ratios of the sweep, about uniform in 1 / ratio
LAYERS = ("layer", "veil", "glow", "xlay")
BANDS = (32, 16, 8, 4, 2, 1)  # block sizes of the Laplacian bands, coarse to fine
CONTENT_SCALE = 2.0  # a single-image reflection map times this factor is the largest reflected radiance (white) of the explicit layer


def content_R(content):
    """Reflected radiance per Gaussian (G, 3) from a single-image reflection map of the two context views (2, H, W)."""
    return (CONTENT_SCALE * content).reshape(2 * NPIX, 1).expand(-1, 3)


def band_limit(t, alpha):
    """Keeps the coarse Laplacian bands of the maps t (B, C, H, W). Band 0 (means over 32 x 32 blocks) is always on,
    band j fades in while alpha goes from j - 1 to j with the cosine window of Nerfies; alpha >= 5 or None returns t."""
    if alpha is None or alpha >= len(BANDS) - 1:
        return t
    prev, out = None, 0.0
    for j, f in enumerate(BANDS):
        w = 1.0 if j == 0 else 0.5 * (1 - math.cos(math.pi * min(max(alpha - j + 1, 0.0), 1.0)))
        if w == 0.0:
            break
        cur = t if f == 1 else F.interpolate(F.avg_pool2d(t, f), size=t.shape[-2:], mode="bilinear", align_corners=False)
        out = out + w * (cur if prev is None else cur - prev)
        prev = cur
    return out


def evidence(g, ctx):
    """Explicit two-view estimate of the reflection layer for every pixel Gaussian of both context views.
    Returns R (2, 3, H, W) = positive part of (own colour - colour of the other view at the surface point), and
    evidence maps (2, 9, H, W): R, the log ratio of the depth of the surface point in the other camera to the depth
    the other view predicts there, and for each virtual depth ratio how much better (negative) or worse the other
    view matches at the virtual point than at the surface point."""
    img, c2w, K = ctx["image"][0], ctx["extrinsics"][0], ctx["intrinsics"][0]
    o = c2w[:, :3, 3]
    m = g.means[0].reshape(2, NPIX, 3)
    box = lambda t: F.avg_pool2d(t[None], 5, 1, 2)[0]  # noqa: E731
    Rs, evs = [], []
    for a, b in ((0, 1), (1, 0)):
        w2c = torch.linalg.inv(c2w[b])

        def look(pts, src):
            pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
            uv = pc @ K[b].T
            uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
            ok = ((pc[:, 2] > 0) & (uv > 0).all(-1) & (uv < 1).all(-1)).float().reshape(1, HW, HW)
            samp = F.grid_sample(src[None], (uv * 2 - 1).reshape(1, HW, HW, 2), mode="bilinear", align_corners=False)[0]
            return samp, ok, pc[:, 2].reshape(1, HW, HW)

        A, ok, z = look(m[a], img[b])
        gain = torch.ones((3, 1, 1), device=DEV)
        if ok.sum() >= 500:  # global exposure difference of the two frames is not a reflection
            gain = ((img[a] * ok).sum((1, 2)) / (A * ok).sum((1, 2)).clamp(min=1e-3)).clamp(0.8, 1.25)[:, None, None]
        A = A * gain
        R = (img[a] - A).clamp(min=0) * ok
        z_other = (m[b] @ w2c[:3, :3].T + w2c[:3, 3])[:, 2].reshape(1, HW, HW)
        delta = torch.log(z.clamp(min=1e-3) / look(m[a], z_other)[0].clamp(min=1e-3)).clamp(-1, 1) * ok
        d0 = box((img[a] - A).abs().mean(0, keepdim=True))
        sweep = []
        for r in RATIOS:
            B, okr, _ = look(o[a] + r * (m[a] - o[a]), img[b])
            sweep.append((box((img[a] - B * gain).abs().mean(0, keepdim=True)) - d0) * ok * okr)
        Rs.append(R)
        evs.append(torch.cat([R, delta, *sweep], 0))
    return torch.stack(Rs), torch.stack(evs)


def explicit_x(g, ctx):
    """Inputs of apply() for a per-scene fit of the explicit layer (no adapter)."""
    R, _ = evidence(g, ctx)
    return {"o": ctx["extrinsics"][0][:, :3, 3], "R": R.permute(0, 2, 3, 1).reshape(2 * NPIX, 3)}


class Taps:
    """Captures what the frozen depth predictor computes on the way: matching logits and refinement features."""

    def __init__(self, encoder):
        self.out = {}
        dp = encoder.depth_predictor
        dp.depth_head_lowres.register_forward_hook(lambda m, i, o: self.out.__setitem__("logits", o))
        dp.refine_unet.register_forward_hook(lambda m, i, o: self.out.__setitem__("refine", o))


def adapter_inputs(g, ctx, taps, explicit=False, content=None):
    img, c2w, K = ctx["image"][0], ctx["extrinsics"][0], ctx["intrinsics"][0]
    o = c2w[:, :3, 3]
    m = g.means[0].reshape(2, NPIX, 3)
    u = ((1 / (m - o[:, None]).norm(dim=-1).clamp(min=1e-3) - 0.01) / 0.99).reshape(2, 1, HW, HW)  # inverse distance in [0, 1]
    res = []
    for a, b in ((0, 1), (1, 0)):  # colour of the other view at the projection of each Gaussian, minus the own colour
        w2c = torch.linalg.inv(c2w[b])
        pc = m[a] @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc @ K[b].T
        uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
        ok = ((pc[:, 2] > 0) & (uv > 0).all(-1) & (uv < 1).all(-1)).float().reshape(1, HW, HW)
        samp = F.grid_sample(img[b][None], (uv * 2 - 1).reshape(1, HW, HW, 2), mode="bilinear", align_corners=False)[0]
        res.append(torch.cat([(samp - img[a]) * ok, ok], 0))
    hi = torch.cat([img, torch.stack(res), u, g.opacities[0].reshape(2, 1, HW, HW)], 1)  # 3 + 4 + 1 + 1 channels
    x = {"pdf": F.softmax(taps.out["logits"], 1), "refine": taps.out["refine"], "hi": hi, "u": u, "o": o}
    if explicit:  # the explicit reflection layer and its evidence, 9 more channels
        R, ev = evidence(g, ctx)
        x["hi"], x["R"] = torch.cat([hi, ev], 1), R.permute(0, 2, 3, 1).reshape(2 * NPIX, 3)
    if content is not None:  # explicit reflection layer of a pretrained single-image decomposition: input channel and layer content
        x["hi"], x["R"] = torch.cat([x["hi"], content[:, None]], 1), content_R(content)
    return x


def conv(i, o, k=3, d=1):
    return nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d)


class Adapter(nn.Module):
    def __init__(self, c_ref, kinds, ch=48, c_hi=9):
        super().__init__()
        self.kinds, self.c_hi, self.alpha = list(kinds), c_hi, None  # alpha: frequency window of the full resolution outputs
        self.pdf_in, self.ref_lo, self.ref_hi = conv(128, 32, 1), conv(c_ref, 32, 1), conv(c_ref, 24, 1)
        self.lo = nn.Sequential(conv(65, 64), nn.GELU(), conv(64, 64, d=2), nn.GELU(), conv(64, 64, d=4), nn.GELU(), conv(64, 32), nn.GELU())
        self.hi = nn.Sequential(conv(24 + c_hi + 32, ch), nn.GELU(), conv(ch, ch), nn.GELU())
        self.out_hi = conv(ch, sum(N_HI[k] for k in self.kinds), 1)
        self.out_lo = conv(32, max(1, sum(N_LO[k] for k in self.kinds)), 1)
        for layer in (self.out_hi, self.out_lo):  # the adapter starts as (almost) the identity
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        f_lo = self.lo(torch.cat([self.pdf_in(x["pdf"]), self.ref_lo(F.avg_pool2d(x["refine"], 4)), F.avg_pool2d(x["u"], 4)], 1))
        f_up = F.interpolate(f_lo, scale_factor=4, mode="bilinear", align_corners=False)
        hi = band_limit(self.out_hi(self.hi(torch.cat([self.ref_hi(x["refine"]), x["hi"], f_up], 1))), self.alpha)
        lo = F.interpolate(self.out_lo(f_lo), scale_factor=4, mode="bilinear", align_corners=False)
        flat = lambda t: t.permute(0, 2, 3, 1).reshape(2 * NPIX, -1)  # noqa: E731
        hi, lo, out, ih, il = flat(hi), flat(lo), {}, 0, 0
        for k in self.kinds:
            out[k] = {"hi": hi[:, ih : ih + N_HI[k]], "lo": lo[:, il : il + N_LO[k]]}
            ih, il = ih + N_HI[k], il + N_LO[k]
        return out


class ProjRelu(torch.autograd.Function):
    """max(x, 0) whose gradient also passes where x <= 0 and the loss asks for an increase (projected gradient),
    so that an output that reached zero can come back when it becomes useful."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * ((x > 0) | (grad < 0)).float()


INIT_BIAS = -4.5  # reflected share and lobe amplitude start at about 0.011
GLOW_START = 0.02  # every pixel starts with a reflected radiance of 0.02
VEIL_BIAS = -2.0  # the veil starts with 12 % of the white part of every pixel
XLAY_BIAS = -2.0  # the explicit layer starts with 12 % of the explicit reflection estimate R


def apply(g, x, out):
    """Edits the Gaussians of the frozen model. Returns the new set, the source view of every Gaussian, the lobe and statistics."""
    o = x["o"].repeat_interleave(NPIX, 0)
    means, cov, harm, op = g.means[0], g.covariances[0], g.harmonics[0], g.opacities[0]
    view = torch.arange(2, device=DEV).repeat_interleave(NPIX)
    lobe, stats = None, {}
    if "generic" in out:
        q = out["generic"]["hi"]
        harm = harm.clone()
        harm[:, :, 0] = harm[:, :, 0] + 0.3 * torch.tanh(q[:, :3]) / SH_C0
        op = torch.sigmoid(torch.logit(op.clamp(1e-4, 1 - 1e-4)) + q[:, 3])
        s = torch.exp(0.5 * torch.tanh(q[:, 4]))
        means, cov = o + (means - o) * s[:, None], cov * (s**2)[:, None, None]
        stats["depth_scale"] = s
    if "lobe" in out:
        q, lw = out["lobe"]["hi"], out["lobe"]["lo"]
        s = F.softplus(q + INIT_BIAS)  # amplitude per channel
        kap = 100.0 * torch.exp(3.0 * torch.tanh(lw[:, 2]))  # sharpness 5 to 2000 (half width about 30 to 1.5 degrees)
        w_src = F.normalize(o - means, dim=-1)
        up = torch.tensor([0.0, 1.0, 0.0], device=DEV).expand_as(w_src)
        t1 = F.normalize(torch.cross(w_src, up, dim=-1), dim=-1)
        t2 = torch.cross(w_src, t1, dim=-1)
        ax = F.normalize(w_src + torch.tanh(lw[:, 0:1]) * t1 + torch.tanh(lw[:, 1:2]) * t2, dim=-1)
        lobe = {"s": s, "kap": kap, "ax": ax, "src": (kap * ((w_src * ax).sum(-1) - 1)).exp()}
        stats["lobe_s"] = s.mean(-1)
    if any(k in out for k in LAYERS):
        c = SH_C0 * harm[:, :, 0] + 0.5
        if "xlay" in out:  # explicit layer: the reflected radiance is a gated share of the two-view estimate R
            gate = torch.sigmoid(out["xlay"]["hi"][:, 0] + XLAY_BIAS)
            r = torch.minimum(gate[:, None] * x["R"], 0.9 * c.clamp(min=0))
            beta = r.max(-1).values.clamp(max=0.9)
            mm = 1 + F.softplus(out["xlay"]["lo"][:, 0] + 0.54)  # virtual depth ratio, starts at 2
            c_r = c + (r - beta[:, None] * c) / beta.clamp(min=1e-4)[:, None]
            stats["gate"] = gate
        elif "glow" in out:  # additive low-frequency reflected radiance r: surface keeps c - r, reflected layer carries r
            gate = torch.sigmoid(out["glow"]["hi"][:, 0] + 4.0)  # full resolution gate, starts open
            r = ProjRelu.apply(0.1 * out["glow"]["lo"][:, :3] + GLOW_START) * gate[:, None]
            r = torch.minimum(r, 0.9 * c.clamp(min=0))  # a pixel cannot reflect more light than it shows
            beta = r.max(-1).values.clamp(max=0.9)
            mm = 1 + F.softplus(out["glow"]["lo"][:, 3] + 0.54)  # virtual depth ratio, starts at 2
            c_r = c + (r - beta[:, None] * c) / beta.clamp(min=1e-4)[:, None]
        elif "layer" in out:  # the reflected layer starts as a copy of the pixel colour
            q = out["layer"]["hi"]
            beta = torch.sigmoid(q[:, 0] + INIT_BIAS)  # reflected share
            mm = 1 + F.softplus(out["layer"]["lo"][:, 0] - 0.2)  # virtual depth ratio, starts at 1.6
            c_r = c + c.clamp(min=0.02) * (torch.exp(1.5 * torch.tanh(q[:, 1:4])) - 1)
        else:  # dichromatic start: the reflected layer is a light-coloured veil, the surface keeps the texture
            q = out["veil"]["hi"]
            beta = torch.sigmoid(q[:, 0] + VEIL_BIAS) * c.min(-1).values.clamp(0, 0.9)  # at most the white part of the pixel
            mm = 1 + F.softplus(out["veil"]["lo"][:, 0] + 0.54)  # virtual depth ratio, starts at 2
            c_r = torch.exp(torch.tanh(q[:, 1:4]))  # colour of the reflected light, starts white
        c_s = c - (beta / (1 - beta))[:, None] * (c_r - c)
        a_s = op * (1 - beta)
        a_r = op * beta / (1 - a_s).clamp(min=1e-4)
        h_s, h_r = harm.clone(), torch.zeros_like(harm)
        h_s[:, :, 0], h_r[:, :, 0] = (c_s - 0.5) / SH_C0, (c_r - 0.5) / SH_C0
        means, cov = torch.cat([means, o + (means - o) * mm[:, None]]), torch.cat([cov, cov * (mm**2)[:, None, None]])
        harm, op, view = torch.cat([h_s, h_r]), torch.cat([a_s, a_r]), torch.cat([view, view])
        if lobe is not None:
            z = torch.zeros_like
            lobe = {"s": torch.cat([lobe["s"], z(lobe["s"])]), "kap": lobe["kap"].repeat(2), "ax": lobe["ax"].repeat(2, 1), "src": lobe["src"].repeat(2)}
        stats["beta"], stats["m"] = beta, mm
    return {"g": with_fields(g, means=means[None], covariances=cov[None], harmonics=harm[None], opacities=op[None]), "view": view,
            "lobe": lobe, "stats": stats}


def render_pack(p, tgt, only_view=None):
    """Render the edited Gaussians; only_view keeps the colour contribution of one source view (occlusion unchanged)."""
    g = p["g"]
    if only_view is not None:
        h = g.harmonics.clone()
        other = p["view"] != only_view
        h[0, other] = 0
        h[0, other, :, 0] = -10.0  # the rasteriser adds 0.5 and clamps at 0, so this gives colour 0
        g = with_harmonics(g, h)
    img = render(g, tgt)
    if p["lobe"] is not None:
        lb = p["lobe"]
        w_t = F.normalize(tgt["extrinsics"][0][:, None, :3, 3] - p["g"].means[0][None], dim=-1)  # (V, G, 3)
        col = lb["s"][None] * ((lb["kap"][None] * ((w_t * lb["ax"][None]).sum(-1) - 1)).exp() - lb["src"][None])[..., None]
        if only_view is not None:
            col = col * (p["view"] == only_view)[None, :, None]
        img = img + render_per_view_colors(p["g"], tgt, col.clamp(min=0)) - render_per_view_colors(p["g"], tgt, (-col).clamp(min=0))
    return img


def view_weights(p, tgt):
    v = tgt["extrinsics"].shape[1]
    ind = torch.zeros((v, p["view"].shape[0], 3), device=DEV)
    ind[:, p["view"] == 0, 0] = 1
    ind[:, p["view"] == 1, 1] = 1
    aux = render_per_view_colors(p["g"], tgt, ind)
    return aux[:, 0:1], aux[:, 1:2]


# ---------------------------------------------------------------------------------------------------------- training


def load_train_scenes(root):
    """All frames of the scenes under root at 256 x 256 (same resize and crop as the benchmark), kept in memory."""
    sys.path.insert(0, ".")
    from src.dataset.shims.crop_shim import rescale_and_crop
    from torchvision.transforms import ToTensor
    tt, scenes = ToTensor(), []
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
    targets = sorted(int(t) for t in rng.choice(np.arange(i + 1, i + gap), size=min(3, gap - 1), replace=False))
    return i, i + gap, targets


def train(args, out_dir):
    import lpips
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    scenes = load_train_scenes(PROJ / "datasets/re10k_subset/train")
    val_sc, train_sc = scenes[-4:], scenes[:-4]
    if args.n_train:
        train_sc = train_sc[: args.n_train]
    print(f"{len(train_sc)} training scenes, {len(val_sc)} held-out scenes", flush=True)
    encoder, _ = load_model()
    taps = Taps(encoder)
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    val_rng = np.random.default_rng(1234)
    val_set = [(s, *sample(s, val_rng)) for s in val_sc for _ in range(8)]
    adapter = None

    def forward(sc, i, j, targets):
        nonlocal adapter
        ctx, tgt = make_batch(sc, i, j, targets)
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            x = adapter_inputs(g, ctx, taps, explicit=args.explicit)
            base = render(g, tgt)
        if adapter is None:
            adapter = Adapter(x["refine"].shape[1], args.kinds, c_hi=x["hi"].shape[1]).to(DEV)
            print(f"adapter parameters: {sum(q.numel() for q in adapter.parameters()):,}; refinement feature channels {x['refine'].shape[1]}", flush=True)
        p = apply(g, x, adapter(x))
        return render_pack(p, tgt), base, tgt["image"][0], p

    def validate():
        adapter.eval()
        vb, va = [], []
        with torch.no_grad():
            for s, i, j, targets in val_set:
                pred, base, gt, _ = forward(s, i, j, targets)
                vb.append(psnr_t(gt, base).mean().item())
                va.append(psnr_t(gt, pred).mean().item())
        adapter.train()
        return float(np.mean(vb)), float(np.mean(va))

    forward(val_set[0][0], *val_set[0][1:])  # builds the adapter
    alpha_of = lambda step: min(args.alpha_max, (len(BANDS) - 1) * step / (0.6 * args.steps)) if args.curriculum else None  # noqa: E731
    adapter.alpha = alpha_of(0)
    opt = torch.optim.Adam(adapter.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)
    vb, va = validate()
    print(json.dumps({"step": 0, "val_base": round(vb, 4), "val_adapter": round(va, 4)}), flush=True)
    log, run, t0 = [], {}, time.time()
    for step in range(1, args.steps + 1):
        sc = train_sc[int(rng.integers(len(train_sc)))]
        adapter.alpha = alpha = alpha_of(step)
        pred, base, gt, p = forward(sc, *sample(sc, rng))
        fine = 1.0 if alpha is None else min(max(alpha - (len(BANDS) - 2), 0.0), 1.0)  # LPIPS joins with the finest band
        loss = (band_limit(pred - gt, alpha) ** 2).mean()
        if fine > 0:
            loss = loss + 0.05 * fine * lp(pred.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean()
        if args.beta_reg and "beta" in p["stats"]:
            loss = loss + args.beta_reg * p["stats"]["beta"].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in (("loss", loss.item()), ("base", psnr_t(gt, base).mean().item()), ("adapter", psnr_t(gt, pred).mean().item()),
                         *((k, v.mean().item()) for k, v in p["stats"].items())):
                run.setdefault(k, []).append(v)
            if "beta" in p["stats"]:
                run.setdefault("beta_p99", []).append(torch.quantile(p["stats"]["beta"][::16], 0.99).item())
        if step % 250 == 0 or step == args.steps:
            vb, va = validate()
            rec = {"step": step, "minutes": (time.time() - t0) / 60, **{f"train_{k}": float(np.mean(v)) for k, v in run.items()}, "val_base": vb, "val_adapter": va}
            if alpha is not None:
                rec["alpha"] = float(alpha)
            log.append(rec)
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            run = {}
    torch.save({"state": adapter.state_dict(), "kinds": args.kinds, "c_ref": adapter.ref_hi.in_channels, "log": log, "args": vars(args), "c_hi": adapter.c_hi,
                "alpha": adapter.alpha, "veil_bias": VEIL_BIAS, "glow_start": GLOW_START, "xlay_bias": XLAY_BIAS}, out_dir / "adapter.pt")
    print(f"saved {out_dir / 'adapter.pt'}; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


# -------------------------------------------------------------------------------------------------------- evaluation


def matched_excess(err, gt_u8, region, rest, n_g=10, n_l=10):
    lum = lum_np(gt_u8)
    g = np.hypot(sobel(lum, 0), sobel(lum, 1))
    st = np.digitize(g, np.quantile(g, np.linspace(0, 1, n_g + 1)[1:-1])) * n_l + np.digitize(lum, np.quantile(lum, np.linspace(0, 1, n_l + 1)[1:-1]))
    d, w = [], []
    for k in range(n_g * n_l):
        a, c = region & (st == k), rest & (st == k)
        if a.sum() >= 5 and c.sum() >= 20:
            d.append(err[a].mean() - err[c].mean())
            w.append(a.sum())
    return float(np.average(d, weights=w)) if w else float("nan")


def evaluate(args, out_dir):
    ck = torch.load(out_dir / "adapter.pt", map_location="cpu")
    if "veil_bias" in ck:  # adapters distilled in loop 12 start the layer almost off
        globals()["VEIL_BIAS"] = ck["veil_bias"]
    if "glow_start" in ck:
        globals()["GLOW_START"] = ck["glow_start"]
    if "xlay_bias" in ck:
        globals()["XLAY_BIAS"] = ck["xlay_bias"]
    adapter = Adapter(ck["c_ref"], ck["kinds"], c_hi=ck.get("c_hi", 9)).to(DEV)
    adapter.load_state_dict(ck["state"])
    adapter.eval()
    adapter.alpha = ck.get("alpha")  # a frequency window that was not opened completely stays as trained
    encoder, _ = load_model()
    taps = Taps(encoder)
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    rec, t0 = Recorder(out_dir), time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            content = None
            if ck.get("content"):  # the same detector map the adapter was trained with, here for the context views of the analysis scene
                z = detector_maps(scene, (ck["content"],))[ck["content"]]
                content = torch.tensor(np.stack([z["ctx0"], z["ctx1"]]).astype(np.float32), device=DEV)
            x = adapter_inputs(g, ctx, taps, explicit=ck["args"].get("explicit", False), content=content)
            b = blend_buffers(g, ctx, tgt)
            p = apply(g, x, adapter(x))
            ad, k1 = render_pack(p, tgt), render_pack(p, tgt, only_view=0)
            w1, w2 = view_weights(p, tgt)
            variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]), "ad": ad,
                        "ad_ulr": reweight(k1, ad - k1, w1, w2, w1 + w2, b["w_ulr"])}
            gt, regions, cr = tgt["image"][0], target_regions(scene, meta), context_regions(scene, meta)
            ex0 = {}
            for name, val in p["stats"].items():  # where does the adapter act: non-Lambertian context pixels against the rest
                a = val.reshape(2, HW, HW).cpu().numpy()
                rest_c = ~cr["nl"] & ~cr["lum"]
                ex0[f"{name}_nlnew"] = float(a[cr["nlnew"]].mean()) if cr["nlnew"].any() else ""
                ex0[f"{name}_rest"] = float(a[rest_c].mean()) if rest_c.any() else ""
            extra = []
            for v in range(gt.shape[0]):
                nl, lm = regions[v]["nl"], regions[v]["lum"]
                new, rest = nl & ~binary_dilation(lm, iterations=3), ~binary_dilation(nl | lm, iterations=12)
                ok = new.sum() >= 150 and rest.sum() >= 500
                ex = dict(ex0)
                for name, img in variants.items():
                    err = (img[v].clamp(0, 1) - gt[v]).abs().mean(0).cpu().numpy()
                    ex[f"mx_{name}"] = matched_excess(err, meta["target_gt_u8"][v], new, rest) if ok else ""
                extra.append(ex)
            rec.add(scene, meta, gt, variants, regions, extra=extra)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    summarize(out_dir)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def summarize(out_dir):
    """Scene-level means with 95 % bootstrap intervals: image PSNR, region PSNR, matched excess, adapter statistics."""
    rows = list(csv.DictReader(open(out_dir / "targets.csv")))
    reg = list(csv.DictReader(open(out_dir / "regions.csv")))
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"))}
    names = [k[5:] for k in rows[0] if k.startswith("psnr_")]
    rng, lines = np.random.default_rng(0), []

    def ci(a):
        bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
        return f"{a.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}), better in {100 * np.mean(a > 0):.0f} %"

    for grp in ("random", "outlier"):
        sc = sorted({r["scene"] for r in rows if origin.get(r["scene"]) == grp})
        if not sc:
            continue
        lines.append(f"=== {grp}-origin scenes (n = {len(sc)}) ===")

        def per_scene(key, rs=rows):
            acc = {}
            for r in rs:
                if r["scene"] in acc or origin.get(r["scene"]) == grp:
                    if r[key] not in ("", "nan"):
                        acc.setdefault(r["scene"], []).append(float(r[key]))
            return {s: float(np.mean(v)) for s, v in acc.items()}

        base = per_scene("psnr_base")
        lines.append("[image PSNR, difference to base]")
        for n in names[1:]:
            d = per_scene(f"psnr_{n}")
            lines.append(f"  {n:7s} {np.mean(list(d.values())):.3f}  {ci(np.array([d[s] - base[s] for s in sc]))}")
        for region in ("nlnew", "lum", "rest"):  # region PSNR from summed squared error per scene
            sse, cnt = {}, {}
            for r in reg:
                if r["region"] == region and origin.get(r["scene"]) == grp:
                    k = (r["scene"], r["variant"])
                    sse[k], cnt[k] = sse.get(k, 0) + float(r["sse"]), cnt.get(k, 0) + int(r["n"])
            ps = {k: -10 * np.log10(max(sse[k] / cnt[k], 1e-10)) for k in sse if cnt[k] >= 500}
            ss = [s for s in sc if (s, "base") in ps]
            lines.append(f"[region {region}: PSNR difference to base, {len(ss)} scenes, base {np.mean([ps[(s, 'base')] for s in ss]):.3f}]")
            for n in names[1:]:
                lines.append(f"  {n:7s} {ci(np.array([ps[(s, n)] - ps[(s, 'base')] for s in ss]))}")
        mb = per_scene("mx_base")
        ss = [s for s in sc if s in mb]
        lines.append(f"[matched excess of |error| in the unsaturated non-Lambertian region, {len(ss)} scenes; negative change = smaller excess]")
        lines.append(f"  base    {np.mean([mb[s] for s in ss]):+.5f}")
        for n in names[1:]:
            d = per_scene(f"mx_{n}")
            a = np.array([d[s] - mb[s] for s in ss])
            bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
            lines.append(f"  {n:7s} {np.mean([d[s] for s in ss]):+.5f}  change {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to {np.quantile(bs, 0.975):+.5f}), "
                         f"{100 * a.mean() / np.mean([mb[s] for s in ss]):+.1f} %")
        for key in [k for k in rows[0] if k.endswith("_nlnew") and not k.startswith(("psnr", "mx"))]:
            a, c = per_scene(key), per_scene(key[:-6] + "_rest")
            ss = [s for s in sc if s in a and s in c]
            lines.append(f"[adapter output {key[:-6]}: mean over non-Lambertian context pixels {np.mean([a[s] for s in ss]):.4f}, over the rest {np.mean([c[s] for s in ss]):.4f}, "
                         f"larger in non-Lambertian pixels in {100 * np.mean([a[s] > c[s] for s in ss]):.0f} % of scenes]")
    print("\n".join(lines))
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "summarize"])
    ap.add_argument("out_dir")
    ap.add_argument("--kinds", nargs="+", default=["layer"], choices=list(N_HI))
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta_reg", type=float, default=0.0)
    ap.add_argument("--explicit", action="store_true", help="give the adapter the explicit two-view reflection estimate and its evidence")
    ap.add_argument("--curriculum", action="store_true", help="open the spatial frequencies of the outputs and of the loss from coarse to fine")
    ap.add_argument("--alpha_max", type=float, default=5.0, help="stop the frequency window here (5 = all bands)")
    ap.add_argument("--xlay_bias", type=float, default=XLAY_BIAS)
    ap.add_argument("--veil_bias", type=float, default=VEIL_BIAS)
    ap.add_argument("--glow_start", type=float, default=GLOW_START)
    ap.add_argument("--n_train", type=int, default=0, help="use only the first N training scenes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = Path(a.out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    XLAY_BIAS, VEIL_BIAS, GLOW_START = a.xlay_bias, a.veil_bias, a.glow_start
    {"train": train, "eval": evaluate}[a.mode](a, od) if a.mode != "summarize" else summarize(od)
