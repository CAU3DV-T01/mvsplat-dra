"""Loop 14: Deferred Reflection Adapter (DRA) on the frozen MVSplat (2026-12-09).

Why this design (what loops 1 to 13 ruled out)
  * Every adapter of loops 9 to 13 edited the Gaussians of the context views without knowing the target camera, and
    every one of them collapsed to the identity or lost PSNR. The only intervention that helped used the target camera
    (the angular rule of loop 1, +0.37 dB on the full RE10K test set). A context-only edit has to compete with a frozen
    model that was trained for exactly that job on 67 k scenes; the target camera is new information.
  * 3DGS-DR (SIGGRAPH 2024) reports the same pattern for reflections in 3DGS: shading the reflection per Gaussian is
    unstable, deferring it to screen space (C' = (1 - R) C_d + R E) fixes it. DeferredGS and RGS-DR follow the same
    route. DRA moves the reflection term of loops 9 to 13 from the Gaussians to the target image.
  * The reflection layer of NeRFReN (I = I_t + beta I_r) and of two-layer IBR (Sinha et al. 2012) sits at a virtual depth
    behind the surface. Seen from the target, the reflected (or transmitted, for glass) point lies on the same target ray
    at m times the surface distance; its colour in a context view is a lookup at the projection of that point. Loop 10
    showed that this layer works when its gate is fitted per scene (-28 % excess error), and loop 13 that the gate
    cannot be predicted from the context views alone. DRA predicts the gate at the target view, where the two views and
    the virtual points can be compared directly.
  * Ref-NeRF and GaussianShader condition the specular term on the reflected direction and the normal, not on the raw
    viewing direction. DRA gives the network the normal of the rendered depth, the reflected target ray and the cosine
    (Fresnel) terms of the target and both context rays.
  * Loops 9 to 13 trained on 35 scenes. DRA can train on thousands (see 'cache').

Model (per target pixel; everything except the small U-Net comes from the frozen model and the two context images)
  transmitted / Lambertian part:  C_T = reweight(K_1, K_2, W_1, W_2, A, w),  w = sigmoid(logit(w_ulr) + dl)
  reflected part:                 E   = sum_k pi_k F_k + 0.5 tanh(rho),   candidates F_k: C_T, the two context colours at
                                        the surface point, and (R features only) at the virtual points m = 1.5, 2.5, 4
  output:                         C   = C_T + beta (E - C_T)
  The U-Net (about 0.5 M parameters) predicts dl, beta, pi (softmax over valid candidates) and rho. At the start dl = 0,
  pi is uniform and beta = sigmoid(-4) = 0.018, so DRA starts at the angular rule. A small L1 penalty on beta keeps the
  reflection map sparse; beta is a label-free reflection-strength map that is compared with the detector regions.

Features
  L  ('Lambertian' ablation, 25 channels): per-view colour and share of the joint render, accumulated alpha, angular
     weight and angles, depth disagreement of the two views, the angular render, log depth, the colours of both context
     images at the surface point (direct lookup, sharper than the splats) and their disagreement.
  R  (DRA, 61 channels): L plus the reflection geometry (normal, reflected target ray, cosines of the target and the two
     context rays with the normal) and the virtual-layer lookups at m = 1.5, 2.5, 4 with their validity and two-view
     disagreement. The ablation L vs R removes exactly the reflection-specific part (geometry + virtual layer); data,
     network size, loss and steps are the same.

Data (see the final report for the statement of this change)
  --source test    RE10K test scenes that are NOT among the 483 analysis scenes and whose key has even parity
                   (int(key[-8:], 16) % 2 == 0). The analysis scenes and every odd-parity scene are never used for
                   training; 'fulltest' evaluates on the odd-parity scenes of the official index.
  --source subset  the 39 RE10K training scenes of loops 3 to 13 (data-scale ablation).

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis); the runs of the final report are in scripts/chain_final.sh
(DRA-R, dra_F) and scripts/chain_ablate.sh (DRA-L, dra_FL):
  python ../analysis/nl_dra.py cache    ../outputs/nl_methods/dra_cache_test --source test [--max_scenes 3000 --per_scene 3]
  python ../analysis/nl_dra.py maps     ../outputs/nl_methods/dra_maps                 Marigold maps of the held-out targets
  python ../analysis/nl_dra.py train    ../outputs/nl_methods/dra_FL --cache ../outputs/nl_methods/dra_cache_test --feats L --steps 40000
                                        --mask_holes --sel_ce 0.01 --sel_bce 0 --sel_patch 15 --aug     (DRA-R: --feats R)
  python ../analysis/nl_dra.py eval     ../outputs/nl_methods/dra_FL [--limit N]       held-out scenes (odd parity, official
                                                                                       index): summary.txt, targets.csv, regions.csv
  python ../analysis/nl_dra.py eval483  ../outputs/nl_methods/dra_R [--limit N]        483 analysis scenes of loops 1 to 13
  python ../analysis/nl_dra.py fulltest ../outputs/nl_methods/dra_R [--limit N]        held-out half through MVSplat's test loader
  python ../analysis/nl_dra.py profile  ../outputs/nl_methods/dra_R [--limit 40]       time and peak memory per scene
  python ../analysis/nl_dra.py panels   ../outputs/nl_methods/dra_R                    qualitative figure
  python ../analysis/nl_dra.py curves   ../outputs/nl_methods/dra_R ../outputs/nl_methods/dra_L   validation curves
  python ../analysis/nl_dra.py compare  ../outputs/nl_methods/dra_R ../outputs/nl_methods/dra_L   paired R - L (key ablation)
"""

import argparse
import csv
import json
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nl_common import (DEV, EPS_W, HW, PROJ, Recorder, blend_buffers, load_model, load_scene, psnr_t, render, reweight,
                       scenes_all, target_regions)

RATIOS_V = (1.5, 2.5, 4.0)  # virtual depth ratios of the reflection layer (loop 5.4: median 1.67, quartiles 1.42 to 2.48)
BETA_BIAS = -4.0
N_L = 25
N_R = N_L + 9 + 9 * len(RATIOS_V)
# feats S: per target pixel depth search. Colours of both context images at multiples m of the rendered depth, patch cost
# |c1 - c2| (7 x 7 mean; an invalid lookup costs PS_TAU), soft-min over m -> one more candidate colour (12/9)
RATIOS_S = (0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0)
PS_TAU, PS_T, PS_K = 0.3, 0.02, 7
N_S = N_R + len(RATIOS_S) + 5
N_P = N_R + 3  # R + the pull-push hole fill (12/9)
N_D = N_R + 5 + 2 * len(RATIOS_V)  # R + the two-layer (diffuse + reflection) decomposition (12/9)
# the team's representative failure cases (mvsplat_viewer g0_reference / g5_diagnostic), in the team's priority order;
# never used for training from 12/9 on
CASES = ("26245c3bf975cb44:123", "5206d9e5172df68f:56", "eaa1d6038da0dcd2:242", "5019141f04d70770:96",
         "53b1b930bfa3659f:84", "a0dda4b2ec17cde1:73", "ff20a3e943ea6d63:122", "b56b799c550929c9:38",
         "0190fe72a727c853:74", "44be029ec85609c5:74", "a9aa153e56d42a24:158", "d8107498918cb3ee:146")  # 4 added 12/9
CASE_KEYS = {c.split(":")[0] for c in CASES}
ANCHORS = ("5206d9e5172df68f:56", "eaa1d6038da0dcd2:242")  # the team's reference targets (window table, bedroom floor)


def train_half(key):
    """Scene-disjoint partition of the RE10K test set used by --source test (independent of nl_common.split_of)."""
    return int(key[-8:], 16) % 2 == 0


# ---------------------------------------------------------------------------------------------------- geometry buffer


def fetch(img, c2w, K, X):
    """Colour of the context image img (3, H, W) at the projection of world points X (V, P, 3); (V, 3, H, W) and validity."""
    w2c = torch.linalg.inv(c2w)
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    uvw = pc @ K.T
    uv = uvw[..., :2] / uvw[..., 2:3].clamp(min=1e-6)
    ok = (pc[..., 2] > 1e-3) & (uv > 0).all(-1) & (uv < 1).all(-1)
    V = X.shape[0]
    grid = (uv.clamp(-1, 2) * 2 - 1).reshape(V, HW, HW, 2)
    s = F.grid_sample(img[None].expand(V, -1, -1, -1), grid, mode="bilinear", padding_mode="border", align_corners=False)
    okf = ok.float().reshape(V, 1, HW, HW)
    return s * okf, okf


def pull_push(col, a, levels=8):
    """Gortler et al. 1996 (Lumigraph) pull-push: col (V, 3, H, W) premultiplied by the coverage a (V, 1, H, W); returns an
    un-premultiplied image whose poorly covered pixels hold a smooth extension of the covered neighbourhood."""
    pc, pa = [col], [a.clamp(0, 1)]
    for _ in range(levels):
        pc.append(F.avg_pool2d(pc[-1], 2))
        pa.append(F.avg_pool2d(pa[-1], 2))
    c = pc[-1] / pa[-1].clamp(min=1e-6)
    for lv in range(levels - 1, -1, -1):
        up = F.interpolate(c, size=pc[lv].shape[-2:], mode="bilinear", align_corners=False)
        wl = (4 * pa[lv]).clamp(max=1)  # a cell at least 25 % covered keeps its own average colour
        c = wl * pc[lv] / pa[lv].clamp(min=1e-6) + (1 - wl) * up
    return c


def fill_pp(b, img=None):
    """Render composited over its pull-push background: unchanged where covered, smooth fill in holes (training-free)."""
    img = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]) if img is None else img
    return img + (1 - b["A"]).clamp(0, 1) * pull_push(img, b["A"])


def two_layer(b, ctx, cons_tol=0.05):
    """Diffuse / view-dependent split of each context image (12/9). Every context pixel's 3D point (the Gaussian centre of
    the frozen model) is projected into the other context; where that view sees the same point (depth test), a specular
    or reflected component only adds light, so the per-channel minimum of the two observations (after a global exposure
    match) estimates the view-independent layer D, and S = I - D >= 0 the view-dependent layer (highlights, reflections).
    Pixels without a consistent second observation keep D = I, S = 0. Returns D, S (2, 3, H, W) and the consistency mask."""
    cimg, cc2w, cK, Xc = ctx["image"][0], ctx["extrinsics"][0], ctx["intrinsics"][0], b["ctx_means"]
    w2c = torch.linalg.inv(cc2w)
    zown = [(Xc[v] @ w2c[v, :3, :3].T + w2c[v, :3, 3])[:, 2].reshape(1, HW, HW) for v in (0, 1)]
    Ds, Ss, Cs = [], [], []
    for v in (0, 1):
        o = 1 - v
        zp = (Xc[v] @ w2c[o, :3, :3].T + w2c[o, :3, 3])[:, 2].reshape(1, 1, HW, HW)
        s_o, ok_o = fetch(torch.cat([cimg[o], zown[o]], 0), cc2w[o], cK[o], Xc[v][None])
        cons = ok_o * ((s_o[:, 3:4] - zp).abs() < cons_tol * zp.clamp(min=1e-3)).float()
        Iv, Io = cimg[v][None], s_o[:, :3]
        m = cons[0, 0] > 0
        if m.sum() > 1000:
            ratio = (Iv[0][:, m].median(1).values / Io[0][:, m].median(1).values.clamp(min=1e-3)).clamp(0.5, 2)
            Io = Io * ratio.view(1, 3, 1, 1)
        Dv = torch.where(cons > 0, torch.minimum(Iv, Io), Iv)
        Ds.append(Dv[0])
        Ss.append((Iv - Dv)[0])
        Cs.append(cons[0])
    return torch.stack(Ds), torch.stack(Ss), torch.stack(Cs)


def gbuffer(b, ctx, tgt, feats="R"):
    """Inputs of the adapter at the target view. Returns features (V, C, H, W), the candidate colours (list of
    (V, 3, H, W), without C_T), their validity (V, K, H, W) with a leading channel of ones for C_T, and the number of
    candidates (C_T included) that are not virtual-layer lookups."""
    V = b["A"].shape[0]
    z = torch.zeros_like(b["A"])
    valid = ((b["A"] > 0.05) & (b["depth"] > 0.5)).float()
    depth = b["depth"] * valid
    Kt, c2w = tgt["intrinsics"][0], tgt["extrinsics"][0]
    g1 = (torch.arange(HW, device=DEV) + 0.5) / HW
    ys, xs = torch.meshgrid(g1, g1, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    ray_c = torch.einsum("vij,pj->vpi", torch.linalg.inv(Kt), pix)  # camera rays with z = 1
    Pc = ray_c * depth.reshape(V, -1, 1)
    X = torch.einsum("vij,vpj->vpi", c2w[:, :3, :3], Pc) + c2w[:, None, :3, 3]
    o_t = c2w[:, :3, 3]
    img = lambda t: t.reshape(V, HW, HW, -1).permute(0, 3, 1, 2)  # noqa: E731
    cimg, cc2w, cK = ctx["image"][0], ctx["extrinsics"][0], ctx["intrinsics"][0]

    m1 = torch.where(b["W1"] > EPS_W, b["K1"] / b["W1"].clamp(min=EPS_W), torch.zeros_like(b["K1"]))
    m2 = torch.where(b["W2"] > EPS_W, b["K2"] / b["W2"].clamp(min=EPS_W), torch.zeros_like(b["K2"]))
    s1 = b["W1"] / b["A"].clamp(min=EPS_W)
    dz = torch.where((b["z1"] > 0) & (b["z2"] > 0), ((b["z1"] - b["z2"]) / b["depth"].clamp(min=1e-3)).clamp(-1, 1), z)
    ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
    logd = torch.log10(b["depth"].clamp(1, 100)) / 2 * valid
    F1, ok1 = fetch(cimg[0], cc2w[0], cK[0], X)
    F2, ok2 = fetch(cimg[1], cc2w[1], cK[1], X)
    ok1, ok2 = ok1 * valid, ok2 * valid
    F1, F2 = F1 * ok1, F2 * ok2
    cons = (F1 - F2).abs().mean(1, keepdim=True) * ok1 * ok2
    x = [m1, m2, s1, b["A"], b["w_ulr"], b["th1"] * 5, b["th2"] * 5, dz, ulr, logd, F1, F2, ok1, ok2, cons]
    cands, oks = [F1, F2], [torch.ones_like(ok1), ok1, ok2]
    n_keep = 3
    if feats in ("R", "S", "P", "D"):
        P = F.avg_pool2d(img(Pc), 3, 1, 1, count_include_pad=False)
        dx = F.pad(P[..., :, 2:] - P[..., :, :-2], (1, 1, 0, 0), mode="replicate")
        dy = F.pad(P[..., 2:, :] - P[..., :-2, :], (0, 0, 1, 1), mode="replicate")
        n = F.normalize(torch.cross(dx, dy, dim=1), dim=1)
        d = F.normalize(img(ray_c), dim=1)
        n = torch.where((n * d).sum(1, keepdim=True) > 0, -n, n)
        cos_t = (-(n * d).sum(1, keepdim=True)).clamp(0, 1)
        r = d - 2 * (d * n).sum(1, keepdim=True) * n  # reflected target ray, camera frame
        n_w = torch.einsum("vij,vjhw->vihw", c2w[:, :3, :3], n)
        Xi = img(X)
        cos_c = [(-(F.normalize(Xi - cc2w[v, :3, 3][None, :, None, None], dim=1) * n_w).sum(1, keepdim=True)).clamp(-1, 1)
                 for v in (0, 1)]
        x += [n * valid, cos_t * valid, cos_c[0] * valid, cos_c[1] * valid, r * valid]
        for m in RATIOS_V:
            Xm = o_t[:, None] + m * (X - o_t[:, None])
            G1, q1 = fetch(cimg[0], cc2w[0], cK[0], Xm)
            G2, q2 = fetch(cimg[1], cc2w[1], cK[1], Xm)
            q1, q2 = q1 * valid, q2 * valid
            G1, G2 = G1 * q1, G2 * q2
            x += [G1, G2, q1, q2, (G1 - G2).abs().mean(1, keepdim=True) * q1 * q2]
            cands += [G1, G2]
            oks += [q1, q2]
    if feats == "S":
        costs, cols, w = [], [], b["w_ulr"]
        for m in RATIOS_S:
            Xm = o_t[:, None] + m * (X - o_t[:, None])
            G1, q1 = fetch(cimg[0], cc2w[0], cK[0], Xm)
            G2, q2 = fetch(cimg[1], cc2w[1], cK[1], Xm)
            both = q1 * q2 * valid
            c = (G1 - G2).abs().mean(1, keepdim=True) * both + PS_TAU * (1 - both)
            costs.append(F.avg_pool2d(c, PS_K, 1, PS_K // 2, count_include_pad=False))
            cols.append((w * G1 + (1 - w) * G2) * both)
        cv = torch.cat(costs, 1)  # (V, M, H, W)
        p = torch.softmax(-cv / PS_T, 1)
        cmin = cv.min(1, keepdim=True).values
        ok_ps = (cmin < 0.5 * PS_TAU).float() * valid
        Cps = (p[:, :, None] * torch.stack(cols, 1)).sum(1) * ok_ps
        logm = (p * torch.log(torch.tensor(RATIOS_S, device=cv.device)).view(1, -1, 1, 1)).sum(1, keepdim=True)
        x += [cv * 5, Cps, cmin * 5, logm * ok_ps]
        cands.append(Cps)
        oks.append(ok_ps)
    if feats == "D":  # two-layer candidates: view-independent layer on the surface + view-dependent layer at a virtual depth
        Dc, Sc, _ = two_layer(b, ctx)
        D1, _ = fetch(Dc[0], cc2w[0], cK[0], X)
        D2, _ = fetch(Dc[1], cc2w[1], cK[1], X)
        w = b["w_ulr"]
        okd = ((ok1 + ok2) > 0).float()
        Dsurf = (D1 * ok1 * w + D2 * ok2 * (1 - w)) / (ok1 * w + ok2 * (1 - w)).clamp(min=1e-6) * okd
        x += [Dsurf, (F1 - D1 * ok1).mean(1, keepdim=True), (F2 - D2 * ok2).mean(1, keepdim=True)]
        cands.append(Dsurf)
        oks.append(okd)
        for m in RATIOS_V:
            Xm = o_t[:, None] + m * (X - o_t[:, None])
            S1, q1 = fetch(Sc[0], cc2w[0], cK[0], Xm)
            S2, q2 = fetch(Sc[1], cc2w[1], cK[1], Xm)
            q1, q2 = q1 * okd, q2 * okd
            x += [S1.mean(1, keepdim=True) * q1, S2.mean(1, keepdim=True) * q2]
            cands += [Dsurf + S1 * q1, Dsurf + S2 * q2]
            oks += [q1, q2]
    if feats == "P":  # the ULR image composited over its pull-push background, as one more candidate
        Cpp = fill_pp(b, ulr)
        x += [Cpp]
        cands.append(Cpp)
        oks.append(torch.ones_like(ok1))
    return torch.cat(x, 1).clamp(-4, 4), cands, torch.cat(oks, 1), n_keep


class UNet(nn.Module):
    def __init__(self, cin, cout, ch=32, gain=False, deep=False):
        super().__init__()
        # GroupNorm in every block: without it the R run's activations grew to ~1e5 within 500 steps (lr 1e-3), the
        # sigmoid / softmax heads saturated and training stopped (12/9 H100 run, logs/dra_R_nogn.log)
        c = lambda i, o, s=1: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.GELU())  # noqa: E731
        self.e1 = nn.Sequential(c(cin, ch), c(ch, ch))
        self.e2 = nn.Sequential(c(ch, 2 * ch, 2), c(2 * ch, 2 * ch))
        self.e3 = nn.Sequential(c(2 * ch, 3 * ch, 2), c(3 * ch, 3 * ch), c(3 * ch, 3 * ch))
        self.d2 = nn.Sequential(c(5 * ch, 2 * ch), c(2 * ch, 2 * ch))
        # optional 4th level (stride 8, 12/9): receptive field ~ 2 x larger, for highlights that move far between views
        self.e4 = nn.Sequential(c(3 * ch, 4 * ch, 2), c(4 * ch, 4 * ch), c(4 * ch, 4 * ch)) if deep else None
        self.d3 = nn.Sequential(c(7 * ch, 3 * ch), c(3 * ch, 3 * ch)) if deep else None
        self.d1 = nn.Sequential(c(3 * ch, ch), c(ch, ch))
        self.out = nn.Conv2d(ch, cout, 3, 1, 1)
        nn.init.zeros_(self.out.weight)  # starts at the angular rule
        nn.init.zeros_(self.out.bias)
        # optional global exposure head (12/9): 9 log gains per target (context view 1, view 2, output; RGB) from pooled
        # bottleneck and input features; appended to the output as constant channels so every caller of compose() gets them
        self.gain = nn.Linear(3 * ch + cin, 9) if gain else None
        if gain:
            nn.init.zeros_(self.gain.weight)
            nn.init.zeros_(self.gain.bias)

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        if self.e4 is not None:
            f3 = self.d3(torch.cat([F.interpolate(self.e4(f3), size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], 1))
        u2 = self.d2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], 1))
        o = self.out(u1)
        if self.gain is not None:
            gam = 0.3 * torch.tanh(self.gain(torch.cat([f3.mean((2, 3)), x.mean((2, 3))], 1)))
            o = torch.cat([o, gam[:, :, None, None].expand(-1, -1, *o.shape[-2:])], 1)
        return o


def n_out(feats):
    k = 3 if feats == "L" else 3 + 2 * len(RATIOS_V) + (1 if feats in ("S", "P") else 0) + (1 + 2 * len(RATIOS_V) if feats == "D" else 0)
    return 2 + k + 3


def n_in(feats):
    return {"L": N_L, "R": N_R, "S": N_S, "P": N_P, "D": N_D}[feats]


def compose(o, b, cands, oks, n_keep=None):
    """Output colour of DRA. n_keep < number of candidates drops the virtual-layer candidates (test-time diagnostic)."""
    k = oks.shape[1]
    w0 = b["w_ulr"].clamp(1e-4, 1 - 1e-4)  # wide clamp: at the start w equals the angular weight, also next to a context camera
    w = torch.sigmoid(torch.log(w0 / (1 - w0)) + o[:, 0:1])
    K1, K2, et = b["K1"], b["K2"], None
    if o.shape[1] >= 5 + k + 9:  # exposure head: per-view gains on everything taken from that view, then an output gain
        gam = o[:, 5 + k:14 + k, 0, 0].exp()[..., None, None]
        e1, e2, et = gam[:, 0:3], gam[:, 3:6], gam[:, 6:9]
        K1, K2 = K1 * e1, K2 * e2
        mix = (e1 * e2).sqrt()
        cands = [c * (mix if (len(cands) % 2 == 1 and i == len(cands) - 1) else (e1 if i % 2 == 0 else e2)) for i, c in enumerate(cands)]
    CT = reweight(K1, K2, b["W1"], b["W2"], b["A"], w)
    beta = torch.sigmoid(o[:, 1:2] + BETA_BIAS)
    if n_keep is not None and n_keep < k:
        oks = torch.cat([oks[:, :n_keep], torch.zeros_like(oks[:, n_keep:])], 1)
    logits = o[:, 2:2 + k] + torch.log(oks.clamp(min=1e-6))
    pi = torch.softmax(logits, 1)
    stack = torch.stack([CT] + list(cands), 1)  # (V, K, 3, H, W)
    E = (pi[:, :, None] * stack).sum(1) + 0.5 * torch.tanh(o[:, 2 + k:5 + k])
    C = CT + beta * (E - CT)
    if et is not None:
        C = C * et
    nv = 3 + 2 * len(RATIOS_V)
    virt = beta * pi[:, 3:nv].sum(1, keepdim=True) if k > 3 else torch.zeros_like(beta)
    ps = beta * pi[:, nv:].sum(1, keepdim=True) if k > nv else torch.zeros_like(beta)
    return C, {"CT": CT, "beta": beta, "w": w, "pi": pi, "virt": virt, "ps": ps, "logits": logits, "beta_logit": o[:, 1:2] + BETA_BIAS,
               "stack": stack, "oks": oks}


def load_net(out_dir):
    ck = torch.load(Path(out_dir) / "dra.pt", map_location="cpu")
    net = UNet(ck["cin"], ck["cout"], ch=ck.get("ch", 32), gain=ck.get("gain", False), deep=ck.get("deep", False)).to(DEV)
    net.load_state_dict(ck["state"])
    return net.eval(), ck


def run_dra(net, feats, g, ctx, tgt):
    b = blend_buffers(g, ctx, tgt)
    x, cands, oks, n_keep = gbuffer(b, ctx, tgt, feats)
    o = net(x)
    C, aux = compose(o, b, cands, oks)
    return C, aux, b, (o, cands, oks, n_keep)


# -------------------------------------------------------------------------------------------------------- cache


def sample_frames(n, rng):
    gap = int(rng.integers(45, min(135, n - 1) + 1))
    i = int(rng.integers(0, n - gap))
    t = sorted(int(q) for q in rng.choice(np.arange(i + 1, i + gap), size=3, replace=False))
    return [i, i + gap, *t]


def build_cache(args, out):
    """Pre-decodes (2 context + 3 target) frames per sample at 256 x 256, same resize and crop as the benchmark."""
    from PIL import Image
    sys.path.insert(0, ".")
    from src.dataset.shims.crop_shim import rescale_and_crop
    from torchvision.transforms import ToTensor
    tt, rng = ToTensor(), np.random.default_rng(args.seed)
    analysis = set(scenes_all())
    root = PROJ / ("datasets/re10k/test" if args.source == "test" else "datasets/re10k_subset/train")
    keep = (lambda key: key not in analysis and train_half(key)) if args.source == "test" else (lambda key: True)
    cap = args.max_scenes * args.per_scene
    frames = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype=np.uint8, shape=(cap, 5, 3, HW, HW))
    Ks, C2Ws, keys, fidx, n, ns, t0 = [], [], [], [], 0, 0, time.time()
    for chunk in sorted(root.glob("*.torch")):
        for ex in torch.load(chunk):
            if ns >= args.max_scenes or not keep(ex["key"]) or ex["cameras"].shape[0] < 47:
                continue
            poses = ex["cameras"]
            m = poses.shape[0]
            K = torch.eye(3).repeat(m, 1, 1)
            K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = poses[:, 0], poses[:, 1], poses[:, 2], poses[:, 3]
            w2c = torch.eye(4).repeat(m, 1, 1)
            w2c[:, :3] = poses[:, 6:].reshape(m, 3, 4)
            c2w = torch.linalg.inv(w2c)
            samples = ex.get("dra_samples") or [sample_frames(m, rng) for _ in range(args.per_scene)]  # slim chunks carry their samples
            for idx in samples[: args.per_scene]:
                imgs = torch.stack([tt(Image.open(BytesIO(ex["images"][q].numpy().tobytes())).convert("RGB")) for q in idx])
                imgs, Kc = rescale_and_crop(imgs, K[idx], (HW, HW))
                frames[n] = (imgs * 255).round().clamp(0, 255).to(torch.uint8).numpy()
                Ks.append(Kc.numpy())
                C2Ws.append(c2w[idx].numpy())
                keys.append(ex["key"])
                fidx.append(idx)
                n += 1
            ns += 1
            if ns % 250 == 0:
                print(f"{ns} scenes, {n} samples, {(time.time() - t0) / 60:.1f} min", flush=True)
        if ns >= args.max_scenes:
            break
    frames.flush()
    np.savez(out / "meta.npz", K=np.stack(Ks).astype(np.float32), c2w=np.stack(C2Ws).astype(np.float32), keys=np.array(keys),
             fidx=np.array(fidx), n=n, source=args.source)
    print(f"cache: {ns} scenes, {n} samples in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


def cache_batch(frames, meta, i, swap=False, flip=False):
    """One cached sample. Augmentations (12/9, training only): swap = exchange the two context views; flip = mirror the
    whole scene in x (world point X -> M X, M = diag(-1, 1, 1)): images flip horizontally, c2w -> M c2w M (still a
    rotation), normalised principal point cx -> 1 - cx and skew -> -skew, which is exactly the camera of the mirrored scene."""
    f = torch.from_numpy(np.ascontiguousarray(frames[i])).to(DEV).float() / 255
    K, c2w = torch.from_numpy(meta["K"][i]).to(DEV), torch.from_numpy(meta["c2w"][i]).to(DEV)
    if flip:
        f = f.flip(-1)
        m = torch.tensor([-1.0, 1.0, 1.0, 1.0], device=DEV, dtype=c2w.dtype)
        c2w = c2w * (m[:, None] * m[None, :])  # = M c2w M as exact sign flips (a TF32 matmul broke det(R) = 1)
        K = K.clone()
        K[:, 0, 2] = 1 - K[:, 0, 2]
        K[:, 0, 1] = -K[:, 0, 1]
    if swap:
        order = torch.tensor([1, 0, 2, 3, 4], device=DEV)
        f, K, c2w = f[order], K[order], c2w[order]
    one = lambda s, n: torch.full((1, n), 1.0 if s == "near" else 100.0, device=DEV)  # noqa: E731
    ctx = {"image": f[None, :2], "extrinsics": c2w[None, :2], "intrinsics": K[None, :2], "near": one("near", 2), "far": one("far", 2)}
    tgt = {"image": f[None, 2:], "extrinsics": c2w[None, 2:], "intrinsics": K[None, 2:], "near": one("near", 3), "far": one("far", 3)}
    return ctx, tgt


# -------------------------------------------------------------------------------------------------------- training


def train(args, out):
    import lpips
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cdir = Path(args.cache).resolve()
    frames = np.load(cdir / "frames.npy", mmap_mode="r")
    meta = dict(np.load(cdir / "meta.npz"))
    n = int(meta["n"])
    keys = meta["keys"][:n]
    uk = list(dict.fromkeys(keys.tolist()))
    val_keys = set(uk[-args.n_val:])
    val_idx = [i for i in range(n) if keys[i] in val_keys][: args.n_val]
    tr_idx = np.array([i for i in range(n) if keys[i] not in val_keys and keys[i] not in CASE_KEYS])
    if args.n_train_scenes:  # data-scale ablation on the same cache
        tk = set(uk[: args.n_train_scenes])
        tr_idx = np.array([i for i in tr_idx if keys[i] in tk])
    print(f"{len(tr_idx)} training samples from {len(set(keys[tr_idx].tolist()))} scenes, {len(val_idx)} validation samples", flush=True)
    encoder, _ = load_model()
    cin, cout = n_in(args.feats), n_out(args.feats)
    net = UNet(cin, cout, ch=args.ch, gain=args.gain, deep=args.deep).to(DEV)
    print(f"DRA ({args.feats}, ch {args.ch}, gain head {args.gain}, selection CE {args.sel_ce}): {sum(p.numel() for p in net.parameters()):,} parameters, {cin} input channels", flush=True)
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr * 0.02)

    def forward(i):
        aug = args.aug and torch.is_grad_enabled()  # validation runs under no_grad and stays un-augmented
        ctx, tgt = cache_batch(frames, meta, i, swap=aug and rng.random() < 0.5, flip=aug and rng.random() < 0.5)
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            b = blend_buffers(g, ctx, tgt)
            x, cands, oks, _ = gbuffer(b, ctx, tgt, args.feats)
        C, aux = compose(net(x), b, cands, oks)
        ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
        return C, aux, b, ulr, tgt["image"][0]

    def validate():
        net.eval()
        v = {"base": [], "ulr": [], "dra": []}
        with torch.no_grad():
            for i in val_idx:
                C, _, b, ulr, gt = forward(i)
                for k, img in (("base", b["base"]), ("ulr", ulr), ("dra", C)):
                    v[k].append(psnr_t(gt, img).mean().item())
        net.train()
        return {f"val_{k}": float(np.mean(a)) for k, a in v.items()}

    def save(log):
        torch.save({"state": net.state_dict(), "feats": args.feats, "cin": cin, "cout": cout, "ch": args.ch, "gain": args.gain, "deep": args.deep, "args": vars(args), "log": log,
                    "cache": str(cdir), "train_keys": sorted(set(keys[tr_idx].tolist()))}, out / "dra.pt")

    log, run, t0 = [], {}, time.time()
    rec = {"step": 0, **validate()}
    log.append(rec)
    print(json.dumps(rec), flush=True)
    flog = open(out / "log.jsonl", "w")
    flog.write(json.dumps(rec) + "\n")
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        C, aux, b, ulr, gt = forward(int(rng.choice(tr_idx)))
        if args.mask_holes:  # pixels the frozen model leaves (almost) empty carry no loss
            C = torch.where(b["A"] < 0.5, gt, C)
        if args.focus:  # error-focused MSE: pixels where the angular rule is far from GT weigh up to 1 + 10 x focus
            e = (ulr - gt).abs().mean(1, keepdim=True)
            wpx = 1 + args.focus * (e / (e.mean() + 1e-4)).clamp(max=10)
            mse = (wpx * (C - gt) ** 2).sum() / (3 * wpx.sum())
        else:
            mse = ((C - gt) ** 2).mean()
        loss = mse + 0.05 * lp(C.clamp(0, 1) * 2 - 1, gt * 2 - 1).mean() + args.beta_l1 * aux["beta"].mean()
        if args.sel_ce:  # direct selection supervision (12/9): the oracle's per-patch best candidate and whether it beats C_T
            with torch.no_grad():
                ps_ = args.sel_patch
                err = F.avg_pool2d((aux["stack"] - gt[:, None]).abs().mean(2), ps_, 1, ps_ // 2, count_include_pad=False)
                err = err + 10 * (aux["oks"] < 0.5).float()
                emin, best = err.min(1)
                gain_px = err[:, 0] - emin
                wce = (gain_px / 0.02).clamp(max=1)
            ce = (F.cross_entropy(aux["logits"], best, reduction="none") * wce).sum() / (wce.sum() + 1)
            bce = F.binary_cross_entropy_with_logits(aux["beta_logit"][:, 0], (gain_px > 0.02).float())
            # 12/9: the beta BCE (q_sel) closed beta inside holes, where no candidate beats C_T but the residual fills them
            # (case b56b799c 21.8 -> 19.1 dB); --sel_bce 0 keeps the selection CE only
            loss = loss + args.sel_ce * ce + (args.sel_ce if args.sel_bce is None else args.sel_bce) * bce
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for k, v in (("loss", loss.item()), ("base", psnr_t(gt, b["base"]).mean().item()), ("ulr", psnr_t(gt, ulr).mean().item()),
                         ("dra", psnr_t(gt, C).mean().item()), ("beta", aux["beta"].mean().item()), ("virt", aux["virt"].mean().item()),
                         ("w_shift", (aux["w"] - b["w_ulr"]).abs().mean().item())):
                run.setdefault(k, []).append(v)
        stop = args.max_minutes and (time.time() - t0) / 60 > args.max_minutes
        if step % args.val_every == 0 or step == args.steps or stop:
            rec = {"step": step, "minutes": round((time.time() - t0) / 60, 2), "s_per_step": round((time.time() - t0) / step, 3),
                   **{f"train_{k}": float(np.mean(v)) for k, v in run.items()}, **validate(),
                   "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.append(rec)
            flog.write(json.dumps(rec) + "\n")
            flog.flush()
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            run = {}
            save(log)
        if stop:
            print(f"stopped by --max_minutes at step {step}", flush=True)
            break
    save(log)
    print(f"saved {out / 'dra.pt'}; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; {(time.time() - t0) / 60:.1f} min", flush=True)


# -------------------------------------------------------------------------------------------------------- evaluation


def evaluate(args, out):
    from scipy.ndimage import binary_dilation
    from nl_adapter import matched_excess
    net, ck = load_net(out)
    encoder, _ = load_model()
    scenes = scenes_all()
    trained = set(ck.get("train_keys", []))
    assert not trained & set(scenes), "an analysis scene was used for training"
    if args.limit:
        scenes = scenes[: args.limit]
    rec, t0 = Recorder(out), time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            C, aux, b, (o, cands, oks, n_keep) = run_dra(net, ck["feats"], g, ctx, tgt)
            variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]), "dra": C,
                        "dra_blend": aux["CT"]}
            if oks.shape[1] > n_keep:
                variants["dra_novirt"] = compose(o, b, cands, oks, n_keep=n_keep)[0]
            gt, regions = tgt["image"][0], target_regions(scene, meta)
            beta, virt = aux["beta"][:, 0].cpu().numpy(), aux["virt"][:, 0].cpu().numpy()
            wsh = (aux["w"] - b["w_ulr"]).abs()[:, 0].cpu().numpy()
            extra = []
            for v in range(gt.shape[0]):
                nl, lm = regions[v]["nl"], regions[v]["lum"]
                new, rest = nl & ~binary_dilation(lm, iterations=3), ~binary_dilation(nl | lm, iterations=12)
                ok = new.sum() >= 150 and rest.sum() >= 500
                ex = {"frac_nlnew": float(regions[v]["nlnew"].mean())}
                for name, img in variants.items():
                    err = (img[v].clamp(0, 1) - gt[v]).abs().mean(0).cpu().numpy()
                    ex[f"mx_{name}"] = matched_excess(err, meta["target_gt_u8"][v], new, rest) if ok else ""
                for name, a in (("beta", beta[v]), ("virt", virt[v]), ("wshift", wsh[v])):
                    for rn in ("nlnew", "lum", "rest"):
                        msk = regions[v][rn]
                        ex[f"tb_{name}_{rn}"] = float(a[msk].mean()) if msk.sum() >= 150 else ""
                extra.append(ex)
            rec.add(scene, meta, gt, variants, regions, extra=extra)
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    rec.fr.close()
    rec.ft.close()
    summarize(out)


def boot(a, rng, n=4000):
    bs = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    return f"{a.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}), better in {100 * np.mean(a > 0):.0f} %"


def summarize(out):
    """Scene-level paired differences with 95 % bootstrap intervals, against the released model and against the angular rule."""
    rows = list(csv.DictReader(open(out / "targets.csv")))
    reg = list(csv.DictReader(open(out / "regions.csv")))
    of = PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(of))} if of.exists() else {}
    names = [k[5:] for k in rows[0] if k.startswith("psnr_")]
    rng, lines = np.random.default_rng(0), []

    def per_scene(key, grp):
        acc = {}
        for r in rows:
            if origin.get(r["scene"], "all") == grp and r.get(key, "") not in ("", "nan"):
                acc.setdefault(r["scene"], []).append(float(r[key]))
        return {s: float(np.mean(v)) for s, v in acc.items()}

    for grp in ("random", "outlier", "all"):
        sc = sorted({r["scene"] for r in rows if origin.get(r["scene"], "all") == grp})
        if not sc:
            continue
        lines.append(f"=== {grp}-origin scenes (n = {len(sc)}) ===")
        for metric, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
            base = per_scene(f"{metric}_base", grp)
            lines.append(f"[image {metric.upper()}{' (lower is better; differences are base - variant)' if sign < 0 else ''}]")
            lines.append(f"  base       {np.mean([base[s] for s in sc]):.4f}")
            for n in names[1:]:
                d = per_scene(f"{metric}_{n}", grp)
                lines.append(f"  {n:10s} {np.mean([d[s] for s in sc]):.4f}  vs base {boot(sign * np.array([d[s] - base[s] for s in sc]), rng)}")
            if "dra" in names and "ulr" in names:
                d, u = per_scene(f"{metric}_dra", grp), per_scene(f"{metric}_ulr", grp)
                lines.append(f"  dra vs ulr {boot(sign * np.array([d[s] - u[s] for s in sc]), rng)}")
            if "dra" in names and "ulr_pp" in names:
                d, u = per_scene(f"{metric}_dra", grp), per_scene(f"{metric}_ulr_pp", grp)
                lines.append(f"  dra vs ulr_pp {boot(sign * np.array([d[s] - u[s] for s in sc]), rng)}")
        for region in ("nlnew", "lum", "rest", "cov", "nlcov", "lumcov", "restcov"):
            sse, cnt = {}, {}
            for r in reg:
                if r["region"] == region and origin.get(r["scene"], "all") == grp:
                    k = (r["scene"], r["variant"])
                    sse[k], cnt[k] = sse.get(k, 0) + float(r["sse"]), cnt.get(k, 0) + int(r["n"])
            ps = {k: -10 * np.log10(max(sse[k] / cnt[k], 1e-10)) for k in sse if cnt[k] >= 500}
            ss = [s for s in sc if (s, "base") in ps]
            if not ss:
                continue
            lines.append(f"[region {region}: PSNR difference, {len(ss)} scenes, base {np.mean([ps[(s, 'base')] for s in ss]):.3f}]")
            for n in names[1:]:
                lines.append(f"  {n:10s} vs base {boot(np.array([ps[(s, n)] - ps[(s, 'base')] for s in ss]), rng)}")
            if "dra" in names:
                lines.append(f"  dra vs ulr  {boot(np.array([ps[(s, 'dra')] - ps[(s, 'ulr')] for s in ss]), rng)}")
        mb = per_scene("mx_base", grp)
        ss = [s for s in sc if s in mb]
        if ss:
            m0 = np.mean([mb[s] for s in ss])
            lines.append(f"[matched excess |error| in the unsaturated non-Lambertian region, {len(ss)} scenes; negative = smaller excess]")
            lines.append(f"  base       {m0:+.5f}")
            for n in names[1:]:
                d = per_scene(f"mx_{n}", grp)
                a = np.array([d[s] - mb[s] for s in ss])
                bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
                lines.append(f"  {n:10s} {np.mean([d[s] for s in ss]):+.5f}  change {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to "
                             f"{np.quantile(bs, 0.975):+.5f}), {100 * a.mean() / m0:+.1f} %")
        for name in ("beta", "virt", "wshift"):
            a, c = per_scene(f"tb_{name}_nlnew", grp), per_scene(f"tb_{name}_rest", grp)
            ss = [s for s in sc if s in a and s in c]
            if ss:
                lines.append(f"[DRA map '{name}' on the target: mean in nlnew {np.mean([a[s] for s in ss]):.4f}, in rest "
                             f"{np.mean([c[s] for s in ss]):.4f}, larger in nlnew in {100 * np.mean([a[s] > c[s] for s in ss]):.0f} % of {len(ss)} scenes]")
    print("\n".join(lines))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


def fulltest(args, out):
    """Official RE10K index, scenes of the held-out parity only (never trained on, analysis scenes included)."""
    from torch.utils.data import default_collate
    from hydra import compose as hcompose, initialize_config_dir
    from jaxtyping import install_import_hook
    from nl_common import REPO
    with install_import_hook(("src",), ("beartype", "beartype")):
        from src.config import load_typed_root_config
        from src.dataset import get_dataset
        from src.dataset.shims.crop_shim import apply_crop_shim
        from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
        from src.global_cfg import set_cfg
    net, ck = load_net(out)
    index = json.load(open(REPO / "assets/evaluation_index_re10k.json"))
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = hcompose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                               f"dataset.roots=[{REPO / 'datasets/re10k'}]",
                                               f"dataset.view_sampler.index_path={REPO / 'assets/evaluation_index_re10k.json'}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    ds = get_dataset(cfg.dataset, "test", None)
    encoder, _ = load_model()
    shim = encoder.get_data_shim()
    trained = set(ck.get("train_keys", []))
    fh = open(out / "fulltest.csv", "w", newline="")
    w, n, t0 = None, 0, time.time()
    with torch.no_grad():
        for chunk in sorted((REPO / "datasets/re10k/test").glob("*.torch")):
            for ex in torch.load(chunk):
                entry = index.get(ex["key"])
                if entry is None or train_half(ex["key"]):
                    continue
                assert ex["key"] not in trained
                ext, K = ds.convert_poses(ex["cameras"])
                ci, ti = torch.tensor(entry["context"]), torch.tensor(entry["target"])
                views = lambda idx: {"extrinsics": ext[idx], "intrinsics": K[idx], "image": ds.convert_images([ex["images"][i] for i in idx.tolist()]),  # noqa: E731
                                     "near": ds.get_bound("near", len(idx)), "far": ds.get_bound("far", len(idx)), "index": idx}
                example = apply_crop_shim({"context": views(ci), "target": views(ti), "scene": ex["key"]}, (256, 256))
                batch = default_collate([example])
                batch = shim({k: ({kk: vv.to(DEV) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in batch.items()})
                ctx, tgt = batch["context"], batch["target"]
                C, aux, b, _ = run_dra(net, ck["feats"], encoder(ctx, 0, deterministic=False), ctx, tgt)
                gt = tgt["image"][0]
                variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]), "dra": C}
                row = {"scene": ex["key"], "n_targets": gt.shape[0], "w_pos_offcentre": float((b["w_pos"] - 0.5).abs().mean())}
                for name, img in variants.items():
                    row[f"psnr_{name}"] = float(compute_psnr(gt, img).mean())
                    row[f"ssim_{name}"] = float(compute_ssim(gt, img).mean())
                    row[f"lpips_{name}"] = float(compute_lpips(gt, img).mean())
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                n += 1
                if n in (1, 20) or n % 250 == 0:
                    fh.flush()
                    print(f"{n} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
    fh.close()
    rows = list(csv.DictReader(open(out / "fulltest.csv")))
    rng = np.random.default_rng(0)
    lines = [f"held-out half of the RE10K test set (odd key parity): {len(rows)} scenes, {(time.time() - t0) / 60:.1f} min"]
    for name in ("base", "ulr", "dra"):
        s = f"  {name:5s}"
        for m, sign in (("psnr", 1), ("ssim", 1), ("lpips", -1)):
            a = np.array([float(r[f"{m}_{name}"]) for r in rows])
            s += f" | {m} {a.mean():.4f}"
            if name != "base":
                ref = "ulr" if name == "dra" else "base"
                d = sign * (a - np.array([float(r[f"{m}_{ref}"]) for r in rows]))
                bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
                s += f" (vs {ref} {d.mean():+.4f}, {np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}, better in {100 * np.mean(d > 0):.0f} %)"
        lines.append(s)
    print("\n".join(lines))
    (out / "fulltest_summary.txt").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- held-out evaluation (12/9, H100 setup)
# The 483 analysis scenes and their three detector maps were not available on the H100 server. The held-out evaluation
# therefore uses the odd-parity scenes of the official index (never trained on) and recomputes one of the three
# detectors, the Marigold IID Lighting v1.1 non-diffuse residual, with the settings of specular_detectors_run_round2.py
# (fp16, ensemble 3, default steps and resolution, luminance of the residual, mask >= 0.1) on the 256 x 256 targets.
# Regions: nl = Marigold residual >= 0.1, lum = saturated light (nl_common.bright), nlnew = nl - lum, rest = neither.

MARIGOLD_DIR = PROJ / "checkpoints/marigold-iid-lighting-v1-1"
MAPS_DIR = PROJ / "outputs/nl_methods/dra_marigold"
_DATA, _MG = {}, {}


def _data(encoder):
    if not _DATA:
        from torch.utils.data import default_collate
        from hydra import compose as hcompose, initialize_config_dir
        from jaxtyping import install_import_hook
        from nl_common import REPO
        with install_import_hook(("src",), ("beartype", "beartype")):
            from src.config import load_typed_root_config
            from src.dataset import get_dataset
            from src.dataset.shims.crop_shim import apply_crop_shim
            from src.global_cfg import set_cfg
        with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
            cfg_dict = hcompose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                                   f"dataset.roots=[{REPO / 'datasets/re10k'}]",
                                                   f"dataset.view_sampler.index_path={REPO / 'assets/evaluation_index_re10k.json'}"])
        cfg = load_typed_root_config(cfg_dict)
        set_cfg(cfg_dict)
        _DATA.update(index=json.load(open(REPO / "assets/evaluation_index_re10k.json")), ds=get_dataset(cfg.dataset, "test", None),
                     crop=apply_crop_shim, collate=default_collate, shim=encoder.get_data_shim(), root=REPO / "datasets/re10k/test")
    return _DATA


def heldout_iter(encoder, limit=0, keys=None, root=None, any_parity=False):
    """(key, context, target, index entry) of the held-out scenes, built with the released data path. root and any_parity
    serve the representative cases (nl_dra_cases.py), which include training-parity scenes."""
    d, n = _data(encoder), 0
    for chunk in sorted(Path(root or d["root"]).glob("*.torch")):
        for ex in torch.load(chunk):
            key, entry = ex["key"], d["index"].get(ex["key"])
            if entry is None or (train_half(key) and not any_parity) or (keys is not None and key not in keys):
                continue
            ds = d["ds"]
            ext, K = ds.convert_poses(ex["cameras"])
            views = lambda idx: {"extrinsics": ext[idx], "intrinsics": K[idx], "image": ds.convert_images([ex["images"][i] for i in idx.tolist()]),  # noqa: E731
                                 "near": ds.get_bound("near", len(idx)), "far": ds.get_bound("far", len(idx)), "index": idx}
            example = d["crop"]({"context": views(torch.tensor(entry["context"])), "target": views(torch.tensor(entry["target"])), "scene": key}, (256, 256))
            batch = d["shim"]({k: ({kk: vv.to(DEV) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in d["collate"]([example]).items()})
            yield key, batch["context"], batch["target"], entry
            n += 1
            if limit and n >= limit:
                return


def marigold_res(img_u8):
    """(H, W, 3) uint8 -> luminance of the Marigold IID Lighting non-diffuse residual, clipped to [0, 1]."""
    from PIL import Image
    if "pipe" not in _MG:
        import diffusers
        _MG["pipe"] = diffusers.MarigoldIntrinsicsPipeline.from_pretrained(str(MARIGOLD_DIR), variant="fp16", torch_dtype=torch.float16).to(DEV)
        _MG["pipe"].set_progress_bar_config(disable=True)
    out = _MG["pipe"](Image.fromarray(img_u8), ensemble_size=3, generator=torch.Generator(DEV).manual_seed(0)).prediction
    return np.clip((out[2] * np.array([0.299, 0.587, 0.114])).sum(-1), 0, 1).astype(np.float32)


def scene_regions(key, gt):
    """Evaluation regions of every target (Marigold maps cached in MAPS_DIR) and the targets as uint8 (V, 3, H, W)."""
    from nl_common import bright
    gt_u8 = (gt.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    f = MAPS_DIR / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        maps = [z[f"t{v}"].astype(np.float32) for v in range(len(gt_u8))]
    else:
        maps = [marigold_res(gt_u8[v].transpose(1, 2, 0)) for v in range(len(gt_u8))]
        MAPS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **{f"t{v}": m.astype(np.float16) for v, m in enumerate(maps)})
    regions = []
    for v, m in enumerate(maps):
        nl, lm = m >= 0.1, bright(gt_u8[v])
        regions.append({"all": np.ones_like(nl), "nl": nl, "lum": lm, "nlnew": nl & ~lm, "rest": ~nl & ~lm})
    return regions, gt_u8


def maps(args, out):
    """Marigold maps of the held-out targets (run once, in parallel with training)."""
    encoder, _ = load_model()
    t0 = time.time()
    with torch.no_grad():
        for si, (key, ctx, tgt, _) in enumerate(heldout_iter(encoder, args.limit)):
            scene_regions(key, tgt["image"][0])
            if si + 1 in (1, 5) or (si + 1) % 100 == 0:
                print(f"{si + 1} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)


def heldout(args, out):
    """Held-out scenes: base, angular rule, DRA and its test-time diagnostics; image metrics, region PSNR, matched excess."""
    from scipy.ndimage import binary_dilation
    from nl_adapter import matched_excess
    net, ck = load_net(out)
    encoder, _ = load_model()
    trained = set(ck.get("train_keys", []))
    rec, t0 = Recorder(out), time.time()
    with torch.no_grad():
        for si, (key, ctx, tgt, entry) in enumerate(heldout_iter(encoder, args.limit)):
            assert key not in trained, key
            C, aux, b, (o, cands, oks, n_keep) = run_dra(net, ck["feats"], encoder(ctx, 0, deterministic=False), ctx, tgt)
            variants = {"base": b["base"], "ulr": reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"]), "dra": C,
                        "dra_blend": aux["CT"], "ulr_pp": fill_pp(b)}  # ulr_pp: training-free pull-push hole fill (12/9)
            if oks.shape[1] > n_keep:
                variants["dra_novirt"] = compose(o, b, cands, oks, n_keep=n_keep)[0]
            gt = tgt["image"][0]
            regions, gt_u8 = scene_regions(key, gt)
            # 12/9: the same regions restricted to pixels the frozen model covers (A >= 0.95), so hole filling cannot count
            cov = (b["A"][:, 0] >= 0.95).cpu().numpy()
            for v, r in enumerate(regions):
                r.update({"cov": cov[v], "nlcov": r["nlnew"] & cov[v], "lumcov": r["lum"] & cov[v], "restcov": r["rest"] & cov[v]})
            meta = {"target_index": [int(t) for t in entry["target"]], "target_gt_u8": gt_u8}
            beta, virt = aux["beta"][:, 0].cpu().numpy(), aux["virt"][:, 0].cpu().numpy()
            wsh = (aux["w"] - b["w_ulr"]).abs()[:, 0].cpu().numpy()
            extra = []
            for v in range(gt.shape[0]):
                nl, lm = regions[v]["nl"], regions[v]["lum"]
                new, rest = nl & ~binary_dilation(lm, iterations=3), ~binary_dilation(nl | lm, iterations=12)
                ok = new.sum() >= 150 and rest.sum() >= 500
                ex = {"frac_nlnew": float(regions[v]["nlnew"].mean()), "w_pos_offcentre": float((b["w_pos"][v] - 0.5).abs())}
                for name, img in variants.items():
                    err = (img[v].clamp(0, 1) - gt[v]).abs().mean(0).cpu().numpy()
                    ex[f"mx_{name}"] = matched_excess(err, gt_u8[v], new, rest) if ok else ""
                for name, a in (("beta", beta[v]), ("virt", virt[v]), ("wshift", wsh[v])):
                    for rn in ("nlnew", "lum", "rest"):
                        msk = regions[v][rn]
                        ex[f"tb_{name}_{rn}"] = float(a[msk].mean()) if msk.sum() >= 150 else ""
                extra.append(ex)
            rec.add(key, meta, gt, variants, regions, extra=extra)
            if si + 1 in (1, 5) or (si + 1) % 100 == 0:
                print(f"{si + 1} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    rec.fr.close()
    rec.ft.close()
    summarize(out)


def profile(args, out):
    """Time per scene (2 context views, 3 targets, data already on the GPU) and peak memory of each pipeline."""
    net, ck = load_net(out)
    encoder, _ = load_model()
    data = [(ctx, tgt) for _, ctx, tgt, _ in heldout_iter(encoder, args.limit or 40)]
    lines = [f"GPU: {torch.cuda.get_device_name(0)}; {len(data)} scenes, first 3 excluded from the timing"]
    with torch.no_grad():
        for name in ("base", "ulr", "dra"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for ctx, tgt in data:
                torch.cuda.synchronize()
                t = time.perf_counter()
                g = encoder(ctx, 0, deterministic=False)
                if name == "base":
                    render(g, tgt)
                elif name == "ulr":
                    b = blend_buffers(g, ctx, tgt)
                    reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
                else:
                    run_dra(net, ck["feats"], g, ctx, tgt)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            lines.append(f"  {name:4s} {1000 * np.mean(ts[3:]):7.1f} ms per scene (sd {1000 * np.std(ts[3:]):.1f}), peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    lines.append(f"  DRA parameters: {sum(p.numel() for p in net.parameters()):,} (feats {ck['feats']})")
    print("\n".join(lines))
    (out / "profile.txt").write_text("\n".join(lines) + "\n")


def panels(args, out):
    """Fixed-rule rows: the 3 largest and the 2 smallest nlnew-region gains of DRA over the angular rule among targets
    whose nlnew region covers >= 10 % of the image, then the target with the largest image PSNR loss against the base. Columns: contexts, target, base, ULR, DRA,
    beta map, absolute error of ULR and DRA (x4, clipped)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    net, ck = load_net(out)
    encoder, _ = load_model()
    if args.rows:
        rows = [(r.split(":")[0], int(r.split(":")[1]), "chosen") for r in args.rows]
    else:
        reg = {}
        for r in csv.DictReader(open(out / "regions.csv")):
            if r["region"] == "nlnew" and r["variant"] in ("ulr", "dra") and int(r["n"]) >= 0.1 * HW * HW:
                reg.setdefault((r["scene"], int(r["target"])), {})[r["variant"]] = float(r["sse"]) / int(r["n"])
        gain = sorted(((10 * np.log10(v["ulr"] / max(v["dra"], 1e-10)), k) for k, v in reg.items() if len(v) == 2))
        rows = [(*k, f"nlnew gain {gn:+.2f} dB") for gn, k in gain[::-1][:3]] + [(*k, f"nlnew gain {gn:+.2f} dB") for gn, k in gain[:2]]
        worst = sorted((float(r["psnr_dra"]) - float(r["psnr_base"]), r["scene"], int(r["target"])) for r in csv.DictReader(open(out / "targets.csv")))
        rows += [(k, t, f"image loss {d:+.2f} dB vs base") for d, k, t in worst[:1]]
    cols = ["context 1", "context 2", "target (GT)", "MVSplat", "ULR rule", "DRA (ours)", "DRA beta", "|err| ULR x4", "|err| DRA x4"]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(2.0 * len(cols), 2.1 * len(rows)))
    axs = np.atleast_2d(axs)
    data = {key: (ctx, tgt, entry) for key, ctx, tgt, entry in heldout_iter(encoder, 0, keys={r[0] for r in rows})}
    with torch.no_grad():
        for ri, (scene, t, why) in enumerate(rows):
            ctx, tgt, entry = data[scene]
            v = [int(q) for q in entry["target"]].index(t)
            C, aux, b, _ = run_dra(net, ck["feats"], encoder(ctx, 0, deterministic=False), ctx, tgt)
            ulr = reweight(b["K1"], b["K2"], b["W1"], b["W2"], b["A"], b["w_ulr"])
            gt = tgt["image"][0][v]
            im = lambda a: a.clamp(0, 1).permute(1, 2, 0).cpu().numpy()  # noqa: E731
            er = lambda a: ((a.clamp(0, 1) - gt).abs().mean(0) * 4).clamp(0, 1).cpu().numpy()  # noqa: E731
            ps = lambda a: psnr_t(gt[None], a[None]).item()  # noqa: E731
            show = [im(ctx["image"][0][0]), im(ctx["image"][0][1]), im(gt), im(b["base"][v]), im(ulr[v]), im(C[v]),
                    aux["beta"][v, 0].cpu().numpy(), er(ulr[v]), er(C[v])]
            for ci, a in enumerate(show):
                ax = axs[ri, ci]
                ax.imshow(a, cmap="magma" if a.ndim == 2 else None, vmin=0, vmax=1 if ci != 6 else max(0.05, float(a.max())))
                ax.set_xticks([])
                ax.set_yticks([])
                if ri == 0:
                    ax.set_title(cols[ci], fontsize=8)
            for ci, a in ((3, b["base"][v]), (4, ulr[v]), (5, C[v])):
                axs[ri, ci].set_xlabel(f"{ps(a):.2f} dB", fontsize=7)
            axs[ri, 0].set_ylabel(f"{scene[:8]}:{t}\n{why}", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "panels.png", dpi=150)
    print(f"saved {out / 'panels.png'}")


def compare(args, out):
    """Paired comparison of the 'dra' column of two evaluated runs (out_dir = run A, others[0] = run B) on the same
    targets: image PSNR, nlnew / rest region PSNR (per scene, from summed squared error) and matched excess."""
    other = Path(args.others[0]).resolve()
    of = PROJ / "outputs/stage5_lighting/stage5_scene_summary.csv"
    origin = {r["scene"]: r["origin"] for r in csv.DictReader(open(of))} if of.exists() else {}
    rng, lines = np.random.default_rng(0), [f"A = {out.name}, B = {other.name}; differences A - B on the 'dra' column"]

    def load(d):
        t = {(r["scene"], r["target"]): r for r in csv.DictReader(open(d / "targets.csv"))}
        sse = {}
        for r in csv.DictReader(open(d / "regions.csv")):
            if r["variant"] in ("dra", "ulr", "base"):
                k = (r["scene"], r["region"], r["variant"])
                s, c = sse.get(k, (0.0, 0))
                sse[k] = (s + float(r["sse"]), c + int(r["n"]))
        return t, sse

    (ta, ra), (tb, rb) = load(out), load(other)
    for grp in ("random", "outlier"):
        sc = sorted({k[0] for k in ta if k in tb and origin.get(k[0], "random") == grp})
        if not sc:
            continue
        lines.append(f"=== {grp}-origin scenes (n = {len(sc)}) ===")
        ps = lambda t, s: np.mean([float(r["psnr_dra"]) for k, r in t.items() if k[0] == s])  # noqa: E731
        lines.append(f"  image PSNR        {boot(np.array([ps(ta, s) - ps(tb, s) for s in sc]), rng)}")
        for region in ("nlnew", "lum", "rest"):
            rp = lambda r, s: -10 * np.log10(max(r[(s, region, "dra")][0] / r[(s, region, "dra")][1], 1e-10))  # noqa: E731
            ss = [s for s in sc if (s, region, "dra") in ra and ra[(s, region, "dra")][1] >= 500 and (s, region, "dra") in rb]
            if ss:
                lines.append(f"  region {region:6s}     {boot(np.array([rp(ra, s) - rp(rb, s) for s in ss]), rng)} ({len(ss)} scenes)")
        mx = lambda t, s: [float(r["mx_dra"]) for k, r in t.items() if k[0] == s and r["mx_dra"] not in ("", "nan")]  # noqa: E731
        ss = [s for s in sc if mx(ta, s) and mx(tb, s)]
        if ss:
            a = np.array([np.mean(mx(ta, s)) - np.mean(mx(tb, s)) for s in ss])
            bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
            lines.append(f"  matched excess    {a.mean():+.5f} ({np.quantile(bs, 0.025):+.5f} to {np.quantile(bs, 0.975):+.5f}); negative = A has the smaller excess")
    print("\n".join(lines))
    (out / f"compare_{other.name}.txt").write_text("\n".join(lines) + "\n")


def curves(args, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for d in [out] + [Path(p).resolve() for p in args.others]:
        log = [json.loads(line) for line in open(d / "log.jsonl")]
        st = [r["step"] for r in log]
        dl = [r["val_dra"] - r["val_ulr"] for r in log]
        ax.plot(st, dl, marker="o", ms=3, label=d.name)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("validation PSNR, DRA - ULR rule (dB)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    print(f"saved {out / 'curves.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cache", "train", "eval", "eval483", "maps", "summarize", "fulltest", "profile", "panels", "curves", "compare"])
    ap.add_argument("out_dir")
    ap.add_argument("others", nargs="*", help="curves: further run directories")
    ap.add_argument("--source", default="test", choices=["test", "subset"])
    ap.add_argument("--max_scenes", type=int, default=3000)
    ap.add_argument("--per_scene", type=int, default=3)
    ap.add_argument("--cache", default="")
    ap.add_argument("--feats", default="R", choices=["R", "L", "S", "P", "D"])
    ap.add_argument("--mask_holes", action="store_true")
    ap.add_argument("--focus", type=float, default=0.0)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--gain", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--aug", action="store_true", help="random context swap and scene mirroring during training")
    ap.add_argument("--sel_ce", type=float, default=0.0)
    ap.add_argument("--sel_bce", type=float, default=None)
    ap.add_argument("--sel_patch", type=int, default=7, help="odd window of the patch errors that define the CE label")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--max_minutes", type=float, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta_l1", type=float, default=5e-4)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--n_val", type=int, default=32)
    ap.add_argument("--n_train_scenes", type=int, default=0)
    ap.add_argument("--rows", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    od = Path(a.out_dir).resolve()
    od.mkdir(parents=True, exist_ok=True)
    {"cache": build_cache, "train": train, "eval": heldout, "eval483": evaluate, "maps": maps, "summarize": lambda _a, o: summarize(o), "fulltest": fulltest,
     "profile": profile, "panels": panels, "curves": curves, "compare": compare}[a.mode](a, od)
