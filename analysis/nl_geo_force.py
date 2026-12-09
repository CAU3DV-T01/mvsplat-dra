"""Is geometry the failure? (12/9) Training-free depth substitution inside the frozen MVSplat encoder, per context view:
  mono_all   every pixel takes the scale-aligned Depth Anything V2 depth
  mono_nl    only pixels the Marigold IID Lighting residual marks (>= 0.1, dilated 2 px) on that context image
  mono_conf  only pixels whose MVSplat matching confidence (density) is in the lowest 20 % of the view
PSNR of the target render (and with the angular rule) against MVSplat, on the team's failure cases and held-out scenes.

Usage (from MVSplat/, PYTHONPATH=../analysis): python ../analysis/nl_geo_force.py [--limit 60]
"""

import argparse

import numpy as np
import torch
from scipy.ndimage import binary_dilation

import nl_dra as D
import nl_geo as G
from nl_common import DEV, HW, PROJ, blend_buffers, load_model, psnr_t, render

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=60)
a = ap.parse_args()
enc, _ = load_model()


def variants(ctx):
    depths, dens, raw = G.encode_parts(enc, ctx)
    v = depths.shape[1]
    d = depths.reshape(v, 1, HW, HW)
    dm = G.mono_depth(ctx["image"][0])
    ld, lm = d.clamp(min=1e-3).log(), dm.log()
    lma = (lm + (ld - lm).flatten(1).median(1).values.view(v, 1, 1, 1)).exp()
    u8 = (ctx["image"][0].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    nl = torch.from_numpy(np.stack([binary_dilation(D.marigold_res(u8[i]) >= 0.1, iterations=2) for i in range(v)])).to(DEV)[:, None]
    conf = dens.reshape(v, 1, HW, HW)
    low = conf <= torch.quantile(conf.flatten(1), 0.2, dim=1).view(v, 1, 1, 1)
    out = {"base": d, "mono_all": lma, "mono_nl": torch.where(nl, lma, d), "mono_conf": torch.where(low, lma, d)}
    return {k: G.gaussians_from(enc, ctx, x.reshape(depths.shape), dens, raw) for k, x in out.items()}, float(nl.float().mean())


def run(it, tag, pick=None):
    acc = {}
    with torch.no_grad():
        for key, ctx, tgt, e in it:
            gs, fnl = variants(ctx)
            gt = tgt["image"][0]
            vs = range(gt.shape[0]) if pick is None else [[int(q) for q in e["target"]].index(pick[key])]
            line = []
            for n, g in gs.items():
                img = render(g, tgt)
                for vv in vs:
                    acc.setdefault(n, []).append(psnr_t(gt[vv:vv + 1], img[vv:vv + 1]).item())
                line.append(f"{n} {acc[n][-1]:.2f}")
            if pick:
                print(f"  {key[:8]} (context NL {100 * fnl:.0f} %): " + "  ".join(line), flush=True)
    base = np.array(acc["base"])
    print(f"{tag} ({len(base)} targets): " + "  ".join(f"{n} {np.mean(x):.3f} ({np.mean(np.array(x) - base):+.3f}, better in {100 * np.mean(np.array(x) > base):.0f} %)" for n, x in acc.items()), flush=True)


pick = {c.split(":")[0]: int(c.split(":")[1]) for c in list(D.CASES) + list(G.EXTRA_CASES)}
run(D.heldout_iter(enc, 0, keys=set(pick), root=str(PROJ / "datasets/re10k_cases/test"), any_parity=True), "CASES", pick)
run(D.heldout_iter(enc, a.limit), "HELDOUT")
