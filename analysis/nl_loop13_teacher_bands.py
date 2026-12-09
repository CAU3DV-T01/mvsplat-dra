"""Loop 13 diagnostic: which part of the per-scene fitted reflection layer (the teacher of loop 12) carries its gain?

For every labelled context pair the teacher maps (veil: share logit, colour, depth ratio) are changed and the layer
is rendered on the three frames the fit did not see (fractions 0.3, 0.5, 0.7 between the context frames):

  bands      only the coarse Laplacian bands of the full resolution maps are kept (alpha = 0 ... 4; 5 = all bands).
             This is the state a coarse-to-fine curriculum asks the adapter to reach first.
  m = 2      the fitted depth ratio is replaced by its starting value 2 everywhere
  white      the fitted colour of the reflected light is replaced by white
  share only both replacements, so that only the fitted share is left

It also relates the fitted share to explicit estimates of the reflection that can be computed from the two context
views alone (nl_adapter.evidence): the positive two-view residual R and the white part of the pixel.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop13_teacher_bands.py LABEL_DIR [--kind veil]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import nl_adapter
from nl_adapter import apply, band_limit, evidence, load_train_scenes, make_batch, render_pack
from nl_common import DEV, HW, NPIX, PROJ, SH_C0, load_model, psnr_t, render

ap = argparse.ArgumentParser()
ap.add_argument("label_dir")
ap.add_argument("--kind", default="veil")
args = ap.parse_args()
OUT = Path(args.label_dir).resolve()
nl_adapter.VEIL_BIAS, nl_adapter.GLOW_START = -4.0, 0.0  # the settings the teacher was fitted with
K = args.kind


def up_map(t):
    return F.interpolate(t.float().to(DEV), size=(HW, HW), mode="bilinear", align_corners=False)


def flat(t):
    return t.permute(0, 2, 3, 1).reshape(2 * NPIX, -1)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-9))


def main():
    scenes = load_train_scenes(PROJ / "datasets/re10k_subset/train")
    store = torch.load(OUT / "labels.pt")
    encoder, _ = load_model()
    acc, rel = {}, {"corr_R": [], "corr_white": [], "mass_on_R": [], "area_R": []}
    for n, s in enumerate(store):
        i, j = s["i"], s["j"]
        test_t = sorted({int(round(i + f * (j - i))) for f in (0.3, 0.5, 0.7)} - {i, j})
        ctx, tst = make_batch(scenes[s["scene"]], i, j, test_t)
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            x = {"o": ctx["extrinsics"][0][:, :3, 3]}
            hi, lo = up_map(s["hi"]), up_map(s["lo"])
            gt = tst["image"][0]

            def score(name, h, l):
                p = apply(g, x, {K: {"hi": flat(h), "lo": flat(l)}})
                acc.setdefault(name, []).append(psnr_t(gt, render_pack(p, tst)).mean().item())
                return p

            acc.setdefault("base", []).append(psnr_t(gt, render(g, tst)).mean().item())
            p_full = score("all bands", hi, lo)
            for a in range(5):
                score(f"bands up to alpha {a}", band_limit(hi, float(a)), lo)
            if K == "veil":
                white = torch.cat([hi[:, :1], torch.zeros_like(hi[:, 1:])], 1)
                score("m = 2", hi, torch.zeros_like(lo))
                score("white", white, lo)
                score("share only", white, torch.zeros_like(lo))
            # relation of the fitted share to what the two views show
            R, _ = evidence(g, ctx)
            beta = p_full["stats"]["beta"].reshape(2, HW, HW)
            r = R.max(1).values
            white_part = (SH_C0 * g.harmonics[0][:, :, 0] + 0.5).min(-1).values.clamp(0, 0.9).reshape(2, HW, HW)
            on = r > 0.03
            rel["corr_R"].append(corr(beta, r))
            rel["corr_white"].append(corr(beta, white_part))
            rel["mass_on_R"].append(float(beta[on].sum() / beta.sum().clamp(min=1e-9)))
            rel["area_R"].append(float(on.float().mean()))
        if (n + 1) % 50 == 0:
            print(f"{n + 1}/{len(store)} pairs", flush=True)
    base = np.array(acc.pop("base"))
    lines = [f"{len(store)} labelled pairs, frames the teacher did not fit; base {base.mean():.3f} dB", "[teacher variant: PSNR difference to base, share of the full gain]"]
    full = np.array(acc["all bands"]) - base
    for name, v in acc.items():
        d = np.array(v) - base
        lines.append(f"  {name:22s} {d.mean():+.3f} dB   {100 * d.mean() / full.mean():5.1f} %")
    lines.append("[fitted share against explicit two-view estimates, mean over pairs]")
    lines.append(f"  correlation with the positive two-view residual R      {np.mean(rel['corr_R']):+.3f}")
    lines.append(f"  correlation with the white part of the pixel           {np.mean(rel['corr_white']):+.3f}")
    lines.append(f"  share mass on pixels with R > 0.03: {100 * np.mean(rel['mass_on_R']):.1f} % (these pixels are {100 * np.mean(rel['area_R']):.1f} % of the image)")
    print("\n".join(lines))
    (OUT / "teacher_bands.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
