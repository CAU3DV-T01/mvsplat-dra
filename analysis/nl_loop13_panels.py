"""Loop 13 figure: where do the explicit estimates of the reflection layer lie, and where does a fitted layer lie?

For a few analysis scenes (context view 0), columns:
  1  context image
  2  positive two-view residual R (what the other view does not confirm on the surface), times 4
  3  non-diffuse residual of Marigold IID Lighting (single image), times 2
  4  reflected share of the free layer 'veil' fitted with two extra views (loop 10)
  5  reflected share of the explicit layer (content = column 3, only gate and depth fitted with two extra views)
  6  error of the released model on the middle target (absolute, times 4), for reference

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):
  python ../analysis/nl_loop13_panels.py OUT_PNG [--scenes ...] [--n 5]
"""

import argparse
import csv

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import nl_adapter  # noqa: E402
from nl_adapter import N_HI, N_LO, apply, content_R, evidence, explicit_x, render_pack  # noqa: E402
from nl_common import DEV, HW, NPIX, PROJ, detector_maps, load_model, load_scene, render  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out_png")
ap.add_argument("--scenes", nargs="*", default=None)
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--fit_csv", default=str(PROJ / "outputs/nl_methods/loop13_xlay_fit_marigold/fit.csv"))
args = ap.parse_args()
nl_adapter.VEIL_BIAS, nl_adapter.XLAY_BIAS = -2.0, -2.0


def fit(g, x, tgt_fit, kind, steps=150):
    hi = torch.zeros((2, N_HI[kind], 128, 128), device=DEV, requires_grad=True)
    lo = torch.zeros((2, N_LO[kind], 64, 64), device=DEV, requires_grad=True)
    f = lambda t: F.interpolate(t, size=(HW, HW), mode="bilinear", align_corners=False).permute(0, 2, 3, 1).reshape(2 * NPIX, -1)  # noqa: E731
    opt = torch.optim.Adam([hi, lo], lr=0.05)
    for _ in range(steps):
        p = apply(g, x, {kind: {"hi": f(hi), "lo": f(lo)}})
        loss = ((render_pack(p, tgt_fit) - tgt_fit["image"][0]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return apply(g, x, {kind: {"hi": f(hi), "lo": f(lo)}})


def main():
    scenes = args.scenes
    if not scenes:  # scenes where the explicit layer removed most of the excess, largest non-Lambertian regions first
        rows = [r for r in csv.DictReader(open(args.fit_csv)) if r["mx_base"] not in ("", "nan")]
        rows.sort(key=lambda r: float(r["mx_xlay"]) - float(r["mx_base"]))
        scenes = [r["scene"] for r in rows[: args.n]]
    encoder, _ = load_model()
    fig, axes = plt.subplots(len(scenes), 6, figsize=(15, 2.55 * len(scenes)), squeeze=False)
    titles = ["context view", "two-view residual R (x4)", "Marigold residual (x2)", "free layer: share",
              "explicit layer: share", "base error, middle target (x4)"]
    for r, scene in enumerate(scenes):
        ctx, tgt, meta = load_scene(scene)
        sub = {k: v[:, [0, 2]] for k, v in tgt.items()}
        with torch.no_grad():
            g = encoder(ctx, 0, deterministic=False)
            x = explicit_x(g, ctx)
            R, _ = evidence(g, ctx)
            base = render(g, tgt)
        z = detector_maps(scene, ("marigold_res",))["marigold_res"]
        mg = torch.tensor(np.stack([z["ctx0"], z["ctx1"]]).astype(np.float32), device=DEV)
        p_veil = fit(g, {"o": x["o"]}, sub, "veil")
        p_x = fit(g, {"o": x["o"], "R": content_R(mg)}, sub, "xlay")
        err = (base[1].clamp(0, 1) - tgt["image"][0][1]).abs().mean(0)
        panels = [ctx["image"][0][0].permute(1, 2, 0), (4 * R[0].max(0).values).clamp(0, 1), (2 * mg[0]).clamp(0, 1),
                  p_veil["stats"]["beta"].reshape(2, HW, HW)[0], p_x["stats"]["beta"].reshape(2, HW, HW)[0], (4 * err).clamp(0, 1)]
        for c, im in enumerate(panels):
            a = axes[r, c]
            im = im.detach().cpu().numpy()
            a.imshow(im, cmap=None if im.ndim == 3 else "magma", vmin=0, vmax=None if im.ndim == 3 else (0.5 if c in (3, 4) else 1.0))
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title(titles[c], fontsize=9)
        print(scene, flush=True)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=110)
    print("saved", args.out_png)


if __name__ == "__main__":
    main()
