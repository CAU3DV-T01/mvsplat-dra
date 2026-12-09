"""Loop 8b: can any input-only quantity tell which of the two views is closer to the truth at a target pixel?

On the target pixels that both views contribute to and where their mean colours differ by more than 0.02, the signed
benefit of view 1 is  d = |m_2 - target| - |m_1 - target|  (positive = view 1 is closer; m_v = K_v / W_v, mean absolute
difference over channels). Every candidate cue is signed so that positive means 'prefer view 1':
  ulr       w_ulr - 0.5                          angular proximity of view 1
  share     W_1 / A - 0.5                        view 1 already dominates the released model's mixture
  opacity   op_1 - op_2                          mean opacity of the contributing Gaussians (matching confidence)
  front     (z_2 - z_1) / depth                  view 1's contribution lies in front
  magnif    log(zc_2 / z_2) - log(zc_1 / z_1)    view 1's Gaussians are magnified less in the target
  xview     e_2 - e_1                            cross-view colour error of the contributing Gaussians (loop 8)
Reported per cue: Spearman correlation with d, and the |d|-weighted share of pixels whose sign the cue gets right
(0.5 = chance), as means over targets with 95 % bootstrap intervals over scenes.

Usage (mvsplat env, from MVSplat/, PYTHONPATH=../analysis):  python ../analysis/nl_loop8b_cue_screen.py OUT_DIR [--limit N]
"""

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nl_common import DEV, EPS_W, NPIX, blend_buffers, load_model, load_scene, render_per_view_colors, scenes_all

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)

# reuse the cross-view error of loop 8 without running its main()
_argv = sys.argv
sys.argv = [_argv[0], str(OUT / "unused")]
spec = importlib.util.spec_from_file_location("l8", Path(__file__).resolve().parent / "nl_loop8_reliability.py")
l8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l8)
sys.argv = _argv
(OUT / "unused").rmdir() if (OUT / "unused").exists() else None


def rank(x):
    return torch.argsort(torch.argsort(x)).float()


def main():
    scenes = scenes_all()
    if args.limit:
        scenes = scenes[: args.limit]
    encoder, _ = load_model()
    fh = open(OUT / "cue_screen.csv", "w", newline="")
    wr, t0 = None, time.time()
    with torch.no_grad():
        for si, scene in enumerate(scenes):
            ctx, tgt, meta = load_scene(scene)
            g = encoder(ctx, 0, deterministic=False)
            b = blend_buffers(g, ctx, tgt, extra=True)
            gt = tgt["image"][0]
            V = gt.shape[0]
            K1, K2, W1, W2, A = b["K1"], b["K2"], b["W1"], b["W2"], b["A"]
            m1, m2 = K1 / W1.clamp(min=EPS_W), K2 / W2.clamp(min=EPS_W)
            e, _ = l8.cross_view_error(g, ctx)
            ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
            ind[:, :NPIX, 0] = e.reshape(-1)[:NPIX]
            ind[:, NPIX:, 1] = e.reshape(-1)[NPIX:]
            aux = render_per_view_colors(g, tgt, ind)
            e1, e2 = aux[:, 0:1] / W1.clamp(min=EPS_W), aux[:, 1:2] / W2.clamp(min=EPS_W)
            lg = lambda zc, z: torch.log(zc.clamp(min=1e-3) / z.clamp(min=1e-3))  # noqa: E731
            cues = {"ulr": b["w_ulr"] - 0.5, "share": W1 / A.clamp(min=EPS_W) - 0.5, "opacity": b["op1"] - b["op2"],
                    "front": (b["z2"] - b["z1"]) / b["depth"].clamp(min=1e-3), "magnif": lg(b["zc2"], b["z2"]) - lg(b["zc1"], b["z1"]),
                    "xview": e2 - e1}
            d = (m2 - gt).abs().mean(1, keepdim=True) - (m1 - gt).abs().mean(1, keepdim=True)
            sel = (W1 > 0.2 * A) & (W2 > 0.2 * A) & (A > 0.3) & ((m1 - m2).abs().mean(1, keepdim=True) > 0.02) & (b["z1"] > 0) & (b["z2"] > 0)
            for v in range(V):
                s = sel[v, 0]
                if s.sum() < 2000:
                    continue
                dv = d[v, 0][s]
                row = {"scene": scene, "target": meta["target_index"][v], "n": int(s.sum()), "w_pos": float(b["w_pos"][v])}
                rd = rank(dv)
                rd = rd - rd.mean()
                for name, c in cues.items():
                    cv = c[v, 0][s]
                    rc = rank(cv)
                    rc = rc - rc.mean()
                    row[f"rho_{name}"] = float((rc * rd).sum() / (rc.norm() * rd.norm()).clamp(min=1e-9))
                    row[f"sign_{name}"] = float((dv.abs() * (torch.sign(cv) == torch.sign(dv)).float()).sum() / dv.abs().sum().clamp(min=1e-9))
                if wr is None:
                    wr = csv.DictWriter(fh, fieldnames=list(row))
                    wr.writeheader()
                wr.writerow(row)
            fh.flush()
            if si + 1 in (1, 5) or (si + 1) % 50 == 0:
                print(f"{si + 1}/{len(scenes)} scenes, {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()
    rows = list(csv.DictReader(open(OUT / "cue_screen.csv")))
    rng = np.random.default_rng(0)
    lines = [f"{len(rows)} targets, {len({r['scene'] for r in rows})} scenes; mean share of selected pixels {np.mean([int(r['n']) for r in rows]) / 65536:.3f}"]
    for name in ("ulr", "share", "opacity", "front", "magnif", "xview"):
        out = []
        for key in (f"rho_{name}", f"sign_{name}"):
            acc = {}
            for r in rows:
                acc.setdefault(r["scene"], []).append(float(r[key]))
            a = np.array([np.mean(x) for x in acc.values()])
            bs = a[rng.integers(0, len(a), (4000, len(a)))].mean(1)
            out.append(f"{a.mean():+.3f} ({np.quantile(bs, 0.025):+.3f} to {np.quantile(bs, 0.975):+.3f})")
        lines.append(f"  {name:8s} Spearman with the benefit of view 1: {out[0]} | weighted sign agreement: {out[1]}")
    # the same, only for targets near the midpoint (the angular cue is uninformative there)
    mid = [r for r in rows if abs(float(r["w_pos"]) - 0.5) < 0.1]
    lines.append(f"targets near the midpoint (|w_pos - 0.5| < 0.1): {len(mid)}")
    for name in ("ulr", "share", "opacity", "front", "magnif", "xview"):
        lines.append(f"  {name:8s} Spearman {np.mean([float(r[f'rho_{name}']) for r in mid]):+.3f} | weighted sign agreement {np.mean([float(r[f'sign_{name}']) for r in mid]):.3f}")
    print("\n".join(lines))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
