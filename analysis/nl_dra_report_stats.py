"""Report numbers that are computed from saved result files only (no GPU, no data): the rows of Tab. 4 that use the
1,020 evaluation scenes not used to choose the training recipe, the uniform-shrinkage reference of the matched excess,
the failure statistics of Appendix F and the category means of Tab. 7 (light-source cases).

Inputs (written by nl_dra.py eval and nl_dra_showcase.py):
  outputs/nl_methods/dra_FL/targets.csv                  per-target PSNR of MVSplat (base), the ULR rule and DRA-L
  outputs/nl_methods/showcase_light_final/*/final.csv    the 35 light-source cases, one file per category

Usage (from the repository root):  python analysis/nl_dra_report_stats.py [RUN_DIR] [--skip 200]
  --skip   number of evaluation scenes, in evaluation order, used for the recipe search (the first 200)
"""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def boot(a, rng, n=4000):
    """Mean with a paired 95 % bootstrap interval over scenes (as nl_dra.summarize)."""
    bs = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    return f"{a.mean():+.4f} ({np.quantile(bs, 0.025):+.4f} to {np.quantile(bs, 0.975):+.4f}), better in {100 * np.mean(a > 0):.0f} %"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default=str(ROOT / "outputs/nl_methods/dra_FL"))
    ap.add_argument("--skip", type=int, default=200)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(Path(args.run) / "targets.csv")))
    order = list(dict.fromkeys(r["scene"] for r in rows))  # evaluation order, as nl_dra.py eval --limit counts scenes

    def per_scene(key):
        acc = {}
        for r in rows:
            acc.setdefault(r["scene"], []).append(float(r[key]))
        return {s: float(np.mean(v)) for s, v in acc.items()}

    base, ulr, dra = per_scene("psnr_base"), per_scene("psnr_ulr"), per_scene("psnr_dra")
    rng = np.random.default_rng(0)
    sc = order[args.skip:]
    print(f"[Tab. 4] image PSNR on the {len(sc)} evaluation scenes after the first {args.skip} (not used for the recipe)")
    print("  DRA - MVSplat  ", boot(np.array([dra[s] - base[s] for s in sc]), rng))
    print("  DRA - ULR rule ", boot(np.array([dra[s] - ulr[s] for s in sc]), rng))

    gain = np.mean([dra[s] - base[s] for s in order])
    print(f"[Tab. 4] uniform shrinkage of an absolute error by the image gain of {gain:+.4f} dB: "
          f"{-100 * (1 - 10 ** (-gain / 20)):.1f} %")

    d = np.array([float(r["psnr_dra"]) - float(r["psnr_base"]) for r in rows])
    print(f"[App. F, failure statistics] {len(d)} targets: worse than MVSplat {np.sum(d < 0)} ({100 * np.mean(d < 0):.0f} %), "
          f"worse by > 0.25 dB {np.sum(d < -0.25)} ({100 * np.mean(d < -0.25):.1f} %), better by > 0.25 dB {np.sum(d > 0.25)} "
          f"({100 * np.mean(d > 0.25):.0f} %), largest loss {-d.min():.2f} dB")

    light = sorted((ROOT / "outputs/nl_methods/showcase_light_final").glob("*/final.csv"))
    if light:
        print("[Tab. 7] PSNR gain of DRA over MVSplat (dB): image / light zone / box")
        allr = []

        def line(name, rs):
            g = lambda a, b: np.mean([float(r[b]) - float(r[a]) for r in rs])
            print(f"  {name:20s} n = {len(rs):2d}  {g('psnr_mvsplat', 'psnr_dra'):+.2f} / {g('nl_mvsplat', 'nl_dra'):+.2f} / "
                  f"{g('box1_mvsplat', 'box1_dra'):+.2f}")

        for f in light:
            rs = list(csv.DictReader(open(f)))
            allr += rs
            line(f.parent.name, rs)
        line("all", allr)


if __name__ == "__main__":
    main()
