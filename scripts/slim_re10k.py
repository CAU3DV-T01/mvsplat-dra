"""Shrinks RE10K test chunks (pixelSplat format) to the frames that loop 14 uses, so that the data fits a slow link and
a small disk. Runs on any machine with torch and numpy (no MVSplat needed).

  even key parity (int(key[-8:], 16) % 2 == 0, the training half of nl_dra.py):
      3 samples of (2 context + 3 target) frames (scenes with at least 47 frames), drawn as nl_dra.sample_frames with a per-scene seed; stored in
      ex["dra_samples"] so that the server builds its cache from exactly these frames.
  odd key parity with an entry in the evaluation index (the held-out half):
      the context and target frames of the official index.
  every other frame is replaced by an empty tensor (frame indices stay valid); scenes of neither kind are dropped.

Usage: python slim_re10k.py RAW_DIR OUT_DIR EVAL_INDEX_JSON [--delete] [--expect N]
  --delete   remove each raw chunk after its slim copy is written
  --expect   keep watching RAW_DIR until N chunks were processed (for use while the download runs)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def sample_frames(n, rng):  # identical to nl_dra.sample_frames
    gap = int(rng.integers(45, min(135, n - 1) + 1))
    i = int(rng.integers(0, n - gap))
    t = sorted(int(q) for q in rng.choice(np.arange(i + 1, i + gap), size=3, replace=False))
    return [i, i + gap, *t]


def slim(src, dst, index):
    out, n_tr, n_ev = [], 0, 0
    for ex in torch.load(src, weights_only=False):
        key, n = ex["key"], len(ex["images"])
        keep, samples = set(), None
        if int(key[-8:], 16) % 2 == 0:
            if n >= 47:
                rng = np.random.default_rng(int(key[:8], 16))
                samples = [sample_frames(n, rng) for _ in range(3)]
                keep = {q for s in samples for q in s}
                n_tr += 1
        elif index.get(key):
            keep = set(index[key]["context"]) | set(index[key]["target"])
            n_ev += 1
        if not keep:
            continue
        e = {k: v for k, v in ex.items() if k != "images"}
        e["images"] = [ex["images"][q] if q in keep else torch.empty(0, dtype=torch.uint8) for q in range(n)]
        if samples is not None:
            e["dra_samples"] = samples
        out.append(e)
    tmp = dst.with_suffix(".tmp")
    torch.save(out, tmp)
    tmp.replace(dst)
    return n_tr, n_ev


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("index")
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--expect", type=int, default=0)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.load(open(a.index))
    done, tot = set(p.name for p in out.glob("*.torch")), [0, 0]
    while True:
        todo = [p for p in sorted(raw.glob("*.torch")) if p.name not in done]
        for p in todo:
            if (out / p.name).exists():
                done.add(p.name)
                continue
            n_tr, n_ev = slim(p, out / p.name, index)
            tot[0] += n_tr
            tot[1] += n_ev
            done.add(p.name)
            print(f"{p.name}: {n_tr} train, {n_ev} eval scenes; {(out / p.name).stat().st_size / 1e6:.1f} MB "
                  f"(raw {p.stat().st_size / 1e6:.0f} MB); total {len(done)} chunks, {tot[0]} train, {tot[1]} eval", flush=True)
            if a.delete:
                p.unlink()
        if len(done) >= a.expect:
            break
        time.sleep(20)
    if (raw / "index.json").exists():
        (out / "index.json").write_bytes((raw / "index.json").read_bytes())
    print("done", flush=True)
