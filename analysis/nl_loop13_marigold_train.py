"""Loop 13: explicit reflection maps for the training frames, from a pretrained single-image decomposition.

The explicit reflection layer of loop 13 takes its content from the non-diffuse residual of Marigold IID Lighting v1.1
(the same detector map 'marigold_res' that exists for the 483 analysis scenes: luminance of the residual, clipped to
[0, 1], fp16, ensemble 3, seed 0). This script computes the map for the context frames of the labelled training pairs.

  frames  (mvsplat env, from MVSplat/, PYTHONPATH=../analysis)  writes OUT/frames.pt with the frames that are needed
  maps    (marigold env)                                        writes OUT/maps.pt = {(scene index, frame): map}

Usage:
  python ../analysis/nl_loop13_marigold_train.py frames OUT --labels DIR_WITH_LABELS_PT
  python ../analysis/nl_loop13_marigold_train.py maps OUT
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["frames", "maps"])
ap.add_argument("out_dir")
ap.add_argument("--labels", default="")
args = ap.parse_args()
OUT = Path(args.out_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def frames():
    from nl_adapter import load_train_scenes
    from nl_common import PROJ
    scenes = load_train_scenes(PROJ / "datasets/re10k_subset/train")
    store = torch.load(Path(args.labels).resolve() / "labels.pt")
    keys = sorted({(s["scene"], f) for s in store for f in (s["i"], s["j"])})
    torch.save({"keys": keys, "images": torch.stack([scenes[sc]["image"][f] for sc, f in keys])}, OUT / "frames.pt")
    print(f"{len(keys)} frames of {len(store)} pairs", flush=True)


def maps():
    import diffusers
    from PIL import Image
    d = torch.load(OUT / "frames.pt")
    pipe = diffusers.MarigoldIntrinsicsPipeline.from_pretrained("prs-eth/marigold-iid-lighting-v1-1", variant="fp16", torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    out, t0 = {}, time.time()
    for n, (key, im) in enumerate(zip(d["keys"], d["images"])):
        pred = pipe(Image.fromarray(im.permute(1, 2, 0).numpy()), ensemble_size=3, generator=torch.Generator("cuda").manual_seed(0)).prediction
        out[tuple(key)] = torch.from_numpy(np.clip((pred[2] * LUMA).sum(-1), 0, 1)).half()
        if (n + 1) % 50 == 0 or n + 1 == len(d["keys"]):
            print(f"{n + 1}/{len(d['keys'])} frames, {(time.time() - t0) / 60:.1f} min", flush=True)
            torch.save(out, OUT / "maps.pt")


if __name__ == "__main__":
    {"frames": frames, "maps": maps}[args.mode]()
