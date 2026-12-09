# Check that the swap / mirror augmentations give geometrically valid samples: MVSplat's target PSNR should stay similar
import numpy as np, torch, sys
sys.path.insert(0, "../analysis")
import nl_dra as D
from nl_common import load_model, blend_buffers, psnr_t
enc, _ = load_model()
c = "../outputs/nl_methods/dra_cache_test"
frames, meta = np.load(c + "/frames.npy", mmap_mode="r"), dict(np.load(c + "/meta.npz"))
with torch.no_grad():
    for i in (0, 500, 1000, 2000, 3000):
        out = []
        for sw, fl in ((False, False), (True, False), (False, True), (True, True)):
            ctx, tgt = D.cache_batch(frames, meta, i, swap=sw, flip=fl)
            b = blend_buffers(enc(ctx, 0, deterministic=False), ctx, tgt)
            out.append(psnr_t(tgt["image"][0], b["base"]).mean().item())
        print(i, " ".join(f"{x:.2f}" for x in out), "(plain, swap, flip, both)")
