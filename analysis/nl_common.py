"""Shared code for the non-Lambertian method experiments (2026-11-28).

Loads the frozen MVSplat RE10K checkpoint and the 483 analysis scenes (stage 3 index) from the stored
internals files, so that every intervention is rendered from exactly the same inputs as the baseline
predictions that the detector study used.

Run from MVSplat/ in the mvsplat environment:  python ../analysis/<script>.py ...
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_opening, label

REPO = Path(".").resolve()
PROJ = REPO.parent
O = PROJ / "outputs"
INTERNALS = O / "stage3_lighting" / "internals"
DET = O / "specular_detectors"
sys.path.insert(0, str(REPO))

from hydra import compose, initialize_config_dir  # noqa: E402
from jaxtyping import install_import_hook  # noqa: E402

with install_import_hook(("src",), ("beartype", "beartype")):
    from src.config import load_typed_root_config
    from src.global_cfg import set_cfg
    from src.model.decoder import get_decoder
    from src.model.decoder.cuda_splatting import render_cuda
    from src.model.encoder import get_encoder
    from src.model.types import Gaussians

torch.set_float32_matmul_precision("high")  # same as src/main.py
DEV = torch.device("cuda")
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
HW = 256
NPIX = HW * HW
SH_C0 = 0.28209479177387814


def scenes_all():
    return sorted(p.stem for p in INTERNALS.glob("*.npz"))


def split_of(scene):
    """0 = development half, 1 = held-out half (fixed by the scene hash)."""
    return int(scene[:8], 16) % 2


def load_model():
    with initialize_config_dir(config_dir=str(REPO / "config"), version_base=None):
        cfg_dict = compose("main", overrides=["+experiment=re10k", "mode=test", "dataset/view_sampler=evaluation",
                                              f"dataset.roots=[{REPO / 'datasets/re10k'}]",
                                              f"dataset.view_sampler.index_path={REPO / 'assets/evaluation_index_re10k.json'}"])
    cfg = load_typed_root_config(cfg_dict)
    set_cfg(cfg_dict)
    encoder, _ = get_encoder(cfg.model.encoder)
    decoder = get_decoder(cfg.model.decoder, cfg.dataset)
    state = torch.load(REPO / "checkpoints/re10k.ckpt", map_location="cpu")["state_dict"]
    encoder.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")})
    return encoder.to(DEV).eval(), decoder.to(DEV).eval()


def load_scene(scene):
    """Context and target tensors of one scene, on the GPU, in the layout the encoder expects."""
    z = np.load(INTERNALS / f"{scene}.npz")
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)  # noqa: E731
    nt = len(z["target_index"])
    ctx = {"image": f(z["context"]).float()[None] / 255, "extrinsics": f(z["ctx_c2w"])[None], "intrinsics": f(z["ctx_K"])[None],
           "near": torch.full((1, 2), 1.0, device=DEV), "far": torch.full((1, 2), 100.0, device=DEV)}
    tgt = {"image": f(z["target_gt"]).float()[None] / 255, "extrinsics": f(z["tgt_c2w"])[None], "intrinsics": f(z["tgt_K"])[None],
           "near": torch.full((1, nt), 1.0, device=DEV), "far": torch.full((1, nt), 100.0, device=DEV)}
    meta = {"context_index": [int(i) for i in z["context_index"]], "target_index": [int(i) for i in z["target_index"]],
            "target_pred_u8": z["target_pred"], "target_gt_u8": z["target_gt"], "context_u8": z["context"],
            "depth_base": z["depth"].astype(np.float32)}
    return ctx, tgt, meta


def render(g, tgt, colors=None):
    """Render Gaussians at all target poses. colors: optional (G, 3) fixed colours instead of the harmonics."""
    ext, K = tgt["extrinsics"][0], tgt["intrinsics"][0]
    v = ext.shape[0]
    rep = lambda a: a.expand(v, *a.shape[1:])  # noqa: E731
    bg = torch.zeros((v, 3), device=DEV)
    if colors is None:
        return render_cuda(ext, K, tgt["near"][0], tgt["far"][0], (HW, HW), bg, rep(g.means), rep(g.covariances),
                           rep(g.harmonics), rep(g.opacities))
    return render_cuda(ext, K, tgt["near"][0], tgt["far"][0], (HW, HW), bg, rep(g.means), rep(g.covariances),
                       rep(colors[None, :, :, None]), rep(g.opacities), use_sh=False)


def render_per_view_colors(g, tgt, colors_per_target):
    """colors_per_target: (V, G, 3) fixed colours that differ per target view (for example view-space depth)."""
    ext, K = tgt["extrinsics"][0], tgt["intrinsics"][0]
    v = ext.shape[0]
    rep = lambda a: a.expand(v, *a.shape[1:])  # noqa: E731
    bg = torch.zeros((v, 3), device=DEV)
    return render_cuda(ext, K, tgt["near"][0], tgt["far"][0], (HW, HW), bg, rep(g.means), rep(g.covariances),
                       colors_per_target[..., None], rep(g.opacities), use_sh=False)


def with_harmonics(g, harmonics):
    return Gaussians(g.means, g.covariances, harmonics, g.opacities)


def with_fields(g, means=None, covariances=None, harmonics=None, opacities=None):
    return Gaussians(g.means if means is None else means, g.covariances if covariances is None else covariances,
                     g.harmonics if harmonics is None else harmonics, g.opacities if opacities is None else opacities)


def view_space_depth(g, tgt):
    """(V, G) depth of every Gaussian centre in each target camera."""
    w2c = torch.linalg.inv(tgt["extrinsics"][0])  # (V, 4, 4)
    m = g.means[0]  # (G, 3)
    return torch.einsum("vij,gj->vgi", w2c[:, :3, :3], m)[..., 2] + w2c[:, None, 2, 3]


def lum_np(img_u8):
    return (img_u8.astype(np.float32) / 255 * LUMA[:, None, None]).sum(0)


def bright(img_u8):
    """Stage 5 luminance rule: Y >= 0.92, 1 px opening, components of at least 150 px."""
    m = binary_opening(lum_np(img_u8) >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def detector_maps(scene, names=("marigold_res", "intrinsic", "sam3_reflect")):
    return {d: np.load(DET / d / f"{scene}.npz") for d in names}


THRESH = {"marigold_res": 0.1, "intrinsic": 0.1, "sam3_reflect": 0.5, "sam3_light": 0.5, "dms_gloss": 0.5, "ura": 0.3, "twoview": 0.1}


def target_regions(scene, meta, maps=None):
    """Per target: boolean masks of the evaluation regions on the ground-truth target image.

    nl      non-Lambertian appearance: Marigold non-diffuse residual >= 0.1, or Careaga and Aksoy residual >= 0.1,
            or SAM 3 'mirror / reflection / glare' masks (the three detectors that kept a matched error excess)
    lum     saturated light region of the luminance rule (windows, lamps)
    nlnew   nl outside lum (unsaturated non-Lambertian appearance)
    rest    neither nl nor lum
    """
    maps = maps or detector_maps(scene)
    out = []
    for k, t in enumerate(meta["target_index"]):
        nl = np.zeros((HW, HW), bool)
        for d, z in maps.items():
            key = f"t{t}"
            if key in z.files:
                nl |= z[key].astype(np.float32) >= THRESH[d]
        lm = bright(meta["target_gt_u8"][k])
        out.append({"all": np.ones((HW, HW), bool), "nl": nl, "lum": lm, "nlnew": nl & ~lm, "rest": ~nl & ~lm})
    return out


def psnr_t(gt, pred):
    mse = ((gt.clamp(0, 1) - pred.clamp(0, 1)) ** 2).flatten(1).mean(1)
    return -10 * torch.log10(mse)


class Recorder:
    """Writes targets.csv (image metrics per target and variant) and regions.csv (error sums per region)."""

    def __init__(self, out_dir):
        import csv
        import lpips
        self.csv = csv
        self.fr = open(out_dir / "regions.csv", "w", newline="")
        self.ft = open(out_dir / "targets.csv", "w", newline="")
        self.wr = csv.writer(self.fr)
        self.wr.writerow(["scene", "split", "target", "variant", "region", "n", "sse", "sae"])
        self.wt = None
        self.lp = lpips.LPIPS(net="vgg", verbose=False).to(DEV)

    def add(self, scene, meta, gt, variants, regions, extra=None):
        """gt (V, 3, H, W); variants: name -> (V, 3, H, W); regions: list over targets of name -> bool array;
        extra: optional list over targets of dicts with additional scalar columns."""
        from skimage.metrics import structural_similarity
        for v in range(gt.shape[0]):
            row = {"scene": scene, "split": split_of(scene), "target": meta["target_index"][v]}
            if extra is not None:
                row.update(extra[v])
            masks = {rn: torch.from_numpy(rm).to(DEV) for rn, rm in regions[v].items()}
            for name, img in variants.items():
                p = img[v].clamp(0, 1)
                row[f"psnr_{name}"] = float(psnr_t(gt[v][None], p[None]))
                row[f"lpips_{name}"] = float(self.lp(gt[v][None] * 2 - 1, p[None] * 2 - 1))
                row[f"ssim_{name}"] = float(structural_similarity(gt[v].cpu().numpy(), p.cpu().numpy(), win_size=11,
                                                                  gaussian_weights=True, channel_axis=0, data_range=1.0))
                sq, ab = ((p - gt[v]) ** 2).mean(0), (p - gt[v]).abs().mean(0)
                for rn, m in masks.items():
                    self.wr.writerow([scene, split_of(scene), meta["target_index"][v], name, rn, int(m.sum()),
                                      f"{float(sq[m].sum()):.6f}", f"{float(ab[m].sum()):.5f}"])
            if self.wt is None:
                self.wt = self.csv.DictWriter(self.ft, fieldnames=list(row.keys()))
                self.wt.writeheader()
            self.wt.writerow(row)
        self.fr.flush()
        self.ft.flush()


def ctx_zdepth(g, ctx):
    """(2, NPIX) depth along the optical axis of every Gaussian centre in its own context camera."""
    w2c = torch.linalg.inv(ctx["extrinsics"][0])
    m = g.means[0].reshape(2, NPIX, 3)
    return torch.einsum("vij,vpj->vpi", w2c[:, :3, :3], m)[..., 2] + w2c[:, None, 2, 3]


def set_depth(g, ctx, z_new, mask):
    """Move the Gaussians selected by mask (2, NPIX) along their camera rays to depth z_new (2, NPIX); the
    covariance is scaled with the depth ratio, as MVSplat scales its Gaussians with depth."""
    o = ctx["extrinsics"][0][:, :3, 3]
    m = g.means[0].reshape(2, NPIX, 3)
    r = torch.where(mask, z_new / ctx_zdepth(g, ctx).clamp(min=1e-3), torch.ones_like(z_new))
    means = (o[:, None] + (m - o[:, None]) * r[..., None]).reshape(1, 2 * NPIX, 3)
    cov = (g.covariances[0].reshape(2, NPIX, 3, 3) * (r**2)[..., None, None]).reshape(1, 2 * NPIX, 3, 3)
    return with_fields(g, means=means, covariances=cov)


def context_regions(scene, meta, maps=None):
    """Per context view: nl and nlnew masks (same detectors and thresholds as target_regions), (2, H, W) bool each."""
    maps = maps or detector_maps(scene)
    nl = np.zeros((2, HW, HW), bool)
    for v in range(2):
        for d, z in maps.items():
            nl[v] |= z[f"ctx{v}"].astype(np.float32) >= THRESH[d]
    lm = np.stack([bright(meta["context_u8"][v]) for v in range(2)])
    return {"nl": nl, "lum": lm, "nlnew": nl & ~lm}


EPS_W = 1e-4


def reweight(K1, K2, W1, W2, A, w):
    """Target colour when view 1 gets weight w and view 2 gets 1 - w; w = 0.5 reproduces the joint render K1 + K2."""
    num = w * K1 + (1 - w) * K2
    den = w * W1 + (1 - w) * W2
    return torch.where(den > EPS_W, A * num / den.clamp(min=EPS_W), K1 + K2)


def blend_buffers(g, ctx, tgt, extra=False):
    """Per target pixel, the contribution of each context view inside the joint render of the frozen model.

    extra=True adds, per view, the mean opacity of the contributing Gaussians (op1, op2: MVSplat derives opacity from
    its matching confidence) and their mean depth in their own context camera (zc1, zc2: compared with z1, z2 it tells
    whether the target looks at the surface from closer or from farther than the context view did).

    base (V, 3, H, W)   joint render
    K1, K2              colour contributed by the Gaussians of view 1 / view 2 (K1 + K2 = base)
    W1, W2 (V, 1, H, W) compositing weight of each view (W1 + W2 = A, the accumulated alpha)
    z1, z2              mean depth, in the target camera, of each view's contribution (0 where it has none)
    th1, th2            angle between the target ray and the ray of context camera 1 / 2 at the rendered surface point
    w_ulr               Unstructured Lumigraph weight of view 1: th2 / (th1 + th2)
    w_pos (V, 1, 1, 1)  the same from camera centre distances only
    """
    V = tgt["extrinsics"].shape[1]
    base = render(g, tgt)
    h = g.harmonics.clone()
    h[:, NPIX:] = 0
    h[:, NPIX:, :, 0] = -10.0  # the rasteriser adds 0.5 and clamps at 0, so this gives colour 0
    K1 = render(with_harmonics(g, h), tgt)
    K2 = (base - K1).clamp(min=0)
    z = view_space_depth(g, tgt)  # (V, G)
    ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
    ind[:, :NPIX, 0] = 1
    ind[:, NPIX:, 1] = 1
    aux = render_per_view_colors(g, tgt, ind)
    W1, W2 = aux[:, 0:1], aux[:, 1:2]
    ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
    ind[:, :NPIX, 0] = z[:, :NPIX] / 100.0
    ind[:, NPIX:, 1] = z[:, NPIX:] / 100.0
    aux = render_per_view_colors(g, tgt, ind) * 100.0
    Z1, Z2 = aux[:, 0:1], aux[:, 1:2]
    A = W1 + W2
    depth = (Z1 + Z2) / A.clamp(min=EPS_W)
    z1 = torch.where(W1 > 0.02, Z1 / W1.clamp(min=EPS_W), torch.zeros_like(Z1))
    z2 = torch.where(W2 > 0.02, Z2 / W2.clamp(min=EPS_W), torch.zeros_like(Z2))

    Kt, c2w = tgt["intrinsics"][0], tgt["extrinsics"][0]
    g1 = (torch.arange(HW, device=DEV) + 0.5) / HW
    ys, xs = torch.meshgrid(g1, g1, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)
    pts = torch.einsum("vij,pj->vpi", torch.linalg.inv(Kt), pix) * depth.reshape(V, -1, 1)
    pts = torch.einsum("vij,vpj->vpi", c2w[:, :3, :3], pts) + c2w[:, None, :3, 3]
    o_c = ctx["extrinsics"][0][:, :3, 3]
    ray_t = torch.nn.functional.normalize(pts - c2w[:, None, :3, 3], dim=-1)
    th = [torch.arccos((ray_t * torch.nn.functional.normalize(pts - o_c[v], dim=-1)).sum(-1).clamp(-1, 1)).reshape(V, 1, HW, HW) for v in (0, 1)]
    d = [(c2w[:, :3, 3] - o_c[v]).norm(dim=-1) for v in (0, 1)]
    out = {"base": base, "K1": K1, "K2": K2, "W1": W1, "W2": W2, "A": A, "z1": z1, "z2": z2, "depth": depth,
           "th1": th[0], "th2": th[1], "w_ulr": th[1] / (th[0] + th[1] + 1e-8),
           "w_pos": (d[1] / (d[0] + d[1] + 1e-8)).reshape(V, 1, 1, 1),
           "ctx_means": g.means[0].reshape(2, NPIX, 3)}  # 12/9: 3D point of every context pixel (two-layer decomposition)
    if extra:
        zc = ctx_zdepth(g, ctx).reshape(-1) / 100.0  # (G,)
        op = g.opacities[0]
        for name, attr in (("op", op), ("zc", zc)):
            ind = torch.zeros((V, 2 * NPIX, 3), device=DEV)
            ind[:, :NPIX, 0] = attr[:NPIX]
            ind[:, NPIX:, 1] = attr[NPIX:]
            aux = render_per_view_colors(g, tgt, ind)
            scale = 100.0 if name == "zc" else 1.0
            out[name + "1"] = torch.where(W1 > 0.02, scale * aux[:, 0:1] / W1.clamp(min=EPS_W), torch.zeros_like(W1))
            out[name + "2"] = torch.where(W2 > 0.02, scale * aux[:, 1:2] / W2.clamp(min=EPS_W), torch.zeros_like(W2))
    return out


def exposure_gain(b):
    """Per target, per channel gain g (V, 3, 1, 1) that maps the mean colour of view 1 to that of view 2: the median
    ratio over the pixels both views contribute to (1 if there are fewer than 500 such pixels), limited to [0.5, 2]."""
    K1, K2, W1, W2, A = b["K1"], b["K2"], b["W1"], b["W2"], b["A"]
    both = (W1 > 0.2 * A) & (W2 > 0.2 * A) & (A > 0.3)
    m1, m2 = K1 / W1.clamp(min=EPS_W), K2 / W2.clamp(min=EPS_W)
    V = K1.shape[0]
    g = torch.ones((V, 3, 1, 1), device=DEV)
    for v in range(V):
        bm = both[v, 0]
        if bm.sum() > 500:
            g[v, :, 0, 0] = torch.stack([(m2[v, c][bm] / m1[v, c][bm].clamp(min=0.02)).median() for c in range(3)]).clamp(0.5, 2.0)
    return g


def ulr_gain(b):
    """Angular weighting after both views are brought to one exposure, interpolated in log space by the target position:
    view 1 is multiplied by g^(1 - w_pos) and view 2 by g^(-w_pos)."""
    g, wp = exposure_gain(b), b["w_pos"]
    return reweight(b["K1"] * g ** (1 - wp), b["K2"] * g ** (-wp), b["W1"], b["W2"], b["A"], b["w_ulr"])
