"""Diagnostic for the two-layer idea: does the non-diffuse residual of a region move between the views like a layer
at its own (virtual) depth, or like paint on the surface?

Physics: a planar glossy surface shows a mirror image of the light source. The image is view-consistent at the
virtual depth  d_virtual = d_surface + d_source  along the reflected ray, so between two cameras the highlight has the
parallax of a point behind the surface, not of the surface itself. A one-layer model (one Gaussian per pixel) has to
put the highlight at the surface depth, or the surface texture at the virtual depth.

Per scene and context view a (b = the other view), for every connected region of the unsaturated residual mask
(Careaga and Aksoy positive residual luminance >= 0.1, outside the saturated light regions, >= 150 px):
  1. plane sweep of the residual map over the MVSplat inverse-depth candidates at or behind the surface (a mirror
     image cannot lie in front of the reflector): cost_k = 1 - zero-mean normalised cross-correlation of S_a and
     S_b warped by a fronto-parallel plane at depth d_k, over the region dilated by 6 px  ->  d_res = argmin
  2. the same sweep on the image luminance (gain-corrected by the median ratio)  ->  d_img
  3. d_surf = median MVSplat depth of the region, d_mono = median monocular depth mapped to the MVSplat scale
  4. target test: predict the residual map of each target frame by moving S_a with the plane at d_res, and with the
     plane at d_surf; error = mean |S_t - prediction| over the pixels where S_t or a prediction exceeds 0.05

No GPU and no MVSplat forward pass: stored depth, poses and residual maps only.

Usage:  python analysis/nl_diag_virtual_depth.py OUT_DIR
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, label

PROJ = Path(__file__).resolve().parent.parent
O = PROJ / "outputs"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
INTERNALS, DET, MONO = O / "stage3_lighting" / "internals", O / "specular_detectors", O / "nl_methods" / "mono_depth"
HW, D = 256, 128
LUMA = torch.tensor([0.299, 0.587, 0.114])
g1 = (torch.arange(HW) + 0.5) / HW
ys, xs = torch.meshgrid(g1, g1, indexing="ij")
PIX = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(-1, 3)  # (P, 3)
CAND = 1.0 / (1 / 100 + torch.linspace(0, 1, D) * (1 - 1 / 100))  # depth of candidate k (k = 0 far, 127 near)


def bright(lum):
    from scipy.ndimage import binary_opening
    m = binary_opening(lum >= 0.92, iterations=1)
    lab, n = label(m)
    if n == 0:
        return m
    sizes = np.bincount(lab.ravel())[1:]
    return np.isin(lab, np.flatnonzero(sizes >= 150) + 1)


def plane_map(K_from, c2w_from, K_plane, c2w_plane, d, K_to=None, c2w_to=None):
    """For every pixel of camera 'from', intersect its ray with the plane z = d of camera 'plane', then project the
    point into camera 'to' (default: the plane camera). Returns uv (P, 2) in [0, 1] and validity."""
    if K_to is None:
        K_to, c2w_to = K_plane, c2w_plane
    w2p = torch.linalg.inv(c2w_plane)
    rel = w2p @ c2w_from  # from -> plane camera
    dirs = PIX @ torch.linalg.inv(K_from).T  # (P, 3), z = 1 in 'from'
    r = dirs @ rel[:3, :3].T
    o = rel[:3, 3]
    s = (d - o[2]) / r[:, 2].clamp(min=1e-6)
    pts_p = o + s[:, None] * r  # in plane camera
    ok = (s > 0) & (r[:, 2] > 1e-6)
    p2t = torch.linalg.inv(c2w_to) @ c2w_plane
    pc = pts_p @ p2t[:3, :3].T + p2t[:3, 3]
    uv = pc @ K_to.T
    uv = uv[:, :2] / uv[:, 2:3].clamp(min=1e-6)
    ok = ok & (pc[:, 2] > 1e-6) & (uv > 0).all(-1) & (uv < 1).all(-1)
    return uv, ok


def sample(img, uv):
    """img (C, H, W), uv (P, 2) in [0, 1] -> (C, P)."""
    return F.grid_sample(img[None], (uv * 2 - 1).reshape(1, HW, HW, 2), mode="bilinear", align_corners=False)[0].reshape(img.shape[0], -1)


def main():
    scenes = sorted(p.stem for p in INTERNALS.glob("*.npz"))
    fh = open(OUT / "regions.csv", "w", newline="")
    w = None
    for si, scene in enumerate(scenes):
        z = np.load(INTERNALS / f"{scene}.npz")
        res = np.load(DET / "intrinsic" / f"{scene}.npz")
        mono = np.load(MONO / f"{scene}.npz")["depth"].astype(np.float32) if (MONO / f"{scene}.npz").exists() else None
        ctx = torch.from_numpy(z["context"].astype(np.float32) / 255)
        Y = (ctx * LUMA[None, :, None, None]).sum(1)  # (2, H, W)
        S = torch.stack([torch.from_numpy(res[f"ctx{v}"].astype(np.float32)) for v in range(2)])
        K, c2w = torch.from_numpy(z["ctx_K"]), torch.from_numpy(z["ctx_c2w"])
        Kt, c2wt = torch.from_numpy(z["tgt_K"]), torch.from_numpy(z["tgt_c2w"])
        tidx = [int(t) for t in z["target_index"]]
        St = [torch.from_numpy(res[f"t{t}"].astype(np.float32)) if f"t{t}" in res.files else None for t in tidx]
        for a, b in ((0, 1), (1, 0)):
            zdepth = torch.from_numpy(z["depth"][a].astype(np.float32)) / (PIX @ torch.linalg.inv(K[a]).T).norm(dim=-1).reshape(HW, HW)
            mask = (S[a].numpy() >= 0.1) & ~bright(Y[a].numpy())
            lab, n = label(mask)
            if n == 0:
                continue
            # warped partner maps for all candidates once per view: (D, P)
            Sb, Yb, ok = [], [], []
            for k in range(D):
                uv, v = plane_map(K[a], c2w[a], K[a], c2w[a], CAND[k], K[b], c2w[b])
                both = sample(torch.stack([S[b], Y[b]]), uv)
                Sb.append(both[0])
                Yb.append(both[1])
                ok.append(v)
            Sb, Yb, ok = torch.stack(Sb), torch.stack(Yb), torch.stack(ok)
            mono_z = None
            if mono is not None:
                u, t = 1 / torch.from_numpy(mono[a]).reshape(-1), 1 / zdepth.reshape(-1)
                fit = torch.from_numpy(~mask.reshape(-1))
                A = torch.stack([u[fit], torch.ones(int(fit.sum()))], 1)
                sol = torch.linalg.lstsq(A, t[fit][:, None]).solution[:, 0]
                mono_z = 1 / (sol[0] * u + sol[1]).clamp(min=0.01, max=1.0)
            for r in range(1, n + 1):
                reg = lab == r
                area = int(reg.sum())
                if area < 150:
                    continue
                regd = torch.from_numpy(binary_dilation(reg, iterations=6)).reshape(-1)
                regt = torch.from_numpy(reg).reshape(-1)
                valid = ok & regd[None]
                frac = valid.float().sum(1) / regd.sum()
                # 1 - zero-mean normalised cross-correlation of the residual maps over the dilated region
                nv = valid.sum(1).clamp(min=1)
                sa = S[a].reshape(-1)[None].expand(D, -1)
                ma, mb = (sa * valid).sum(1) / nv, (Sb * valid).sum(1) / nv
                da, db = (sa - ma[:, None]) * valid, (Sb - mb[:, None]) * valid
                cs = 1 - (da * db).sum(1) / ((da**2).sum(1).sqrt() * (db**2).sum(1).sqrt()).clamp(min=1e-6)
                gain = torch.stack([(Y[a].reshape(-1)[valid[k]] / Yb[k][valid[k]].clamp(min=0.02)).median() if valid[k].sum() > 20 else torch.tensor(1.0) for k in range(D)])
                ci = ((gain[:, None] * Yb - Y[a].reshape(-1)[None]).abs() * valid).sum(1) / valid.sum(1).clamp(min=1)
                good = frac >= 0.7
                if good.sum() < 20:
                    continue
                d_surf = float(zdepth.reshape(-1)[regt].median())
                k_surf = int((CAND - d_surf).abs().argmin())
                # a mirror image lies at or behind the reflecting surface: search the residual only at depths >= the surface
                behind = torch.arange(D) <= k_surf + 2
                cs_m = torch.where(good & behind, cs, torch.full_like(cs, 9.0))
                ci_m = torch.where(good, ci, torch.full_like(ci, 9.0))
                k_res, k_img = int(cs_m.argmin()), int(ci_m.argmin())
                row = {"scene": scene, "view": a, "region": r, "area": area, "mean_res": float(S[a].reshape(-1)[regt].mean()),
                       "d_surf": d_surf, "k_surf": k_surf, "k_res": k_res, "k_img": k_img, "d_res": float(CAND[k_res]), "d_img": float(CAND[k_img]),
                       "cost_res_min": float(cs_m[k_res]), "cost_res_surf": float(cs[k_surf]) if good[k_surf] else "",
                       "cost_res_median": float(cs[good].median()), "cost_img_min": float(ci_m[k_img]),
                       "cost_img_surf": float(ci[k_surf]) if good[k_surf] else "", "cost_img_at_res": float(ci[k_res]),
                       "d_mono": float(mono_z[regt].median()) if mono_z is not None else "",
                       "bins_valid": int(good.sum())}
                # target test
                e_res, e_surf, e_zero, n_t = [], [], [], 0
                for ti in range(len(tidx)):
                    if St[ti] is None:
                        continue
                    preds = []
                    for d in (CAND[k_res], torch.tensor(d_surf)):
                        uv, v = plane_map(Kt[ti], c2wt[ti], K[a], c2w[a], d)
                        src = S[a] * torch.from_numpy(binary_dilation(reg, iterations=6)).float()
                        preds.append(sample(src[None], uv)[0] * v)
                    st = St[ti].reshape(-1)
                    # footprint: where the moved region lands under either hypothesis
                    foot = torch.zeros(HW * HW, dtype=torch.bool)
                    for d in (CAND[k_res], torch.tensor(d_surf)):
                        uv, v = plane_map(Kt[ti], c2wt[ti], K[a], c2w[a], d)
                        foot |= (sample(torch.from_numpy(binary_dilation(reg, iterations=6)).float()[None], uv)[0] > 0.5) & v
                    if foot.sum() < 100:
                        continue
                    e_res.append(float((st - preds[0]).abs()[foot].mean()))
                    e_surf.append(float((st - preds[1]).abs()[foot].mean()))
                    e_zero.append(float(st.abs()[foot].mean()))
                    n_t += 1
                row.update({"n_targets": n_t, "tgt_err_res": np.mean(e_res) if n_t else "", "tgt_err_surf": np.mean(e_surf) if n_t else "",
                            "tgt_err_zero": np.mean(e_zero) if n_t else ""})
                if w is None:
                    w = csv.DictWriter(fh, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
        fh.flush()
        if si + 1 in (1, 5) or (si + 1) % 50 == 0:
            print(f"{si + 1}/{len(scenes)} scenes", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
