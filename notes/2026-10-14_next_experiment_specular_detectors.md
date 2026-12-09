# Next experiment: learned specular and light detectors (planned 2026-10-14, run 2026-10-15)

## Goal
Measure whether a learned detector covers what the luminance rule (Y >= 0.92) misses, above all
unsaturated reflections on glossy surfaces (type C), before any detector is used in an analysis.

Types: A light sources and windows (saturated); B saturated highlights on glossy surfaces;
C unsaturated glossy reflections; D mirror and glass reflections; E glossy surfaces themselves.

## Candidates
| Detector | Output used | Expected types | Access |
|---|---|---|---|
| UnReflectAnything (Rota et al., CVPR 2026, arXiv 2512.09583) | highlight map of the Reflection Predictor head if exposed, else max(0, Y(I) - Y(I_diff)) | B, C | `pip install unreflectanything`, `unreflectanything download --weights`, MIT |
| Careaga and Aksoy, Colorful Diffuse Intrinsic (TOG 2024, arXiv 2409.13690) | positive residual `pos_res` (specularities and visible light sources) | A, B, C | `pip install https://github.com/compphoto/Intrinsic/archive/main.zip`, academic use only |

Install each in its own new environment (not `mvsplat` or `roma`). Downloaded code and weights are
third-party: keep them outside the project tree.

## Scenes
- Anchors (6): the MVSplat failure figure scenes 5fc4fbe044a044a1 (context 97/218, target 103) and
  d71d8269b397199e (context 80/152, target 137), and the team examples 26245c3bf975cb44:123,
  ff20a3e943ea6d63:122, 5206d9e5172df68f:56, eaa1d6038da0dcd2:242 (both contexts and the target).
- Coverage sample: 40 scenes drawn at random (seed 0) from the random-origin scenes of the 483.

## Measures (fixed before running)
1. Paper boxes (256 px; countertop x 115, y 151, w 58, h 75; microwave x 1, y 10, w 54, h 121):
   mean map inside the box / mean map outside, and share of box pixels in the mask.
2. Mask = map >= the method's own default threshold if it has one, else 0.1 (map in [0, 1]).
3. Agreement with the luminance rule on the anchors: share of luminance-rule pixels also flagged
   (recall of type A), share of flagged pixels outside the luminance mask (new coverage or false alarms).
4. Coverage sample: one panel per scene; the team marks yes / partly / no for "flags the reflections
   and lights that are visible" and "flags things that are not reflections or lights". 40 scenes give
   about +-15 percentage points (95 %) on each share.
5. Runtime per 256 px image and peak GPU memory (RTX 4060, 8 GB).
6. Added 2026-10-14 for the non-Lambertian RQ: on the targets of the 483 scenes, target |error| in
   the flagged region and its 12 px ring minus the rest, matched on GT edge contrast x brightness
   (30 strata, analysis/ring_contrast_check.py). Reference values: saturated light rings give a
   matched median of about -0.002 (no local excess); the two paper reflection boxes give +0.057
   and +0.067.

## Decision rule (fixed before running)
A detector is carried forward if on the anchors it flags the microwave box (box ratio >= 2 and
>= 30 % of box pixels) and keeps >= 70 % of the luminance rule's type A pixels, alone or as a union
with the luminance rule. Otherwise the claim stays restricted to bright light regions.

## Known limit that a better detector does not fix
The shape-change test fits a homography on RoMa matches in a 12 px band; glossy surfaces give few
matches (the countertop streak was detected but its IoU was undefined). For reflections the shape
nearly always changes with viewpoint (the image sits at the virtual depth), so a reflection needs a
different measure than IoU.

## Context from the 2026-10-14 checks
Oracle pair selection (outputs/oracle_pairs/analysis_report.txt): any selection cue can add at most
+0.32 dB on average over a cross-validated geometry rule (median scene 0 dB), so the detector's use
is the mechanism analysis and an intervention, not pair selection.

## Result (2026-10-15; outputs/specular_detectors/analysis_report.txt, robustness_report.txt)
- Run: 2,425 images (483 scenes + 2 paper scenes). UnReflectAnything 1.20 s/image, 4.7 GB (one image per pass;
  transformers pinned < 5 for its DINOv3 weights). Careaga & Aksoy 0.27 s/image, 3.6 GB.
- Decision rule: neither carried forward. Microwave box: UnReflectAnything ratio 7.0 but 0.3 % of pixels;
  Careaga & Aksoy ratio 3.9, 15.7 %. Countertop: 7.6 % and 72 %.
- Agreement with the luminance rule: UnReflectAnything mask holds 96 % of the rule's pixels and adds 12 % outside it
  (lamps, windows, ceiling lights); Careaga & Aksoy holds 72 % and 76 % of its mask lies outside (bright walls and
  ceilings near lights, unstable from frame to frame).
- Measure 6 (pre-registered, 30 strata): new-region excess > 0 for both (random medians +0.011 and +0.008, outlier same sign).
- Post hoc, 100 strata (10 gradient x 10 luminance deciles): UnReflectAnything +0.002 (54 % > 0), relative error -0.002
  -> brightness; Careaga & Aksoy +0.008 (75 %), relative error +0.011, outlier same -> survives; light ring stays below 0.
- Reading: off-the-shelf detectors do not isolate specular surfaces on RE10K; the residual's extra error sits in bright
  non-diffuse regions that are not clearly specular. Panels for the team's 40-scene review: outputs/specular_detectors/panels.
