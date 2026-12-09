# Detector stage, round 2: literature sweep and second detector run (planned 2026-11-07)

## Why
The project needs two stages that hold on their own: a detector of non-Lambertian regions, then the
method. Round 1 (notes/2026-10-14_next_experiment_specular_detectors.md) tried UnReflectAnything and
Careaga & Aksoy; neither passed. Round 2 adds detectors that work on different principles.

## Literature sweep (2026-11-07; [V] verified on the page, [S] search snippet, [M] memory)
- No public detector covers all five region types (A lights and windows, B saturated highlights,
  C unsaturated glossy reflections, D mirror and glass, E glossy surfaces) on real indoor frames.
- No real indoor dataset with highlight labels (B, C) was found. Validation sets exist for A (Lonoff,
  306 real indoor images [S]), D (PMD, MSD, Mirror3D, GDD, GSD [S]) and E (DMS labels [S]).
- Single image highlight methods (TSHRNet ICCV 2023 [V], SHIQ CVPR 2021, ProbLoRA ICCV 2025 [S],
  MM-SHR [V]) are trained on object scale data; SHIQ repository returned 404 [V].
- Intrinsic: Marigold IID Lighting v1.1 gives albedo, diffuse shading and a non-diffuse residual
  (Hypersim, indoor synthetic; diffusers MarigoldIntrinsicsPipeline) [V]; Marigold IID Appearance
  v1.1 gives albedo, roughness, metallicity (InteriorVerse) [V]. RGB<->X needs >= 12 GB [V];
  DiffusionRenderer needs A100 class GPUs [S].
- Material: DMS46 (Upchurch & Niu, ECCV 2022), 46 classes including metal, glass, mirror, ceramic,
  polished stone, tile [V: taxonomy and inference script read].
- Mirror: Detect Any Mirrors (CVPR 2025), weights on a SharePoint folder [V]; video mirror methods
  use inconsistent motion (VMD-Net, MG-VMD, MiD-VMD) [S].
- Open vocabulary: SAM 3 takes noun phrase prompts [V]; no paper evaluates "reflection" or
  "specular highlight" prompts [S].
- Multi view, label free: Ref-NeuS reflection score [S], MaterialRefGS photometric variation across
  views [V]. Recipe: warp one view into the other with depth and poses, mask occlusion, remove the
  exposure gain, score the residual.

## Detectors in this round (maps 256 x 256 in [0, 1], same 2,425 frames as round 1)
| Key | Detector | Map | Mask | Expected types |
|---|---|---|---|---|
| marigold_res | Marigold IID Lighting v1.1 | luminance of the non-diffuse residual (linear) | >= 0.1 (as Careaga) | B, C, (A) |
| marigold_gloss | Marigold IID Appearance v1.1 | 1 - roughness | >= 0.7 | E |
| dms_gloss | DMS46 | 1 on glossy classes (ceramic, engineered stone, glass, metal, mirror, polished stone, tile, water, whiteboard, clear plastic) | = 1 | D, E |
| sam3_light | SAM 3 prompts "lamp", "window", "ceiling light" | union of instance masks, score >= 0.5 | = 1 | A |
| sam3_reflect | SAM 3 prompts "mirror", "reflection", "glare" | as above | = 1 | B, C, D |
| twoview | photometric inconsistency: warp the partner view (other context; for a target, the nearer context) with Depth Anything V2 metric indoor depth, one global scale fitted by photometric search, occlusion and out of frame masked, per image colour gain removed | luminance residual | >= 0.1 | B, C, D |

The twoview map uses no MVSplat output, so it is not circular with MVSplat's error.

## Order
1. Anchors (6 scenes of round 1) and the 40 coverage scenes: all detectors.
2. Full 483 + 2 scenes for every detector that passes the rule below or adds new coverage on the panels.

## Measures and decision rule (same as round 1, fixed before running)
- Measures 1, 3, 4, 5, 6 of round 1, unchanged (paper boxes, agreement with the luminance rule,
  panels, runtime, matched target error excess in 30 strata, plus the 100 strata check).
- Gloss and highlight detectors (marigold_res, marigold_gloss, dms_gloss, sam3_reflect, twoview):
  carried forward if the microwave box ratio >= 2 and >= 30 % of its pixels are in the mask.
- Light detectors (sam3_light): judged on recall of the luminance rule's pixels (>= 70 %) and, on the
  panels, unsaturated windows and lamps the rule misses.
- Mirror class: no anchor contains a mirror; judged on the panels only.

## Stage 1 result (2026-11-07; outputs/specular_detectors/round2_stage1_report.txt, panels_round2/)
- Runtime per 256 px image (RTX 4060): Marigold Lighting 4.8 s (ensemble 3), Marigold Appearance 3.7 s,
  DMS46 0.05 s, two view 0.21 s, SAM 3 2.0 s for six prompts (vision features reused; 6.9 s without).
- Microwave rule: only sam3_reflect passes (32.6 % of box pixels, ratio 194); marigold_res 12.5 % (ratio
  6.7), dms_gloss 98.8 % but ratio 1.4 (mask is 72 % of the image), twoview 3.8 %, marigold_gloss 30.8 %
  but ratio 1.0. Countertop: marigold_res 47.5 %, sam3_reflect 21.5 %, twoview 20.4 %.
- Luminance rule pixels kept: marigold_res 80 %, sam3_light 67 %, dms_gloss 63 %, twoview 9 %.
- Panels (my visual check of 3 scenes, not the team's marking): marigold_res marks glass lamps,
  window panes and small highlights and is stable from frame to frame; marigold_gloss flips between
  whole walls and nothing (unstable, dropped); dms_gloss marks glass and frames but also large floor or
  wall areas in some frames; sam3_light marks lamps, ceiling fixtures and windows, stable; sam3_reflect
  is sparse (median 0.2 % of a target); twoview marks door edges and thin balusters (my reading of
  "near-camera" was not confirmed at scale: see the location check below).
- Measure 6 preview (40 scenes): new-region matched excess medians marigold_res +0.011 (76 % > 0),
  twoview +0.030 (90 %), sam3_reflect +0.010 (69 %, n 16), dms_gloss +0.005, sam3_light +0.002,
  marigold_gloss -0.004.
- Full run (485 scenes): sam3_light, sam3_reflect, marigold_res, dms_gloss, twoview. marigold_gloss dropped.

## Full result (2026-11-07; outputs/specular_detectors/round2_full_report.txt, analysis/specular_detectors_round2_full.py)
Matched target |error| excess of the 'new' region (mask outside the luminance rule), random scenes,
medians; 30 strata (pre-registered) / 100 strata / 100 strata relative error; outlier scenes same sign
unless noted:
| Detector | 30 | 100 | relative | Reading |
|---|---|---|---|---|
| marigold_res | +0.012 (81 %) | +0.010 | +0.012 | survives every control, both scene groups |
| intrinsic (round 1) | +0.008 | +0.008 | +0.011 | survives |
| sam3_reflect | +0.008 (n 146) | +0.005 | +0.006 | survives, sparse |
| dms_gloss | +0.003 | +0.002 | +0.004 | near 0; outlier scenes not significant |
| ura (round 1) | +0.011 | +0.002 | -0.002 | brightness |
| sam3_light | -0.001 | -0.002 | -0.002 | none (lights themselves carry no excess) |
| twoview | +0.031 | +0.030 | +0.077 | largest, but see below |

- twoview is not a valid validation here: on a target image it warps the nearer context into the
  target and compares, which is a crude novel view synthesis error with monocular depth, so it
  predicts MVSplat's target error by construction. Its masks are not at the border or near the camera
  (border share 25 %, depth percentile 50). Only the context-to-context version is input-only; it
  must be evaluated by carrying it to the target (method stage).
- Location on the context views: no detector concentrates at the border (20-33 % vs 34 % uniform) or
  near the camera (depth percentiles 50-76).
- Agreement: target-mask IoU between detectors is 0.02-0.23 except ura x luminance rule 0.72; the
  detectors mark different regions.
- Material class alone (dms_gloss) carries almost no excess, while appearance residuals (marigold_res,
  intrinsic) do: the error sits where the image shows a non-diffuse component, not on glossy materials
  as such.
- Coverage rule: still only sam3_reflect passes; marigold_res covers 12.5 % of the microwave box at the
  preset 0.1 on an up-to-scale map (not re-tuned on the single anchor).
- Remaining confound: exposure (bright non-diffuse regions); no real indoor highlight labels exist, so
  a 30-50 frame hand-labelled set is needed to measure precision and recall.
