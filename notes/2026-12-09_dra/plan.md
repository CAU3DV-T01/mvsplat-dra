# Loop 14: Deferred Reflection Adapter (DRA). 설계와 사전 고정한 판정 규칙 (2026-12-09, 실행 전)

## 1. 한 문단 요약

Loop 9~13의 adapter는 모두 **context view의 Gaussian을 target 카메라를 모르는 채로** 고쳤고, 모두 항등으로 돌아가거나 PSNR을 잃었습니다. 지금까지 이득을 낸 개입은 target 카메라를 쓴 각도 가중(ULR, 전체 test +0.37 dB) 하나뿐입니다. 반사 층 자체는 장면별로 gate를 맞추면 작동했습니다(Marigold 내용, 초과 오차 −28%). 실패한 것은 gate를 context view 두 장에서 예측하는 일이었습니다. DRA는 3DGS-DR이 3DGS에서 했던 것처럼 반사 항을 **Gaussian에서 target 영상 공간으로 미룹니다(deferred).** target 시점에서는 두 view가 표면 점과 가상 깊이의 점에서 보이는 색을 직접 비교할 수 있으므로, 이 위치에서 gate를 정합니다. 학습 자료는 35 장면에서 약 3,000 장면으로 늘립니다.

## 2. 문헌 근거 (Awesome-3D-Non-Lambertian 목록에서 옮긴 요소)

목록(약 140편)에는 feed forward 방법이 없습니다. 모두 장면별 최적화입니다. 그래서 방법을 그대로 옮기지 않고, 고정된 MVSplat 위의 작은 모듈로 옮길 수 있는 **구조**만 가져왔습니다.

| 가져온 구조 | 근거 논문 (목록의 분류) | DRA에서의 형태 |
|---|---|---|
| 반사를 화면 공간에서 합성: C' = (1 − R)·C_d + R·E | 3DGS-DR (SIGGRAPH 2024), DeferredGS (TPAMI 2025), RGS-DR (3DV 2026) (GS, view-dependent decomposition / inverse rendering) | C = C_T + β·(E − C_T), β와 E를 target 영상에서 예측 |
| 반사/투과 층은 표면 뒤 가상 깊이에 있음: I = I_t + β·I_r | NeRFReN (CVPR 2022), Neural Transmitted Radiance Fields (NeurIPS 2022), TR-Gaussians (2025), MirrorGaussian (ECCV 2024) (transmitted / reflected decomposition, mirrors) | target 광선 위 m·d (m = 1.5, 2.5, 4) 점을 두 context 영상에서 조회한 색을 E의 후보로 사용 |
| specular 항은 시선 방향이 아니라 반사 방향과 normal로 조건화 | Ref-NeRF (CVPR 2022), GaussianShader (CVPR 2024), Ref-GS (CVPR 2025), Spec-Gaussian (NeurIPS 2024) (directional encoding) | 렌더링 depth의 normal, target 반사 광선, target과 두 context 광선의 cos(Fresnel 단서)를 입력으로 |
| 시점에 가까운 view를 더 믿는 blending | ULR (2001), IBRNet, 우리 Loop 1 | C_T는 각도 가중에서 출발하고 logit 보정만 학습 |

## 3. 모델

target 픽셀마다 (고정된 MVSplat의 출력과 두 context 영상에서 모두 계산, target 영상은 쓰지 않음):

- 투과(Lambertian) 항: C_T = reweight(K_1, K_2, W_1, W_2, A, w), w = σ(logit(w_ulr) + Δℓ)
- 반사 항: E = Σ_k π_k F_k + 0.5·tanh(ρ). 후보 F_k는 C_T, 표면 점에서 조회한 두 context 색, 가상 점 m = 1.5, 2.5, 4에서 조회한 두 context 색입니다(총 9개, 무효한 후보는 softmax에서 제외).
- 출력: C = C_T + β·(E − C_T), β = σ(· − 4)
- 망: 3단 U-Net, 매개변수 약 47만 개(R), 46만 개(L). 출력층을 0으로 초기화해 각도 가중(β = 0.018)에서 출발합니다.
- 손실: MSE + 0.05 LPIPS (MVSplat과 같음) + 5e−4·mean(β)

## 4. 실험 설계

| 항목 | 내용 |
|---|---|
| 기준 | MVSplat 공개 checkpoint (`re10k.ckpt`), 고정 |
| 비교 | base(MVSplat), ULR(학습 없는 각도 가중, 우리 Loop 1), DRA-R(제안) |
| 핵심 ablation | DRA-L: 반사 특화 부분(반사 기하 입력 + 가상 층 후보)만 제거. 자료, 단계 수, seed, 망 크기, 손실은 같음 |
| 부가 진단 (재학습 없음) | `dra_blend`(β = 0, 학습된 blending만), `dra_novirt`(가상 층 후보만 제거) |
| 부가 ablation (시간이 되면) | DRA-R을 같은 cache의 35 장면으로 학습 (Loop 3~13의 자료 규모) |
| 학습 자료 | RE10K test 장면 가운데 483 분석 장면이 아니고 key의 끝 8자리 parity가 짝수인 장면 3,000개 × 2 표본 |
| 평가 1 | 483 분석 장면 (학습에 쓰지 않음을 코드에서 assert). 장면 평균 PSNR/SSIM/LPIPS, 영역 PSNR (nlnew, lum, rest), 초과 오차 |
| 평가 2 | 공식 index의 홀수 parity 장면 (학습에 쓰지 않음). PSNR/SSIM/LPIPS |
| 비용 | 장면당 시간과 peak 메모리, RTX 4060 |

**보고서에 반드시 적을 변경 사항.** adapter를 RE10K test의 장면 분리된 절반으로 학습했습니다. 이유는 장비에 RE10K 학습 장면이 39개뿐이고, 자료 서버가 이어받기를 지원하지 않아 마감 안에 받을 수 없었기 때문입니다. 평가 장면은 학습 장면과 겹치지 않습니다(코드가 확인). 다만 RE10K의 clip은 같은 YouTube 영상에서 여러 개가 나올 수 있으므로, 같은 집의 다른 clip이 학습 절반과 평가 절반에 함께 들어갔을 가능성은 배제하지 못합니다. 이것은 공식 benchmark의 재현이 아니라 축소된 실험입니다.

## 5. 사전 고정한 판정 규칙 (scene 단위 paired 95% bootstrap 구간, 무작위 325 장면)

| 가설 | 지지 | 기각 |
|---|---|---|
| H4a (전체): DRA-R이 ULR보다 낫다 | `dra vs ulr` PSNR 구간 > 0 | 구간이 0을 포함하거나 음수 |
| H4b (비Lambertian 특이성): 반사 특화 부분이 비Lambertian 영역에서 일한다 | `compare R L`에서 초과 오차 차이 구간 < 0, **그리고** nlnew 영역 이득 > rest 영역 이득 | 초과 오차 차이 구간이 0을 포함 |
| H4c (표지 없는 위치 추정): β가 비Lambertian 영역을 찾는다 | β가 nlnew에서 rest보다 큰 장면 비율 > 50% (이항 검정 또는 구간) | 50% 이하 |
| 비례 이상 기준 (Loop 9.3과 같음) | 초과 오차 감소율 > 1 − 10^(−ΔPSNR/20) | 같거나 작음 |

## 6. 결과에 따른 보고서의 서사 (어느 쪽이 나와도 완결된 보고서가 됨)

1. **H4a, H4b 모두 지지.** "반사 층은 맞는 표현이었고, 병목은 gate를 정하는 위치(context vs target)와 자료 규모였다." Loop 10의 장면별 적합(상한, −28%)과 Loop 13의 adapter(−0.02 dB) 사이의 간격을 DRA가 얼마나 메웠는지 보고.
2. **H4a 지지, H4b 기각.** "target 시점의 학습형 합성은 일반적인 이득을 주지만, 반사 특화 부분은 이득을 더하지 않는다." Loop 5.4의 진단(가상 깊이 영역은 4%)과 일치하는 음성 결과로 해석. `dra_novirt`와 β 지도로 근거 보강.
3. **둘 다 기각.** "3,000 장면과 target 시점 정보로도 두 장의 입력에서 반사 층은 학습되지 않는다." Loop 9~13과 합쳐, 두 view의 정보 한계(Loop 4의 oracle 상한 37%)로 설명.

## 7. 최종 발표 지침과의 대응

| 지침 항목 | 근거 |
|---|---|
| Fair comparison | 483 장면 표(base, ULR, DRA-R), 전체 test의 held-out 절반, `panels.png` |
| Ablation | DRA-R vs DRA-L (`compare_dra_L.txt`), 부가로 `dra_novirt`, `dra_blend`, 35 장면 |
| Failure analysis | `panels.png`의 아래 두 행 (nlnew 손실이 가장 큰 target), 팀 기준 장면 2개 |
| Cost | `profile.txt` (base, ULR, DRA의 ms/scene과 peak GB), 학습 시간과 peak 메모리는 `log.jsonl` |
| Verdict | 5절의 규칙 |
| Reproducibility | `scripts/run_dra.sh`의 단계별 명령, MVSplat commit `01f9a28`, `re10k.ckpt` |
