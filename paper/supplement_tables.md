## S8. Absolute scores and full training support

Absolute scores average targets first, then available training seeds. The R mean weights the three draws equally. PSNR is in dB. Larger PSNR and SSIM are better, and smaller DreamSim and LPIPS are better.

**DreamSim.**

| Capture | Renderer | A | B | R mean | C |
|---|---|---|---|---|---|
| WRIVA t04 | Nerfacto | 0.7113 | 0.7067 | 0.6010 | 0.5564 |
| WRIVA t04 | Splatfacto | 0.7007 | 0.7030 | 0.5220 | 0.4241 |
| Princeton365 35 | Nerfacto | 0.1670 | 0.1229 | 0.0547 | 0.0496 |
| Princeton365 35 | Splatfacto | 0.1807 | 0.1010 | 0.0501 | 0.0486 |
| Princeton365 131 | Nerfacto | 0.7145 | 0.1262 | 0.0830 | 0.0809 |
| Princeton365 131 | Splatfacto | 0.6919 | 0.1359 | 0.0838 | 0.0579 |
| Princeton365 98 | Nerfacto | 0.5957 | 0.1295 | 0.1056 | 0.1072 |
| Princeton365 98 | Splatfacto | 0.5478 | 0.2288 | 0.1989 | 0.1852 |

**PSNR.**

| Capture | Renderer | A | B | R mean | C |
|---|---|---|---|---|---|
| WRIVA t04 | Nerfacto | 9.37 | 9.96 | 11.94 | 12.65 |
| WRIVA t04 | Splatfacto | 10.79 | 10.74 | 12.23 | 14.37 |
| Princeton365 35 | Nerfacto | 19.47 | 24.93 | 27.43 | 28.19 |
| Princeton365 35 | Splatfacto | 18.30 | 24.86 | 28.28 | 29.11 |
| Princeton365 131 | Nerfacto | 9.72 | 22.76 | 23.92 | 24.46 |
| Princeton365 131 | Splatfacto | 10.54 | 23.83 | 25.31 | 25.73 |
| Princeton365 98 | Nerfacto | 6.14 | 22.03 | 22.24 | 22.08 |
| Princeton365 98 | Splatfacto | 9.32 | 20.27 | 20.66 | 21.15 |

**SSIM.**

| Capture | Renderer | A | B | R mean | C |
|---|---|---|---|---|---|
| WRIVA t04 | Nerfacto | 0.1793 | 0.1844 | 0.3705 | 0.4264 |
| WRIVA t04 | Splatfacto | 0.2886 | 0.2922 | 0.3101 | 0.4256 |
| Princeton365 35 | Nerfacto | 0.6808 | 0.8185 | 0.8664 | 0.8718 |
| Princeton365 35 | Splatfacto | 0.6857 | 0.8308 | 0.8721 | 0.8825 |
| Princeton365 131 | Nerfacto | 0.4424 | 0.7967 | 0.8225 | 0.8300 |
| Princeton365 131 | Splatfacto | 0.4665 | 0.8488 | 0.8706 | 0.8749 |
| Princeton365 98 | Nerfacto | 0.2795 | 0.7576 | 0.7758 | 0.7753 |
| Princeton365 98 | Splatfacto | 0.5398 | 0.7432 | 0.7592 | 0.7660 |

**LPIPS.**

| Capture | Renderer | A | B | R mean | C |
|---|---|---|---|---|---|
| WRIVA t04 | Nerfacto | 0.8900 | 0.8817 | 0.7599 | 0.7725 |
| WRIVA t04 | Splatfacto | 0.7769 | 0.7811 | 0.6897 | 0.6731 |
| Princeton365 35 | Nerfacto | 0.4342 | 0.2918 | 0.2126 | 0.2036 |
| Princeton365 35 | Splatfacto | 0.4465 | 0.2692 | 0.2036 | 0.1990 |
| Princeton365 131 | Nerfacto | 0.7892 | 0.2479 | 0.2139 | 0.2063 |
| Princeton365 131 | Splatfacto | 0.7462 | 0.2327 | 0.1808 | 0.1664 |
| Princeton365 98 | Nerfacto | 0.9022 | 0.3147 | 0.2970 | 0.3031 |
| Princeton365 98 | Splatfacto | 0.8070 | 0.4059 | 0.3801 | 0.3683 |

**Full-support DreamSim reference.** The recovery fraction divides mean matched-count gain by full-support gain, both relative to B. It is shown when the denominator is at least 0.01. The threshold is descriptive.

| Capture | Renderer | Matched-count gain | Full-support gain | Fraction |
|---|---|---|---|---|
| WRIVA t04 | Nerfacto | 0.1057 | 0.1503 | 70.3% |
| WRIVA t04 | Splatfacto | 0.1810 | 0.2789 | 64.9% |
| Princeton365 35 | Nerfacto | 0.0683 | 0.0733 | 93.1% |
| Princeton365 35 | Splatfacto | 0.0510 | 0.0524 | 97.3% |
| Princeton365 131 | Nerfacto | 0.0432 | 0.0453 | 95.4% |
| Princeton365 131 | Splatfacto | 0.0522 | 0.0781 | 66.8% |
| Princeton365 98 | Nerfacto | 0.0239 | 0.0223 | 107.3% |
| Princeton365 98 | Splatfacto | 0.0299 | 0.0436 | 68.5% |

## S9. Retained training pose statistics

Numbers show medians and 10th–90th percentiles. Center distances are in the native reference units within each dataset. Adjacent relative rotation is computed on successive retained training images in frame order. The orientation-fit and adjacent analyses cover Princeton365.

| Capture | Training cameras | Archived center | Archived rotation (°) |
|---|---|---|---|
| t04 | 44 | 0.151 [0.087, 0.342] | 1.37 [0.85, 1.89] |
| 35 | 138 | 0.023 [0.009, 0.048] | 2.45 [1.83, 2.95] |
| 131 | 198 | 0.448 [0.158, 1.036] | 41.16 [36.29, 51.75] |
| 98 | 257 | 0.440 [0.178, 0.700] | 84.79 [82.79, 86.26] |

| Capture | Orientation-fit center | Orientation-fit rotation (°) | Adjacent relative rotation (°) |
|---|---|---|---|
| t04 | — | — | — |
| 35 | 0.060 [0.023, 0.084] | 0.78 [0.21, 1.36] | 0.09 [0.05, 0.17] |
| 131 | 0.476 [0.195, 1.059] | 8.71 [2.66, 21.90] | 1.30 [0.44, 10.20] |
| 98 | 0.509 [0.196, 0.714] | 1.39 [0.45, 2.30] | 0.18 [0.06, 0.77] |

## S10. Technical screen outcomes

P35 denotes Princeton365 sequence 35 and the other sequence IDs use the same notation. NAVI rows list the screened object identity. The bundle contains full capture names.

| Capture | Retained | Omitted | Scoring | Disposition |
|---|---|---|---|---|
| P129 | 213 | 0 | 25 | fewer than 5 omitted training |
| P131 | 198 | 23 | 25 | included |
| P154 | 207 | 0 | 24 | fewer than 5 omitted training |
| P35 | 138 | 46 | 21 | included |
| P51 | 290 | 0 | 33 | fewer than 5 omitted training |
| P98 | 257 | 14 | 31 | included |
| 3d dollhouse sink | 9 | 14 | 8 | fewer than 15 retained training |
| bunny racer | 2 | 26 | 8 | fewer than 15 retained training |
| chicken racer | 26 | 1 | 8 | fewer than 5 omitted training |
| circo fish toothbrush holder 14995988 | 25 | 1 | 9 | fewer than 5 omitted training |
| dino 4 | 29 | 0 | 8 | fewer than 5 omitted training |
| dino 5 | 2 | 34 | 10 | fewer than 15 retained training |
| schleich african black rhino | 31 | 0 | 8 | fewer than 5 omitted training |
| schleich bald eagle | 33 | 0 | 9 | fewer than 5 omitted training |
| schleich hereford bull | 25 | 0 | 8 | fewer than 5 omitted training |
| schleich lion action figure | 28 | 1 | 8 | fewer than 5 omitted training |
| schleich spinosaurus action figure | 12 | 19 | 8 | fewer than 15 retained training |
| school bus | 5 | 24 | 8 | fewer than 15 retained training |
| weisshai great white shark | 29 | 0 | 13 | fewer than 5 omitted training |
