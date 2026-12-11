# Paper1: completed A6000 descriptive results

All 216 fits are complete and the executed-controls audit passes. Values below are means across training seeds 42/43/44. Capture t02/t04 belong to one campus. No independent-site or population-level significance claim.

## Full support: six-method common target intersection

| Calibration / renderer | t02 recreation (8 views) | t02 held-out (8) | t04 recreation (3) | t04 held-out (3) |
|---|---:|---:|---:|---:|
| wriva / nerfacto | 0.2443 ± 0.0194 | 0.3961 ± 0.0129 | 0.5185 ± 0.0186 | 0.5361 ± 0.0162 |
| wriva / splatfacto | 0.1147 ± 0.0339 | 0.3426 ± 0.0124 | 0.3155 ± 0.0657 | 0.5224 ± 0.0622 |
| colmap / nerfacto | 0.1893 ± 0.0136 | 0.3403 ± 0.0067 | 0.3825 ± 0.0214 | 0.4818 ± 0.0343 |
| colmap / splatfacto | 0.0465 ± 0.0114 | 0.3082 ± 0.0094 | 0.0805 ± 0.0498 | 0.3966 ± 0.0426 |
| vggt / nerfacto | 0.2650 ± 0.0266 | 0.4127 ± 0.0112 | 0.7750 ± 0.0040 | 0.7814 ± 0.0079 |
| vggt / splatfacto | 0.1038 ± 0.0394 | 0.3287 ± 0.0091 | 0.3611 ± 0.0207 | 0.7295 ± 0.0103 |

The ± values are population standard deviations across only 3 training seeds, not confidence intervals. The same 8/3 common target identities are used across all budgets, tracks and seeds.

## Full support: conditional available-target results

| Calibration / renderer | t02 recreation | t02 held-out | t04 recreation | t04 held-out |
|---|---:|---:|---:|---:|
| wriva / nerfacto | 0.2574 (n=10) | 0.4189 (n=10) | 0.4865 (n=30) | 0.5564 (n=30) |
| wriva / splatfacto | 0.0949 (n=10) | 0.3683 (n=10) | 0.1255 (n=30) | 0.4241 (n=30) |
| colmap / nerfacto | 0.1893 (n=8) | 0.3403 (n=8) | 0.3825 (n=3) | 0.4818 (n=3) |
| colmap / splatfacto | 0.0465 (n=8) | 0.3082 (n=8) | 0.0805 (n=3) | 0.3966 (n=3) |
| vggt / nerfacto | 0.2761 (n=10) | 0.4326 (n=10) | 0.6924 (n=30) | 0.7140 (n=30) |
| vggt / splatfacto | 0.0851 (n=10) | 0.3581 (n=10) | 0.2091 (n=30) | 0.6705 (n=30) |

Do not compare the COLMAP 3-target t04conditional score with another method's 30-target score as if they evaluated equal coverage. At full support COLMAP registers 47/300 t04 images, with44 held-out training support images and3 reporting images, and no validation images; WRIVA/VGGT retain all300. On t02 COLMAP registers 97/100, with84 held-out support,5 validation and8 reporting images.

Splatfacto has lower common-target DreamSim in 100/108 matched comparisons, including all 54 recreation comparisons. All 8 exceptions are t04held-out cases. These are correlated method/seed/condition observations, not 108 independent scenes.

## Interpretation

- Fitting the scored views improves image agreement substantially, especially for Splatfacto. It measures reconstruction fidelity, not unseen-view generalization.
- The VGGTcamera-head pipeline registers all targets but has worse t04image fidelity; registration success does not establish accurate calibration.
- COLMAP has good conditional fidelity on registered targets but low t04coverage. Its surviving subset and smaller fitting set prevent an overall winner claim.
- Support-budget effects are nonmonotonic. The Rtrack keeps evaluation images at every budget; shrinking context also increases their sampling share under a fixed30kbudget. Both calibration and renderer fitting change with support, so a pure image-count causal effect is not isolated.
- Nativecamera refinement is off, point clouds are not used for Gaussian initialization, and renderer fits use matched per-renderer recipes onA6000. Equal30kupdates are not equal time/convergence or equal numbers of pixel observations across renderers.
- Calibration sees scoring RGB in both tracks; held-out means excluded fromrendererfitting, not excluded fromallpipeline stages.
- No human artifact prevalence has been measured. Blinded canonical panels are prepared; author information and ratings remainpending.
