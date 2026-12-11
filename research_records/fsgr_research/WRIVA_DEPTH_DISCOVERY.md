# WRIVA expected-depth discovery

Fixed WRIVA poses, t02, true initial training seed42, matched native 30k recipe and density control. DreamSim is lower-is-better. These are validation results; reporting-test scores have not been used. All geometric variants are inspired controls, not full DNGaussian or VGGS reproductions.

| Protocol | Mask | Weight | DreamSim | vs native depth output | vs stronger native33k | Per-view gate passed against all references |
|---|---|---:|---:|---:|---:|---|
| reconstruction | quantile | 0.001 | 0.04503924 | -7.64% | -10.94% | False |
| reconstruction | quantile | 0.01 | 0.15929838 | +226.66% | +214.98% | False |
| reconstruction | floor_filtered | 0.001 | 0.16088233 | +229.91% | +218.11% | False |
| reconstruction | floor_filtered | 0.01 | 0.16583592 | +240.07% | +227.90% | False |
| heldout | quantile | 0.001 | 0.27532324 | -16.99% | -7.60% | False |
| heldout | quantile | 0.01 | 0.30848380 | -7.00% | +3.53% | False |
| heldout | floor_filtered | 0.001 | 0.29706929 | -10.44% | -0.30% | False |
| heldout | floor_filtered | 0.01 | 0.27231988 | -17.90% | -8.61% | False |

Status: complete

The reconstruction protocol intentionally trains on its validation images; the held-out protocol excludes every validation and reporting-test image from both training and the teacher. The same validation image identities are used across the two protocols.

The unchanged per-view gate is evaluated separately from mean gains. Large regressions, including moving-person views, remain in every aggregate. Five validation views in one capture cannot establish robustness. Confirmation must freeze weight and confidence policy before scoring t04 or a fresh initial training seed. t02 and t04 are captures of the same campus, not independent sites.

Blinded review: [dense](20261027_geometry_review_pilot/reconstruction/human_review/index.html), [held-out](20261027_geometry_review_pilot/heldout/human_review/index.html). No human ratings have been supplied.

Method attribution: [DNGaussian](https://arxiv.org/abs/2403.06912), [VGGS](https://ojs.aaai.org/index.php/AAAI/article/view/38074).
