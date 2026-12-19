# Results index

| Result | Main artifact | Source or audit |
|---|---|---|
| Matched-count support and fixed-support pose effects | [Primary DreamSim figure](../figures/primary_dreamsim.pdf), [paired summaries](../evidence/paired_summary.csv) | [Scored targets and original collector exports](../evidence/inputs/) |
| Absolute DreamSim, PSNR, SSIM and LPIPS | [Absolute scores](../evidence/absolute_scores.csv) | [Summary generator](../evidence/summarize.py) |
| Matched-count gain relative to full support | [DreamSim gains and fractions](../evidence/dreamsim_full_support.csv) | [Absolute scores](../evidence/absolute_scores.csv) |
| Distribution of target changes | [Per-target changes](../evidence/per_target_deltas.csv), [sequence 98 figure](../figures/princeton98_target_coverage.pdf) | [Coverage groups](../evidence/distance_stratification.csv), [camera geometry](../evidence/camera_geometry.csv) |
| Alignment sensitivity | [Frusta and rotation distributions](../figures/pose_audit.pdf) | [Capture statistics](../evidence/pose_disagreement.csv), [per-camera rotation and center disagreement](../evidence/princeton_pose_disagreement_per_camera.csv) |
| Fixed-checkpoint query alignment | [Alignment comparison](../evidence/query_alignment_sensitivity.csv) | [Per-target scores](../evidence/query_alignment_targets.csv), [replay instructions](reproduction.md#query-alignment-sensitivity) |
| Capture selection | [Technical screen and exclusions](../evidence/technical_screen.csv) | [Archived 216-fit benchmark aggregates](../evidence/inputs/end_to_end_216_aggregates.csv) |
| Qualitative renderings | [Figure](../figures/qualitative_renderings.pdf), [Sample identities, scores, and image checksums](../evidence/qualitative_samples.csv) | [Panel generation](../figures/plot_renderings.py) |

## Experimental arms

| Arm | Training images | Training extrinsics |
|---|---|---|
| A | COLMAP-retained | Estimated, aligned with retained training cameras |
| B | Same retained images | Reference |
| R1–R3 | Three uniformly drawn matched-count subsets | Reference |
| C | Full planned training pool | Reference |
| D | WRIVA geometry-distributed subset | Reference |

All arms share scoring cameras, target pixels and canonical intrinsics within each capture. The estimated calibration had access to target images before renderer fitting. The renderer never trains on the held-out scoring views.

## Reading the CSVs

- In `paired_summary.csv` and `per_target_deltas.csv`, positive changes favor `second`. The sign convention is reversed for PSNR and SSIM so their positive changes indicate improvement.
- `paired_summary.csv` reports a mean, target median, strict improvement count, ties and improved fraction separately for each capture, seed, renderer, metric and arm pair. Metric and draw counts describe repeated comparisons within captures.
- `absolute_scores.csv` gives the capture mean for each condition, averaging over targets then seeds. The random mean weights the three draws equally. Lower DreamSim and LPIPS are better. Higher PSNR and SSIM are better.
- `dreamsim_full_support.csv` reports the matched-count gain divided by the full-support gain when the latter is at least 0.01. A value above one means the tested random mix had a lower mean DreamSim than C in that capture and renderer.
- The geometry exports use native reference units within each dataset. Each Princeton365 distance group is defined by the query camera's 3D distance to the nearest retained training camera.
