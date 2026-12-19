# Paper1 completion and hardware audit —28 October2026 UTC

The [effective manifest](experiment_manifest_v2_effective_20261027.json) contains216 unique completed cells: two captures (`t02,t04`) × three budgets (`100,90,75`) × two tracks × three calibration sources × two renderers × three training seeds (`42,43,44`). Each seed occurs72 times. The [collection status](results_v2/collection_status.json) reports216 complete metric cells and54 paired contrast groups. The manifest SHA256 is `1b5bfd3e773dcebc298415c5b50fd66db7fa5e98a9578c4152caf5b5fcb8a9d6`.

All216 environment and metric files were present during the audit. The metric-file SHA256 values reproduce the [summary](results_v2/summary.csv), and all four aggregate image metrics are finite. [Executed controls](results_v2/controls_verified.json) pass for216 cells. The90 original successes plus126 versioned recoveries complete the intended matrix; missing Ninja and the unnecessary empty-validation guard were infrastructure/setup failures, not scientific representation failures. The earlier Nerfacto-only reports remain historical snapshots.

## Hardware and backend

Training hardware was not balanced across scientific conditions:

| GPU | Nerfacto | Splatfacto | Total |
|---|---:|---:|---:|
| NVIDIA RTX A6000 |94|17|111|
| NVIDIA A100-SXM4-80GB |9|43|52|
| NVIDIA A100-SXM4-40GB |0|39|39|
| NVIDIA A40 |3|9|12|
| NVIDIA GeForce RTX3090 |2|0|2|

Only22/108 matched renderer pairs and66/108 reconstruction/heldout pairs use the same GPU model. All54 t04 Nerfacto runs use A6000. For t04 Splatfacto,17/18 COLMAP runs use A6000, while none of36 WRIVA/VGGT runs do. A6000 counts are40/108 for t02 and71/108 for t04; by budget they are29/72 at100 and41/72 at both90 and75. Renderer, calibration, capture and budget effects therefore cannot assume hardware is irrelevant. These associations do not prove that hardware caused an observed quality difference.

All216 environments record identical package versions and the same Nerfstudio source hashes. They record `TORCH_CUDA_ARCH_LIST=8.0;8.6` and `/scratch/qzf7nj/wriva/paper1_v2/torch_extensions_cuda128`. All108 Nerfacto runs declare TCNN; the executed-controls audit checks native density modules and TCNN build provenance. Matching metadata does not establish bitwise deterministic training or historical gsplat binary identity. Do not infer speed comparisons from these mixed-GPU timings.

## Coverage and interpretation

Completion means conditional metric collection succeeded; coverage remains unequal:

| Capture/source | Scored/designated targets per cell |
|---|---:|
| t02 WRIVA/VGGT |10/10|
| t02 COLMAP |8/10|
| t04 WRIVA/VGGT |30/30|
| t04 COLMAP |3/30|

The six-method common-support summaries use8/10 t02 targets and3/30 t04 targets. Keep the30-target WRIVA/VGGT comparison alongside the three-target COLMAP comparison. The recovered t04 COLMAP cells legitimately have empty validation and three scoring cameras; they do not restore missing calibration coverage. The [calibration status](results_v2/calibration_status.json) preserves camera-output counts separately from conditional image fidelity. Estimated-pose discrepancies are relative to WRIVA, not independently measured geometric accuracy.

Both renderer tracks share the declared calibration exposure to scoring/validation RGB. Renderer-heldout therefore means excluded from renderer fitting, not unseen by the complete calibration pipeline. Reconstruction adds evaluation images and changes fitting-set size; its contrast does not isolate target identity at a fixed observation count. Seeds and image views do not create independent sites: these are two captures of one site. Human ratings and author information remain pending.

## Versioned A6000 cohort

The [new receipt](a6000_harmonization_20261028.json) records the launch and future collector. Selection uses only `environment.gpu != NVIDIA RTX A6000`; metric values do not select replacements. Existing111 A6000 cell outputs remain referenced unchanged. The105 other cells receive new scratch outputs, while every prior scientific field, historical metadata field, source snapshot and completed output is preserved.

| Budget | Existing A6000 results | Replacements |
|---|---:|---:|
|100|29|43:13 Nerfacto +30 Splatfacto|
|90|41|31:1 Nerfacto +30 Splatfacto|
|75|41|31 Splatfacto|
|All|111|105|

Scratch cohort: `/scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1`. It contains the new216-cell effective manifest,104-cell ordinary-worker manifest, one-cell empty-validation manifest, per-cell predecessor hashes, the400-image canonical-pixel verification audit, immutable dispatcher source, and independent collection directory. Array task order places the43 budget100 replacements first, then31 budget90 and31 budget75 replacements; aggregate GPU concurrency is3, constrained to A6000 under `ml_at_uva`.

Original frozen native workers retain the30k recipes, packs, seeds, fixed poses, initialization and exact evaluation/DreamSim helpers. The only special dispatch is `t04_75_heldout_colmap_splatfacto_seed44`, using the frozen empty-validation recovery worker. All18 t04 COLMAP Nerfacto runs were already on A6000. The original `8.0;8.6` extension directory and TCNN dependency build are retained. Workers check the actual GPU, predecessor provenance, complete native recipe, initialization and reference-pixel/coverage parity. The CPU collector runs after all105 replacements succeed and verifies the full216-cell hardware cohort before collecting metrics into a new directory.

Harmonization is pending until those checks finish. A fixed GPU model removes the observed allocation imbalance but does not remove CUDA/ADC nondeterminism. Preserve both the historical mixed-hardware measurements and the new hardware-cohort results, with their distinct provenance.
