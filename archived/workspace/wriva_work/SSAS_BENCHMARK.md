# SSAS benchmark matrix (Tier A)

## Packs

| ID | Path | Split | Primary metric track |
|----|------|-------|----------------------|
| A0 | `.../t02_v01_s00_input_locked_v2_100` | overlap | pixel-fidelity |
| A1 | `.../t04_v01_s02_input` | cross_altitude | semantic / cross-alt |
| A2 | `.../t04_v01_s00_input` | overlap | perceptual |
| A3 | `.../t03_v01_s00_input` | cross_altitude | cross-alt confirm |

## Methods to compare on A1

| Method | Pose source | Slurm / command |
|--------|-------------|-----------------|
| splatfacto | WRIVA export | `wriva_work/scripts/sbatch_splatfacto_locked_v2.slurm` |
| FSGR | WRIVA + VGGT cache | `fsgr/scripts/sbatch_fsgr_locked_v2.slurm` |
| COLMAP 3DGS | pycolmap | `wriva_work/scripts/sbatch_colmap_3dgs.slurm` |
| VGGT 3DGS | VGGT | `sbatch_vggt_inference` + `sbatch_vggt_3dgs` |
| SSAS | MASt3R + Procrustes | `ssas/scripts/submit_ssas_pipeline_a1.sh` |

## Metrics artifacts

- Baselines: `metrics_eval_locked_v2_explicit_split/*.json` (PSNR, SSIM, LPIPS)
- SSAS: `<pack>/metrics_ssas/test_*.json`, `<pack>/wriva_benchmark_results.json`
- Cross-alt eval: use `--tto-steps 75` on `ssas-eval` (eval-time illumination calibration)

## Results table (fill after jobs)

| Method | Pack A1 test PSNR | SSIM | LPIPS | Notes |
|--------|-------------------|------|-------|-------|
| splatfacto | | | | GT poses |
| FSGR | | | | |
| COLMAP | | | | |
| VGGT | | | | |
| SSAS | | | | MASt3R poses + TTO |
