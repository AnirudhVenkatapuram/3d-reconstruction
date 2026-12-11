# SSAS dataset orchestration

## Tier A exports

```bash
conda activate ssas-pre
bash wriva_work/scripts/ssas/export_tier_a_packs.sh
```

| Pack | Tier1 scene | Split profile |
|------|-------------|---------------|
| `t02_v01_s00_input` | camera-models A01 | overlap |
| `t04_v01_s02_input` | varying-altitudes s02 | cross_altitude |
| `t04_v01_s00_input` | varying-altitudes s00 | overlap |
| `t03_v01_s00_input` | reconstructed-area | cross_altitude |

## Baselines on A1 (same pack)

Use existing scripts with `NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t04_v01_s02_input`:

- `sbatch_splatfacto_locked_v2.slurm` (after generating locked splits or use explicit SSAS splits in transforms)
- `fsgr/scripts/sbatch_fsgr_locked_v2.slurm` (requires `fsgr_cache` precompute)
- COLMAP: point `SCENE_DIR` at pack `images/` via colmap symlink pattern in `sbatch_colmap_3dgs.slurm`
- VGGT: `sbatch_vggt_inference.slurm` then `sbatch_vggt_3dgs.slurm`

See [SSAS_BENCHMARK.md](../../SSAS_BENCHMARK.md) for metrics table template.
