# SSAS — Spatio-Semantic Anchor Splatting

Nerfstudio plugin for WRIVA: DINOv3 semantic tokens, MASt3R geometry, affine per-view illumination.

## Environments

See [env/ENVIRONMENT.md](env/ENVIRONMENT.md). Quick start:

```bash
bash ssas/env/setup_ssas_envs.sh all
```

## A1 pack workflow (primary benchmark)

```bash
export SCENE=/scratch/$USER/wriva/tier1/varying-altitudes/t04_v01_s02_r06_VaryingAltitudes_A01
export PACK=/scratch/$USER/wriva/wriva_work_exports/t04_v01_s02_input

# Export + splits
python github/jhapl-nerf/scripts/wriva/export_nerfstudio.py "$SCENE" -o "$PACK" --mode input
ssas-build-splits --pack "$PACK" --profile cross_altitude --scene "$SCENE"

# Precompute
ssas-precompute-features --pack "$PACK" --out "$PACK/ssas_cache"
ssas-precompute-pairs --pack "$PACK" --cache "$PACK/ssas_cache"

# Geometry (mast3r env)
conda activate mast3r
ssas-run-mast3r --pack "$PACK"
conda activate ssas-pre
ssas-fuse-geometry --pairs-dir "$PACK/mast3r_pairs" --pack "$PACK" --out "$PACK/scene_geometry.json"
ssas-export-geometry --geometry "$PACK/scene_geometry.json" --pack "$PACK"

# Train
conda activate ssas
cd "$PACK"
echo y | ns-train ssas --max-num-iterations 30000 \
  --output-dir "$PACK/outputs_ssas_crossalt_i30k" \
  --pipeline.model.feature-cache-dir "$PACK/ssas_cache" \
  nerfstudio-data --data . --downscale-factor 4
```

Or submit the full chain:

```bash
export PACK=... export SCENE=...
bash ssas/scripts/submit_ssas_pipeline_a1.sh
```

## gsplat semantic channel

v1 rasterizes the first 3 semantic dimensions via gsplat; full 32-d state is stored on Gaussians for future multi-pass raster.

## Tests

```bash
cd ssas && pip install -e . && pytest
```
