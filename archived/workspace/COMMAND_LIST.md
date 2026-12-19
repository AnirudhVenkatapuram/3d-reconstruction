# Command List: Lego Dataset NeRF Experiments

This document contains all `ns-train` and `ns-render` commands needed to reproduce the Lego dataset experiments.

## Prerequisites

```bash
# Activate nerfstudio environment
conda activate nerfstudio

# Navigate to project directory
cd /path/to/nerf
```

## 1. Download Dataset

```bash
# Download NeRF example data (includes Lego dataset)
mkdir -p data
cd data
wget http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/nerf_example_data.zip
unzip nerf_example_data.zip
cd ..
```

The Lego dataset will be at: `data/nerf_synthetic/lego/`

## 2. Train Baseline Model (100% images)

```bash
ns-train nerfacto blender-data --data data/nerf_synthetic/lego
```

**Output location**: `outputs/unnamed/nerfacto/<timestamp>/`
- Config: `outputs/unnamed/nerfacto/<timestamp>/config.yml`
- Checkpoint: `outputs/unnamed/nerfacto/<timestamp>/nerfstudio_models/step-000029999.ckpt`

**Note**: Training takes ~30,000 iterations by default. Save the timestamp directory name for rendering.

## 3. Create Subsampled Dataset (25% images)

```bash
# Run the subsampling script
python create_subsampled_datasets.py

# Copy test and val images (needed for training)
mkdir -p data/subsampled_lego/lego_25/val data/subsampled_lego/lego_25/test
cp data/nerf_synthetic/lego/val/*.png data/subsampled_lego/lego_25/val/
cp data/nerf_synthetic/lego/test/*.png data/subsampled_lego/lego_25/test/
```

**Dataset location**: `data/subsampled_lego/lego_25/`

## 4. Train 25% Subsample Model

```bash
ns-train nerfacto blender-data --data data/subsampled_lego/lego_25
```

**Output location**: `outputs/unnamed/nerfacto/<timestamp>/`
- Save the timestamp for rendering

## 5. Create Biased Spatial Distribution Dataset

```bash
# Run the biased dataset creation script
python create_biased_dataset.py

# Copy test and val images (needed for training)
mkdir -p data/subsampled_lego/lego_biased/val data/subsampled_lego/lego_biased/test
cp data/nerf_synthetic/lego/val/*.png data/subsampled_lego/lego_biased/val/
cp data/nerf_synthetic/lego/test/*.png data/subsampled_lego/lego_biased/test/
```

**Dataset location**: `data/subsampled_lego/lego_biased/`

## 6. Train Biased Distribution Model

```bash
ns-train nerfacto blender-data --data data/subsampled_lego/lego_biased
```

**Output location**: `outputs/unnamed/nerfacto/<timestamp>/`
- Save the timestamp for rendering

## 7. Render Comparison Videos

After training completes, render interpolated camera trajectories for visual comparison:

```bash
# Create renders directory
mkdir -p renders

# Render baseline (100% images)
ns-render interpolate \
  --load-config outputs/unnamed/nerfacto/<baseline_timestamp>/config.yml \
  --output-path renders/lego_100_interpolate.mp4

# Render 25% subsample
ns-render interpolate \
  --load-config outputs/unnamed/nerfacto/<25pct_timestamp>/config.yml \
  --output-path renders/lego_25_interpolate.mp4

# Render biased distribution
ns-render interpolate \
  --load-config outputs/unnamed/nerfacto/<biased_timestamp>/config.yml \
  --output-path renders/lego_biased_interpolate.mp4
```

**Replace `<baseline_timestamp>`, `<25pct_timestamp>`, `<biased_timestamp>`** with the actual timestamp directories from your training runs.

## 8. Alternative Render Options

### Render Test Dataset Images

```bash
# Render test split images
ns-render dataset \
  --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml \
  --output-path renders/test_images \
  --split test
```

### Render Spiral Trajectory

```bash
# Render spiral camera path
ns-render spiral \
  --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml \
  --output-path renders/spiral.mp4
```

### Render Specific Camera Path

```bash
# Render custom camera path
ns-render camera-path \
  --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml \
  --load-path path/to/camera_path.json \
  --output-path renders/custom_path.mp4
```

## 9. Evaluation (Optional - if GPU memory allows)

```bash
# Compute PSNR, SSIM, LPIPS metrics
ns-eval --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml

# With output path
ns-eval \
  --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml \
  --output-path metrics.json \
  --render-output-path renders/eval_outputs
```

**Note**: Evaluation may fail with CUDA out-of-memory errors on GPUs with limited VRAM.

## Quick Reference: Training Command Template

```bash
# General training command
ns-train <method> <dataparser> --data <dataset_path> [options]

# Examples:
ns-train nerfacto blender-data --data data/nerf_synthetic/lego
ns-train nerfacto blender-data --data data/subsampled_lego/lego_25
ns-train nerfacto blender-data --data data/subsampled_lego/lego_biased

# With viewer disabled (for headless servers)
ns-train nerfacto --vis none blender-data --data data/nerf_synthetic/lego
```

## Quick Reference: Rendering Command Template

```bash
# General render command
ns-render <trajectory_type> --load-config <config_path> --output-path <output_path>

# Trajectory types:
# - interpolate: Smooth interpolation between training views
# - spiral: Spiral camera path
# - dataset: Render dataset images (test/train/val split)
# - camera-path: Custom camera path from file
```

## Troubleshooting

### Training Issues

**Port 7007 already in use:**
```bash
# Disable viewer
ns-train nerfacto --vis none blender-data --data <path>
```

**CUDA out of memory:**
- Request GPU with more VRAM
- Reduce batch size: `--pipeline.datamanager.train-num-rays-per-batch 2048`

### Rendering Issues

**File not found errors:**
- Ensure checkpoint exists: `ls outputs/unnamed/nerfacto/<timestamp>/nerfstudio_models/`
- Check config file exists: `ls outputs/unnamed/nerfacto/<timestamp>/config.yml`

**Large file sizes:**
- File size varies by encoding bitrate, not quality
- All renders have same resolution (800x800) and duration (~83s)

## File Locations Summary

| Item | Location |
|------|----------|
| Original dataset | `data/nerf_synthetic/lego/` |
| 25% subsample | `data/subsampled_lego/lego_25/` |
| Biased dataset | `data/subsampled_lego/lego_biased/` |
| Training outputs | `outputs/unnamed/nerfacto/<timestamp>/` |
| Rendered videos | `renders/*.mp4` |
| Scripts | `create_subsampled_datasets.py`, `create_biased_dataset.py` |

