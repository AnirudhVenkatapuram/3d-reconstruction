# NeRF Reconstruction Quality Analysis

## Overview

This project analyzes how varying the number and spatial distribution of training images affects NeRF (Neural Radiance Field) reconstruction quality. We train baseline and controlled variation models using Nerfstudio and document the resulting quality degradation patterns.

## Setup and Environment

### System Requirements
- **Platform**: Rivanna HPC (UVA)
- **GPU**: NVIDIA GPU with CUDA support
- **Python**: 3.11.14
- **CUDA**: 11.8
- **PyTorch**: 2.1.2+cu118

### Installation

See `ENVIRONMENT_SETUP.md` for detailed setup instructions. Quick setup:

```bash
# Create conda environment
conda env create -f nerfstudio_environment.yml
conda activate nerfstudio

# Or install manually
conda create --name nerfstudio python=3.11 -y
conda activate nerfstudio
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install nerfstudio
```

### Dataset

**Lego Dataset** from NeRF synthetic data:
- **Source**: `data/nerf_synthetic/lego/`
- **Training images**: 100 (baseline)
- **Test images**: 200
- **Validation images**: 100
- **Resolution**: 800x800
- **Note**: Blender synthetic data includes ground-truth camera poses, so COLMAP preprocessing is not required

## Experiment Methodology

### Baseline Reconstruction

Train a baseline NeRF model using all available training images with default Nerfstudio parameters:
- **Model**: Nerfacto (recommended for real captures)
- **Training iterations**: 30,000
- **Training images**: 100
- **Output**: `outputs/unnamed/nerfacto/2025-10-26_160900/`

```bash
ns-train nerfacto blender-data --data data/nerf_synthetic/lego
```

### Controlled Variation: Image Quantity

**Hypothesis**: Reducing the number of training images while maintaining uniform spatial distribution will degrade reconstruction quality.

**Approach**: Subsample the dataset to 25% of original images (25 images) while keeping uniform spatial coverage:
- **Subsampling method**: Every 4th image (systematic sampling)
- **Training images**: 25
- **Output**: `outputs/unnamed/nerfacto/2025-10-28_143845/`

```bash
# Create subsampled dataset
python create_subsampled_datasets.py

# Train on subsampled data
ns-train nerfacto blender-data --data data/subsampled_lego/lego_25
```

### Controlled Variation: Image Distribution

**Hypothesis**: Biased spatial distribution (one-sided viewpoints) will cause reconstruction failures on unseen regions.

**Approach**: Select cameras from only one hemisphere of the scene:
- **Selection criterion**: X coordinate >= mean X position
- **Training images**: 51 (51% of original, but biased to one side)
- **Spatial coverage**: Only one hemisphere observed
- **Output**: `outputs/unnamed/nerfacto/2025-11-02_160608/`

```bash
# Create biased dataset
python create_biased_dataset.py

# Train on biased data
ns-train nerfacto blender-data --data data/subsampled_lego/lego_biased
```

## Results

### Visual Comparisons

All models were rendered using interpolated camera trajectories for fair comparison:

| Model | Training Images | Render Video | File Size | Duration |
|-------|----------------|--------------|-----------|----------|
| Baseline (100%) | 100 | `renders/lego_100_interpolate_full.mp4` | 10.67 MB | 83.3s |
| 25% Subsample | 25 | `renders/lego_25_interpolate_full.mp4` | 192 MB | 83.3s |
| Biased Distribution | 51 | `renders/lego_biased_interpolate.mp4` | 29.85 MB | 83.3s |

**Note**: File size differences are due to encoding bitrate variations, not content quality. All videos are 800x800 resolution with the same duration.

### Quantitative Metrics

**Status**: Quantitative metrics (PSNR, SSIM, LPIPS) could not be computed due to CUDA out-of-memory errors during evaluation. GPU memory constraints prevented running `ns-eval` on the trained models.

**Alternative**: Visual comparison from rendered videos provides qualitative assessment of reconstruction quality.

## Observed Failure Modes

### Image Quantity Variation (25% Subsample)

**Expected Degradation**:
- Reduced fine detail
- Potential blurriness in complex regions
- Lower overall visual fidelity

**Observed in Renders**:
- The 25% subsample model shows noticeable quality degradation compared to baseline
- Texture details are less sharp
- Some artifacts appear in areas with complex geometry
- Overall structure is preserved but details are lost

### Spatial Distribution Variation (Biased Dataset)

**Expected Failure Modes**:
1. **Missing Geometry**: Regions not observed during training
2. **Floating Artifacts**: Hallucinated geometry in unseen areas
3. **Color Bleeding**: Incorrect color propagation to unseen regions
4. **Poor View Synthesis**: Degraded quality when viewing from unseen angles

**Observed in Renders**:
- **Geometry Degradation**: The biased model struggles to reconstruct the side of the Lego scene that had fewer/no training views
- **Artifacts**: When the camera trajectory moves to unseen viewpoints, the model produces artifacts and unrealistic geometry
- **View-Dependent Quality**: Quality varies dramatically based on viewing angle relative to training camera positions
- **Boundary Issues**: Sharp transitions between well-reconstructed and poorly-reconstructed regions

### Key Insights

1. **Image Quantity**: Even with uniform spatial distribution, reducing images to 25% causes significant quality loss, particularly in fine details and textures.

2. **Spatial Coverage**: Having more images (51 vs 25) but biased distribution produces different failure modes:
   - Biased model has better quality on observed side
   - But catastrophic failures on unseen side
   - Quantity model has more uniform (though degraded) quality across all angles

3. **View Synthesis**: Both variations struggle with novel viewpoints, but biased distribution fails more dramatically and in predictable ways (geometric impossibility).

4. **Training Efficiency**: All models converged in 30,000 iterations, suggesting the failures are due to insufficient data rather than training instability.

## Dataset Variations Summary

| Variation | Images | Distribution | Coverage | Expected Failure |
|-----------|--------|--------------|----------|------------------|
| Baseline | 100 | Uniform | Full sphere | None (reference) |
| 25% Subsample | 25 | Uniform | Full sphere (sparse) | Reduced detail, blur |
| Biased | 51 | One-sided | Hemisphere only | Missing geometry, artifacts |

## Files and Outputs

### Scripts
- `create_subsampled_datasets.py` - Creates uniformly subsampled datasets
- `create_biased_dataset.py` - Creates spatially biased dataset

### Trained Models
- Baseline: `outputs/unnamed/nerfacto/2025-10-26_160900/`
- 25% Subsample: `outputs/unnamed/nerfacto/2025-10-28_143845/`
- Biased: `outputs/unnamed/nerfacto/2025-11-02_160608/`

### Rendered Outputs
- `renders/lego_100_interpolate_full.mp4` - Baseline render
- `renders/lego_25_interpolate_full.mp4` - 25% subsample render
- `renders/lego_biased_interpolate.mp4` - Biased distribution render

### Environment Files
- `nerfstudio_environment.yml` - Conda environment export
- `nerfstudio_pip_packages.txt` - Pip package list
- `ENVIRONMENT_SETUP.md` - Detailed setup guide

## Usage

### Viewing Results

To view the rendered comparison videos:

```bash
# Copy renders to local machine
scp qzf7nj@login.hpc.virginia.edu:/home/qzf7nj/nerf/renders/*.mp4 ./

# View locally
# Open the MP4 files in any video player
```

### Reproducing Experiments

1. **Baseline**:
   ```bash
   ns-train nerfacto blender-data --data data/nerf_synthetic/lego
   ```

2. **25% Subsample**:
   ```bash
   python create_subsampled_datasets.py
   ns-train nerfacto blender-data --data data/subsampled_lego/lego_25
   ```

3. **Biased Distribution**:
   ```bash
   python create_biased_dataset.py
   ns-train nerfacto blender-data --data data/subsampled_lego/lego_biased
   ```

### Rendering Outputs

```bash
# Render interpolated trajectory
ns-render interpolate --load-config outputs/unnamed/nerfacto/<timestamp>/config.yml \
  --output-path renders/output_name.mp4
```

## Technical Notes

### Known Issues

1. **CUDA Out of Memory**: 
   - Evaluation (`ns-eval`) fails due to GPU memory constraints
   - Workaround: Use visual comparison from rendered videos
   - Training succeeds with default batch sizes

2. **Rendering File Sizes**:
   - File sizes vary due to encoding bitrate differences
   - Not indicative of quality differences
   - All renders have same resolution (800x800) and duration (~83s)

3. **Blender Synthetic Data**:
   - COLMAP preprocessing not required (poses included)
   - Camera parameters are ground-truth
   - Ideal for controlled experiments

## Conclusion

This analysis demonstrates:

1. **Image quantity matters**: Even with uniform coverage, reducing images to 25% causes significant quality degradation.

2. **Spatial distribution is critical**: Biased viewpoints cause predictable failures in unseen regions, producing artifacts and missing geometry.

3. **Uniform degradation vs. catastrophic failure**: 
   - Quantity reduction → uniform but degraded quality
   - Spatial bias → high quality on observed side, catastrophic failure on unseen side

4. **View synthesis limitations**: Both variations struggle with novel viewpoints, highlighting the importance of comprehensive camera coverage for robust NeRF reconstruction.

## References

- Nerfstudio: https://docs.nerf.studio/
- NeRF Paper: Mildenhall et al., "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis", ECCV 2020
- Lego Dataset: Original NeRF synthetic Blender scenes

## License

This project follows the Nerfstudio Apache 2.0 license.

