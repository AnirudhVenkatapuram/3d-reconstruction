# Reproduction guide

## 1. Verify the reported results

From the repository root, run `python3 reproduction/check.py` with Python 3.11 or newer. It regenerates the four primary results CSVs and supplementary table source in a temporary directory, compares them byte for byte, and checks the camera packs and their split invariants. No files in the checkout are modified.

The [results index](results.md) maps each paper claim to its inputs and reporting tables.

## 2. Rebuild the figures and PDFs

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/requirements-figures.txt
python figures/plot_primary.py
python figures/plot_distance.py
python figures/plot_target_coverage.py
python figures/plot_support_geometry.py
./paper/build.sh
```

The plotting commands regenerate the protocol, primary DreamSim, distance-stratified DreamSim, sequence 98 target effect and support maps. The PDF build requires Pandoc and XeLaTeX on `PATH` and writes to `paper/`. Fonts and PDF metadata may differ across TeX installations. The checked-in pose-audit plot and qualitative image ledger use the original sparse camera models and scored outputs. Their CLI scripts are [audit_poses.py](../evidence/audit_poses.py) and [plot_renderings.py](../figures/plot_renderings.py). The numeric pose diagnostics and image ledger are available directly from [evidence/](../evidence/).

## 3. Recreate canonical RGB inputs

Obtain the datasets from [WRIVA Public Data](https://doi.org/10.21227/cjk5-gf33) and the [Princeton365 NVS benchmark](https://princeton365.cs.princeton.edu/download/). Keep dataset downloads and outputs outside the tracked repository. The package contains the normalization, per-image intrinsics and extrinsics, and exact train, validation, and query identities used by the renderers. `reproduction/packs/manifest.json` includes the corresponding canonical PNG hashes. The WRIVA packs omit the original geographic origin field, which the renderer does not use. The exported metadata include checksums for the original and distributed versions of those packs.

Install preprocessing dependencies in a separate Python 3.11 virtual environment.

```bash
python3 -m venv .venv-data
source .venv-data/bin/activate
python -m pip install -r reproduction/requirements-preprocessing.txt
```

### Princeton365

Extract the official NVS archive. Each `NVS/new_scanning_<id>` directory must contain `images_stride_10/` and `our_gt_to_user/`. Set `PRINCETON_NVS` to the extracted `NVS` directory and `REPRO_DATA` to an output directory outside the checkout.

```bash
for scene in 35 98 131; do
  python reproduction/prepare_princeton.py \
    --capture "princeton365-$scene" \
    --sequence "$PRINCETON_NVS/new_scanning_$scene" \
    --output "$REPRO_DATA/princeton365-$scene/images"
done
```

This applies the reference camera distortion model on the released frame grid, writes the same undistorted pixel grids used in the study, and checks every output PNG. The three sequences contain 215, 317 and 258 canonical images, including validation and scoring images. This route reuses frozen COLMAP outputs and split decisions rather than rerunning the registration screen.

### WRIVA

Use capture `t04_v01_s00` in input mode. Set `WRIVA_SCENE_DIR` to the extracted capture directory containing the original input imagery and image metadata. If an original Nerfstudio input export is already available, use it as the source pack.

```bash
python archived/scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE_DIR" \
  --mode input -o "$REPRO_DATA/wriva-export"
python reproduction/runner/prepare_wriva.py \
  --source-pack "$REPRO_DATA/wriva-export" \
  --output "$REPRO_DATA/wriva-t04" --downscale 4
python reproduction/run.py check-images --capture wriva-t04 \
  --images "$REPRO_DATA/wriva-t04/images"
```

The exporter is preserved under `archived/`. In a sparse checkout, add it with `git sparse-checkout add archived/scripts/wriva`. The input verification tests the canonical PNGs before any renderer training. Use the released input images and the documented OpenCV version if verification fails.

## 4. Replay renderer fits

The study used an NVIDIA RTX A6000, Python 3.11, PyTorch 2.6.0+cu124, CUDA 12.8 for native compilation, Nerfstudio 1.1.5, gsplat 1.4.0, and DreamSim 0.2.1. The [executed renderer configurations](../evidence/config/) include the optimizer, scheduler and renderer settings and exact recorded module hashes.

In a Python 3.11 GPU environment with an NVIDIA driver, a CUDA 12.8 toolkit including `nvcc`, a supported C++ compiler, and Git, install the training packages. The recorded compiler was GCC 11.4. Install PyTorch first so the native modules are built against that wheel.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r reproduction/requirements-training.txt
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git "$REPRO_DATA/tiny-cuda-nn"
git -C "$REPRO_DATA/tiny-cuda-nn" checkout 6bf152571553a9e0b4bbe91dd52c5e760e6bd958
git -C "$REPRO_DATA/tiny-cuda-nn" submodule update --init --recursive
TCNN_CUDA_ARCHITECTURES=86 python -m pip install --no-build-isolation --no-deps \
  "$REPRO_DATA/tiny-cuda-nn/bindings/torch"
```

DreamSim scoring runs after rendering. Install `dreamsim==0.2.1` in a separate Python 3.11 environment with the same PyTorch and torchvision versions and set `PAPER1_DREAMSIM_PYTHON` to that interpreter. LPIPS and DreamSim may download pretrained weights on first use. The tiny-cuda-nn build and training stack can vary by host. See the recorded environments for exact compiler, CUDA and module versions.

List all supported cells, then materialize a pack or run a complete fit using canonical PNGs. Each fit uses a fresh output and pack directory. A fit trains for 30,000 updates, saves evaluation pairs and scores PSNR, SSIM, LPIPS, and DreamSim. To validate inputs alone, use the `pack` subcommand with the same capture, arm, RGB directory and pack path. Omit the renderer, seed, and output options.

```bash
python reproduction/run.py list
python reproduction/run.py fit --capture princeton365-35 --arm R2 \
  --images "$REPRO_DATA/princeton365-35/images" \
  --pack "$REPRO_DATA/packs/princeton35-R2" \
  --renderer nerfacto --seed 42 \
  --output "$REPRO_DATA/runs/princeton35-R2-nerfacto-42"
```

`run.py list` enumerates the 78 controlled-study cells represented in the exported data. The primary claim uses 36 B-to-random subset comparisons. The original 216-fit factorial benchmark provides context in the supplement, and its broader setup is documented in [the archive](../archived/docs/reproduction.md). Calibration and technical screening use separate archived inputs. The frozen-pack route starts at the renderer stage.

The release checks were run on the score reconstruction, pack validation, all Princeton365 PNG preparations and WRIVA canonical preparation using the original input export. The portable wrapper was checked on the CPU through the renderer's input preflight. A new GPU training run has not been used to validate this setup. Compare fresh runs descriptively against the exported per-target scores, since native CUDA training may vary across environments.

## Calibration provenance

The Princeton365 screen used pycolmap 3.10.0 on the canonically undistorted images, with per-image PINHOLE cameras, exhaustive CPU matching, an 8,192-feature budget, a maximum feature image dimension of 1,600 pixels, first octave 0, eight CPU threads, and incremental mapping with extra-parameter refinement disabled. The retained training support is the intersection of the largest registered component with the preassigned training split. Condition A uses its archived estimated training extrinsics re-expressed using the training-center alignment. The renderer then uses the canonical reference intrinsics. WRIVA t04 uses the fixed-intrinsics COLMAP control and the same largest-component policy. Both datasets include all view identities in the distributed packs, with scoring and validation identities listed explicitly. See the paper and its [technical screen](../evidence/technical_screen.csv) for the inclusion thresholds.

## Query-alignment sensitivity

This diagnostic keeps a trained condition A checkpoint fixed. It fits an orientation-based rotation on the retained training cameras and fits positive scale and translation to their centers with the rotation held fixed. It then maps the original reference evaluation queries through the inverse transform. The original training camera metadata, evaluation RGB, and query intrinsics remain the same.

For each Princeton365 sequence, use verified canonical PNGs and the original condition A run folder. This requires the compatible training environment and its terminal checkpoint.

```bash
python reproduction/remap_queries.py --capture princeton365-98 \
  --images "$REPRO_DATA/princeton365-98/images" \
  --output "$REPRO_DATA/packs/princeton98-orientation-queries"

python reproduction/runner/paper1_v2_evaluate.py \
  --config "$A_CONFIG" \
  --query-pack "$REPRO_DATA/packs/princeton98-orientation-queries" \
  --output "$REPRO_DATA/orientation-query-evaluation"
"$PAPER1_DREAMSIM_PYTHON" reproduction/runner/paper1_v2_dreamsim.py \
  --evaluation "$REPRO_DATA/orientation-query-evaluation"
```

Point `A_CONFIG` to the original condition A trainer config beside its checkpoint. The [paired collector](../reproduction/compare_query_alignment.py) takes the original run directories, remapped evaluations named `alt-<scene>_<renderer>/`, and an output folder. It checks identical checkpoint and scoring targets for both query mappings.
