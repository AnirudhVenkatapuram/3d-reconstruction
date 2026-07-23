# Reproduction guide

Run the full factorial benchmark on Rivanna HPC (UVA) or adapt paths for your cluster.

## Environment

**Conda env:** `ns2` (Nerfstudio + project dependencies)

```bash
conda env create -f environment/nerfstudio_environment.yml
conda activate ns2

# Install extensions
pip install -e ./fsgr
pip install -e ./ssas   # optional cross-altitude extension
```

See [`environment/nerfstudio_environment.yml`](../environment/nerfstudio_environment.yml) for pinned versions (Python 3.11, PyTorch 2.1.2+cu118, Nerfstudio 1.1.5).

**GPU required** for `ns-train`, `ns-eval`, and splatfacto metrics (gsplat CUDA). CPU-only steps: split generation, COLMAP SfM prep. Use **ns2** Python (≥3.8); Rivanna login `python3` may be 3.6.

## Configuration

```bash
export SCRATCH=/scratch/$USER
export REPO=$HOME/nerf
export NERF_PACK=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input
# Prefer locked pack with images/ if the raw export lacks them:
export SOURCE_PACK=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
export PACK_100=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
export PACK_90=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_interleaved
export PACK_75=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75
```

## Step 1 — Export WRIVA data

```bash
python scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE_DIR" \
  -o "$NERF_PACK" --mode input
```

## Step 2 — Generate capture-budget packs

```bash
# 100% — full contiguous training pool
python wriva_work/scripts/generate_locked_splits.py "$SOURCE_PACK" \
  --out "$PACK_100" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted

# 90% — interleaved holdout
python wriva_work/scripts/generate_locked_splits.py "$SOURCE_PACK" \
  --out "$PACK_90" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode interleaved

# 75% — subset of contiguous train pool
python wriva_work/scripts/generate_locked_splits.py "$SOURCE_PACK" \
  --out "$PACK_75" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --train-subset-fraction 0.75 --copy-images
```

## Step 3 — Run factorial matrices

```bash
# 100% full-capture (primary)
bash wriva_work/scripts/submit_100pct_matrix.sh

# 90% interleaved
bash wriva_work/scripts/submit_interleaved_matrix.sh

# 75% / legacy locked contiguous WRIVA rows
bash wriva_work/scripts/submit_locked_v2_explicit_split_pipeline.sh
```

### Slurm jobs (individual rows)

| Row | Script |
|-----|--------|
| 1–2 | `sbatch_locked_v2_retrain_explicit_split_array.slurm` + metrics |
| 3–4 | `sbatch_colmap_locked_v2_sfm.slurm` → train → metrics |
| 5–6 | `sbatch_vggt_locked_v2.slurm` → metrics |
| 7 | `fsgr/scripts/submit_fsgr_pipeline.sh` |

## Step 4 — Metrics and tables

```bash
# DreamSim (OpenCLIP single-branch)
bash wriva_work/scripts/setup_dreamsim_env.sh
DREAMSIM_TYPE=open_clip_vitb32 MATRIX_LABEL=100pct \
  sbatch wriva_work/scripts/sbatch_dreamsim_7row.slurm

# Aggregate 100% vs 90% deltas
python wriva_work/scripts/aggregate_split_deltas.py
```

## Key scripts

| Script | Role |
|--------|------|
| `generate_locked_splits.py` | Build packs (`--split-mode sorted` / `interleaved`) |
| `submit_100pct_matrix.sh` | 100% full-capture 7-row matrix |
| `submit_interleaved_matrix.sh` | 90% interleaved 7-row matrix |
| `run_colmap_train_only_register.py` | COLMAP train-only SfM + holdout register |
| `run_nerf_metrics.py` | PSNR/SSIM/LPIPS |
| `run_dreamsim_metrics.py` | DreamSim (`--dreamsim-type open_clip_vitb32`) |
| `aggregate_split_deltas.py` | Compare capture budgets |

## Tests

```bash
cd fsgr && pytest -q
cd ssas && pytest -q
```

## Output layout (on scratch)

```text
$PACK_100/   # ..._locked_v2_100
$PACK_90/    # ..._interleaved
$PACK_75/    # ..._locked_v2_75
├── transforms.json
├── split_manifest_v2.json
├── outputs_*/ gs_*/ pose_exports/
└── metrics_eval_locked_v2_explicit_split/
```
