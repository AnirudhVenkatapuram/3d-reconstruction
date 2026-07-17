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

**GPU required** for `ns-train`, `ns-eval`, and splatfacto metrics (gsplat CUDA). CPU-only steps: split generation, COLMAP SfM prep.

## Configuration

Set these before running pipelines:

```bash
export SCRATCH=/scratch/$USER          # HPC scratch prefix
export REPO=$HOME/nerf                 # clone path
export NERF_PACK=$SCRATCH/wriva/wriva_work_exports/t02_v01_s00_input
export LOCKED_100=${NERF_PACK}_locked_v2_100
export LOCKED_75=${NERF_PACK}_locked_v2_75
```

## Step 1 — Export WRIVA data

```bash
python scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE_DIR" \
  -o "$NERF_PACK" --mode input
```

## Step 2 — Generate locked splits

```bash
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "$LOCKED_100" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted

python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "$LOCKED_75" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --train-subset-fraction 0.75 --copy-images
```

## Step 3 — Run factorial matrix

One-shot orchestration for rows 1–7:

```bash
bash wriva_work/scripts/submit_paper_matrix_pipeline.sh
```

Or run WRIVA-pose baseline only:

```bash
bash wriva_work/scripts/submit_locked_v2_explicit_split_pipeline.sh
```

### Slurm jobs (individual rows)

| Row | Script |
|-----|--------|
| 1 | `sbatch_nerf_train_locked_v2.slurm` |
| 2 | `sbatch_splatfacto_locked_v2.slurm` |
| 3–4 | `sbatch_colmap_locked_v2_sfm.slurm` → `sbatch_colmap_locked_v2_train.slurm` → `sbatch_colmap_locked_v2_metrics.slurm` |
| 5–6 | `sbatch_vggt_locked_v2.slurm` → `sbatch_vggt_locked_v2_metrics.slurm` |
| 7 | `fsgr/scripts/submit_fsgr_pipeline.sh` |

## Step 4 — Metrics and figures

```bash
# Per-method metrics on locked test set
sbatch wriva_work/scripts/sbatch_locked_v2_metrics_explicit_split.slurm

# Regenerate results table
python wriva_work/scripts/aggregate_paper_table.py

# Generate figure PNGs
conda activate ns2
python wriva_work/scripts/plot_locked_v2_figures.py
python wriva_work/scripts/generate_paper_matrix_bars.py
```

Output figures → `assets/figures/` (copy from pack-local `figures_locked_v2/` after generation).

## Step 5 — Failure analysis

```bash
# Worst-k stem overlap across methods
python wriva_work/scripts/worst_k_overlap.py \
  "$LOCKED_100/metrics_eval_locked_v2_explicit_split/"*.json

# Paired capture-stress deltas
python wriva_work/scripts/paired_stems_metrics.py \
  metrics_100pct.json metrics_75pct.json --csv-out paired.csv
```

## DreamSim scoring (optional)

```bash
# One-time env under scratch
bash wriva_work/scripts/setup_dreamsim_env.sh

# Score saved GT/pred pairs (or Nerfstudio composites) and merge into metrics JSON
python wriva_work/scripts/run_dreamsim_metrics.py \
  --pair-dir "$LOCKED_100/metrics_eval_locked_v2_explicit_split/pairs_row1" \
  --metrics-json "$LOCKED_100/metrics_eval_locked_v2_explicit_split/nerfacto_explicit_100pct.json"

# Or run the 7-row DreamSim Slurm helper
sbatch wriva_work/scripts/sbatch_dreamsim_7row.slurm
```

## Key scripts

| Script | Role |
|--------|------|
| `generate_locked_splits.py` | Build locked train/val/test packs |
| `run_colmap_train_only_register.py` | COLMAP SfM without test leakage |
| `colmap_sparse_to_transforms.py` | Export COLMAP poses to Nerfstudio |
| `vggt_sparse_to_transforms.py` | Export VGGT poses to Nerfstudio |
| `run_nerf_metrics.py` | Per-image PSNR/SSIM/LPIPS + renders / `--pair-dir` |
| `run_dreamsim_metrics.py` | DreamSim distance on GT/pred pairs |
| `setup_dreamsim_env.sh` | Dedicated DreamSim conda/venv helper |
| `aggregate_paper_table.py` | Regenerate Table 1 CSV/MD |
| `plot_locked_v2_figures.py` | Aggregate and per-view figures |

## Tests

```bash
cd fsgr && pytest -q
cd ssas && pytest -q
```

CPU-only tests; no GPU or real VGGT checkpoint required.

## Output layout (on scratch)

```text
$LOCKED_100/
├── transforms.json                 # merged with filename lists
├── transforms_train/val/test.json
├── split_manifest_v2.json
├── outputs_ds4_locked_v2_explicit_split_i30k/   # NeRF
├── gs_locked_v2_explicit_split/                 # Splatfacto
├── colmap_sfm_locked/sparse/0/                  # COLMAP sparse
├── pose_exports/colmap_100pct/transforms.json
├── fsgr_locked_v2/                              # FSGR
└── metrics_eval_locked_v2_explicit_split/       # per-method JSON
```
