# Reproduction guide

Run the factorial benchmark on Rivanna HPC (UVA) or adapt paths for your cluster.

## Environment

**Conda env:** `ns2` (Nerfstudio + project dependencies)

```bash
conda env create -f environment/nerfstudio_environment.yml
conda activate ns2
pip install -e ./fsgr
# optional cross-altitude extension
pip install -e ./ssas
```

Pinned stack: Python 3.11, PyTorch 2.1.2+cu118, Nerfstudio 1.1.5 — see [`environment/nerfstudio_environment.yml`](../environment/nerfstudio_environment.yml).

**GPU** required for `ns-train` / splatfacto / DreamSim scoring. Prefer a CUDA arch matching the installed `gsplat` build (Rivanna: `-p gpu --constraint=a6000`). CPU-only: split generation, COLMAP SfM. Use **ns2** Python on Rivanna login nodes (`python3` may be too old).

## Paths

```bash
export EXPORTS=${EXPORTS:-/scratch/$USER/wriva/wriva_work_exports}
export SOURCE_PACK=${SOURCE_PACK:-$EXPORTS/t02_v01_s00_input_locked_v2_100}
export SLURM_ACCOUNT=${SLURM_ACCOUNT:-ml_at_uva}   # or spinquest_standard
export SLURM_PARTITION=${SLURM_PARTITION:-gpu}
```

For the altitude scene, point `SOURCE_PACK` at a `t04_…` Nerfstudio export before generating packs.

## Step 1 — Export WRIVA data

```bash
python scripts/wriva/export_nerfstudio.py "$WRIVA_SCENE_DIR" \
  -o "$NERF_PACK" --mode input
```

## Step 2 — Generate packs

```bash
# Novel-view nested budgets (100 / 90 / 75)
bash wriva_work/scripts/generate_nested_budget_packs.sh

# Scene recreation (train includes val/test stems)
TRAIN_INCL=1 bash wriva_work/scripts/generate_nested_budget_packs.sh

# Topology ablation (separate)
python wriva_work/scripts/generate_locked_splits.py "$SOURCE_PACK" \
  --out "${EXPORTS}/t02_v01_s00_input_locked_v2_100_interleaved" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode interleaved
```

## Step 3 — Submit matrices

```bash
# Nested 3×2 (WRIVA / COLMAP / VGGT × Nerfacto / Splatfacto)
bash wriva_work/scripts/submit_nested_budget_matrix.sh

# Point at train_incl or t04 packs via PACK100 / PACK90 / PACK75
PACK100=$EXPORTS/t04_v01_s00_input_nested_100_train_incl \
PACK90=$EXPORTS/t04_v01_s00_input_nested_90_train_incl \
PACK75=$EXPORTS/t04_v01_s00_input_nested_75_train_incl \
  bash wriva_work/scripts/submit_nested_budget_matrix.sh

# Topology ablation
bash wriva_work/scripts/submit_interleaved_matrix.sh

# FSGR component study
PROTOCOL=train_incl bash fsgr/scripts/submit_fsgr_paper2.sh
```

COLMAP SfM is CPU (`standard` partition); train/metrics/DreamSim are GPU. Set `REQUIRE_QC_PASS=0` on SfM export unless the exporter implements QC gating.

### Per-row Slurm scripts

| Rows | Scripts |
|------|---------|
| 1–2 WRIVA | nested retrain array + metrics |
| 3–4 COLMAP | `sbatch_colmap_locked_v2_sfm.slurm` → train → metrics |
| 5–6 VGGT | `sbatch_vggt_locked_v2.slurm` → metrics |
| FSGR | `fsgr/scripts/submit_fsgr_paper2.sh` |

## Step 4 — Aggregate

```bash
# Default t02 novel-view nested tables → wriva_work/ + results/
python wriva_work/scripts/aggregate_nested_budget_tables.py

# train_incl
python wriva_work/scripts/aggregate_nested_budget_tables.py \
  --pack100 $EXPORTS/t02_v01_s00_input_nested_100_train_incl \
  --pack90  $EXPORTS/t02_v01_s00_input_nested_90_train_incl \
  --pack75  $EXPORTS/t02_v01_s00_input_nested_75_train_incl \
  --out-dir wriva_work/train_incl \
  --results-dir results/train_incl

# t04 train_incl
python wriva_work/scripts/aggregate_nested_budget_tables.py \
  --pack100 $EXPORTS/t04_v01_s00_input_nested_100_train_incl \
  --pack90  $EXPORTS/t04_v01_s00_input_nested_90_train_incl \
  --pack75  $EXPORTS/t04_v01_s00_input_nested_75_train_incl \
  --out-dir wriva_work/t04_train_incl \
  --results-dir results/t04_train_incl

python wriva_work/scripts/aggregate_fsgr_paper2.py
python wriva_work/scripts/compute_pose_errors.py   # optional
```

DreamSim scoring (if not chained in the submitter):

```bash
DREAMSIM_TYPE=open_clip_vitb32 MATRIX_LABEL=nested_100pct \
  PACK100=$PACK MET_DIR=$PACK/metrics_eval_locked_v2_explicit_split \
  sbatch -A "$SLURM_ACCOUNT" -p gpu --constraint=a6000 \
  wriva_work/scripts/sbatch_dreamsim_7row.slurm
```

## Key scripts

| Script | Role |
|--------|------|
| `generate_nested_budget_packs.sh` | Nested 100/90/75 (+ `TRAIN_INCL=1`) |
| `assert_nested_budget_packs.py` | Val/test identity + train nesting |
| `submit_nested_budget_matrix.sh` | Full 3×2 nested submit |
| `submit_interleaved_matrix.sh` | Topology ablation |
| `run_colmap_train_only_register.py` | Train-only SfM + holdout register |
| `run_nerf_metrics.py` / `run_dreamsim_metrics.py` | Metrics |
| `aggregate_nested_budget_tables.py` | Paper tables |
| `aggregate_fsgr_paper2.py` | FSGR A0–A4 + tradeoff |

## Tests

```bash
cd fsgr && pytest -q
cd ssas && pytest -q
```

## Output layout

```text
$EXPORTS/t02_v01_s00_input_nested_{100,90,75}/
$EXPORTS/t02_v01_s00_input_nested_{100,90,75}_train_incl/
$EXPORTS/t04_v01_s00_input_nested_{100,90,75}_train_incl/
├── transforms.json
├── split_manifest_v2.json
├── pose_exports/{colmap,vggt}_nested_*pct/
├── outputs_*/ gs_*/ fsgr_*/
└── metrics_eval_locked_v2_explicit_split/
```

See also [reproducibility.md](reproducibility.md) and [evaluation-protocol.md](evaluation-protocol.md).
