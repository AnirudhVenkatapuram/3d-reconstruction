# Paper matrix GPU jobs

Orchestration: [`scripts/submit_paper_matrix_pipeline.sh`](scripts/submit_paper_matrix_pipeline.sh)  
Run from repo root: `cd /home/qzf7nj/nerf && bash wriva_work/scripts/submit_paper_matrix_pipeline.sh`

## Active submission (2026-07-15) — VGGT rows 5–6 — **COMPLETE**

| Stage | Job ID | Status |
|-------|--------|--------|
| VGGT inference + export | **17020372** | **COMPLETED** (2m20s) — 100 frames exported |
| VGGT + NeRF train | **17020373** | **COMPLETED** (1h28m) |
| VGGT + 3DGS train | **17020374** | **COMPLETED** (28m) |
| VGGT metrics | **17020375** | **COMPLETED** (3m41s) |

**VGGT test metrics (10/10 views):** NeRF 15.57 ± 1.57 · 3DGS 14.21 ± 2.25

Account: **ml_at_uva** · GPU: **a6000** on `udc-an38-1`

### Previous VGGT attempt (17020260) — handled 2026-07-15

| Job | Result | Fix |
|-----|--------|-----|
| 17020260 | **FAILED** — B200 GPU, PyTorch no sm_100 kernel | Switched to ml_at_uva + a6000 constraint |
| 17020261–17020263 | cancelled | Replaced by 17020373–17020375 |

## Previous — COLMAP rows 3–4 (complete)

| Stage | Job ID | Status |
|-------|--------|--------|
| COLMAP SfM + export | **16836621** | **COMPLETED** |
| COLMAP train array | **16838438** | pending (filtered splits + incremental downscale) |
| COLMAP metrics | **16838439** | pending (after 16838438) |

**Previous COLMAP chain (16836142–16836144):** 16836142 **FAILED** during holdout registration (`pycolmap.ImageRegistrationOptions` missing in pycolmap 3.10). 16836143/16836144 stuck as `DependencyNeverSatisfied` — cancelled and replaced.

**Fix applied:** `run_colmap_train_only_register.py` now uses `IncrementalMapper.register_next_image`; `colmap_sparse_to_transforms.py` uses `image.cam_from_world.matrix()` (3.10 API). SfM reuses existing `sparse/0` via `--skip-train-if-sparse` (~2 min vs ~5 min).

**Note:** holdout registration got 14/15 val+test cameras; `image_000092.jpg` failed (9/10 test views for metrics).

| Stage | Job ID | Status |
|-------|--------|--------|
| FSGR 75% | 16836130 | **FAILED** — broken VGGT package on scratch (`ImportError: PatchEmbed`) |
| VGGT rows 5–6 | 16836187 | **FAILED** — `/scratch/qzf7nj/vggt/demo_colmap.py` missing (incomplete clone) |

### Fix VGGT / FSGR before resubmitting

The scratch VGGT checkout is incomplete. Restore the full [VGGT](https://github.com/facebookresearch/vggt) repo so both exist:

```bash
# On Rivanna — example
cd /scratch/$USER
git clone https://github.com/facebookresearch/vggt.git   # or re-pull if partial
ls vggt/demo_colmap.py vggt/vggt/layers/__init__.py        # must exist
```

Then resubmit FSGR + VGGT only:

```bash
cd /home/qzf7nj/nerf
export VGGT_REPO=/scratch/$USER/vggt
bash wriva_work/scripts/submit_paper_matrix_fsgr_vggt_only.sh   # see below
```

Or manually:

```bash
export NERF_PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75
sbatch --export=NERF_PACK fsgr/scripts/sbatch_fsgr_precompute.slurm
# ... etc
export PACK=/scratch/$USER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
export VGGT_REPO=/scratch/$USER/vggt
sbatch --export=PACK,LABEL=100pct,VGGT_REPO --array=0 wriva_work/scripts/sbatch_vggt_locked_v2.slurm
```

## Why the first submit failed (jobs 16835993–16836002)

1. **Conda not on compute nodes** — `conda` is not in PATH on GPU nodes; weka miniforge path is not always mounted. Fixed in [`slurm_common.sh`](scripts/slurm_common.sh) by activating `~/.conda/envs/ns2/bin` directly.
2. **`--export=ALL` leaked `LABEL=fsgr_explicit_75pct`** into COLMAP jobs (wrong output path). Fixed by explicit `--export=PACK=...,LABEL=100pct` per job.
3. **VGGT prep bug** — `prepare_vggt_locked_pack.py` used `args.out` but `-o` dest is `o`. Fixed with `dest="out"`.

## Monitor

```bash
squeue -u $USER
tail -f /home/qzf7nj/nerf/slurm_logs/colmap_locked_*.out
tail -f /home/qzf7nj/nerf/slurm_logs/vggt_locked_*.out
```

After all jobs complete:

```bash
python wriva_work/scripts/aggregate_paper_table.py
conda activate ns2 && python wriva_work/scripts/generate_paper_matrix_bars.py
```
