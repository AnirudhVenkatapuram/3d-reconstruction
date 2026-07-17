# Locked evaluation protocol

This benchmark compares **pose sources** and **view synthesizers** on one real outdoor WRIVA scene using a fixed train/val/test split. The protocol ensures fair cross-method comparison and prevents COLMAP test leakage.

## Design axes

| Axis | Options |
|------|---------|
| **Pose source** | WRIVA export · COLMAP SfM (train-only) · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) · FSGR (feature-steered splat) |

Each method row in the results table varies **one pose source × one renderer**, evaluated on the **same 10 held-out test images** (`image_000091`–`image_000100`).

## Locked splits

Generate deterministic splits with [`wriva_work/scripts/generate_locked_splits.py`](../wriva_work/scripts/generate_locked_splits.py):

```bash
# 100% training pool (85 train / 5 val / 10 test)
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "${NERF_PACK}_locked_100" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted

# 75% of train only — identical val/test
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "${NERF_PACK}_locked_75" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --train-subset-fraction 0.75 --copy-images
```

The generator writes:

- `transforms_train.json`, `transforms_val.json`, `transforms_test.json`
- Merged `transforms.json` with `train_filenames` / `val_filenames` / `test_filenames`
- `split_manifest_v2.json` for audit

**Validation:** `transforms_val.json` and `transforms_test.json` must be byte-identical between `_100` and `_75` packs.

## Pipeline A — shared WRIVA poses (rows 1–2, 7)

Both Nerfacto and Splatfacto train on `nerfstudio-data` with the **same** WRIVA camera poses. This isolates renderer differences under identical calibration.

- Downscale factor: 4 (`images_4/`) for fair NeRF vs splat comparison
- Training iterations: 30,000
- Metrics: PSNR, SSIM, LPIPS on the locked 10-view test set

## Pipeline B — COLMAP without test leakage (rows 3–4)

**Do not** run incremental SfM on test images if the resulting sparse point cloud initializes 3D Gaussians — that leaks test geometry.

**Correct workflow** ([`run_colmap_train_only_register.py`](../wriva_work/scripts/run_colmap_train_only_register.py)):

1. **SfM on training images only** — build `sparse/0` from train filenames
2. **Register val and test** with COLMAP `image_registrator` — poses without triangulating test points into the training cloud
3. Export poses to Nerfstudio format ([`colmap_sparse_to_transforms.py`](../wriva_work/scripts/colmap_sparse_to_transforms.py))
4. Train Nerfacto and Splatfacto on the exported poses

**Coverage caveat:** COLMAP may fail to register some views. Current results use 81/85 train and 9/10 test views; `image_000092` lacks a COLMAP pose.

## Pipeline C — VGGT feedforward (rows 5–6)

VGGT produces **feedforward** camera/geometry estimates. The pipeline writes COLMAP-compatible `sparse/` binaries for Nerfstudio export; this is a **format bridge**, not classical COLMAP SfM refinement on top of VGGT.

Poses are exported via [`vggt_sparse_to_transforms.py`](../wriva_work/scripts/vggt_sparse_to_transforms.py) with the same fixed `train_filenames` / `val_filenames` / `test_filenames`. Orchestration: [`sbatch_vggt_locked_v2.slurm`](../wriva_work/scripts/sbatch_vggt_locked_v2.slurm).

**Fairness note:** Prefer train-only VGGT inference (or train-only images in the VGGT bundle) when claiming no holdout leakage. Current public table numbers should be documented against the exact bundle policy used for each run.

## FSGR (row 7)

FSGR is **not** a pose×renderer cell. It uses **WRIVA poses** plus a **VGGT feature cache** (saliency/attention) to steer Splatfacto optimization. See [`fsgr/README.md`](../fsgr/README.md).

## Capture stress (secondary)

Compare 100% vs 75% training capture on **WRIVA-pose rows only**, where val/test splits are fully paired. Report per-stem deltas, not only aggregate means.

## Metrics

- **PSNR / SSIM / LPIPS** — [`run_nerf_metrics.py`](../wriva_work/scripts/run_nerf_metrics.py) (Nerfstudio eval; LPIPS uses TorchMetrics AlexNet by default). Optional `--pair-dir` writes separate GT/pred PNGs for DreamSim.
- **DreamSim** — [`run_dreamsim_metrics.py`](../wriva_work/scripts/run_dreamsim_metrics.py) in a dedicated env ([`setup_dreamsim_env.sh`](../wriva_work/scripts/setup_dreamsim_env.sh)). Default ensemble scorer; not identical to the WRIVA/ULTRRA OpenCLIP single-branch protocol.
- Splatfacto evaluation requires a working gsplat CUDA build on the GPU node.
