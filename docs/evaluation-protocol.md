# Locked evaluation protocol

This benchmark compares **pose sources** and **view synthesizers** on one real outdoor WRIVA scene. Capture is reported at three budgets — **100%**, **90%**, and **75%** — with the same seven method rows where available.

## Design axes

| Axis | Options |
|------|---------|
| **Pose source** | WRIVA export · COLMAP SfM · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) · FSGR (feature-steered splat) |
| **Capture budget** | 100% full train pool · 90% interleaved holdout · 75% train subset |

## Capture budgets

| Budget | Generator flags | Train policy | Scoring |
|--------|-----------------|--------------|---------|
| **100%** | `--split-mode sorted` | Full contiguous training pool; val/test held out | Primary full-capture table |
| **90%** | `--split-mode interleaved` | ~90% train; ~10% interleaved test (every ~Nth frame) | Novel-view / missing-frame holdout |
| **75%** | `--split-mode sorted --train-subset-fraction 0.75` | 75% of the contiguous training pool; same val/test as locked contiguous | Capture-stress ablation |

Generate packs with [`wriva_work/scripts/generate_locked_splits.py`](../wriva_work/scripts/generate_locked_splits.py):

```bash
# 100% — full contiguous training pool
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "${NERF_PACK}_locked_v2_100" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted

# 90% — interleaved holdout (~90% train)
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "${NERF_PACK}_locked_v2_100_interleaved" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode interleaved

# 75% — subset of contiguous training pool (same val/test as sorted lock)
python wriva_work/scripts/generate_locked_splits.py "$NERF_PACK" \
  --out "${NERF_PACK}_locked_v2_75" \
  --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
  --train-subset-fraction 0.75 --copy-images
```

The generator writes:

- `transforms_train.json`, `transforms_val.json`, `transforms_test.json`
- Merged `transforms.json` with `train_filenames` / `val_filenames` / `test_filenames`
- `split_manifest_v2.json` for audit

## Pipeline A — shared WRIVA poses (rows 1–2, 7)

Both Nerfacto and Splatfacto train on `nerfstudio-data` with the **same** WRIVA camera poses. This isolates renderer differences under identical calibration.

- Downscale factor: 4 (`images_4/`) for fair NeRF vs splat comparison
- Training iterations: 30,000
- Metrics: PSNR, SSIM, LPIPS, DreamSim (`open_clip_vitb32`)

## Pipeline B — COLMAP (rows 3–4)

Prefer **train-only** SfM, then register val/test with COLMAP `image_registrator`, so holdout geometry does not initialize the splat cloud ([`run_colmap_train_only_register.py`](../wriva_work/scripts/run_colmap_train_only_register.py)).

## Pipeline C — VGGT feedforward (rows 5–6)

VGGT produces **feedforward** camera/geometry estimates. The pipeline writes COLMAP-compatible `sparse/` binaries for Nerfstudio export; this is a **format bridge**, not classical COLMAP SfM refinement on top of VGGT.

## FSGR (row 7)

FSGR is **not** a pose×renderer cell. It uses **WRIVA poses** plus a **VGGT feature cache** (saliency/attention) to steer Splatfacto optimization. See [`fsgr/README.md`](../fsgr/README.md).

## Metrics

- **PSNR / SSIM / LPIPS** — [`run_nerf_metrics.py`](../wriva_work/scripts/run_nerf_metrics.py)
- **DreamSim** — [`run_dreamsim_metrics.py`](../wriva_work/scripts/run_dreamsim_metrics.py) with `--dreamsim-type open_clip_vitb32` and pinned `dreamsim==0.2.1` ([`setup_dreamsim_env.sh`](../wriva_work/scripts/setup_dreamsim_env.sh)). Do not mix ensemble DreamSim scores into the same table.
- Splatfacto evaluation requires a working gsplat CUDA build on the GPU node.
