# Evaluation protocol

This benchmark compares **pose sources** and **view synthesizers** on real outdoor WRIVA scenes.

**Framing:** calibration, rendering representation, and capture geometry **interact**. Methods fail differently on the same views — this is not a leaderboard.

## Design axes

| Axis | Options |
|------|---------|
| **Pose source** | WRIVA export · COLMAP SfM · VGGT feedforward |
| **View synthesis** | Nerfacto (NeRF) · Splatfacto (3DGS) |
| **Capture budget** | Nested **100% / 90% / 75%** of the **same** training pool |
| **Topology ablation** (separate) | Contiguous-tail vs interleaved holdout |
| **Scene** | `t02` APL facade · `t04` varying-altitude track (same campus) |

**FSGR** is a separate study (WRIVA poses + VGGT features). It is **not** a cell in the 3×2 factorial table. See [paper2-fsgr.md](paper2-fsgr.md).

## Capture budgets (nested train subsets)

One **master** sorted train/val/test split. Budgets differ **only** in `|train|`; val/test stems are identical. Aggregate metrics may be compared across budgets because they score the **same** test views.

| Budget | Generator flags | Role |
|--------|-----------------|------|
| **100%** | `--split-mode sorted` | Full training pool |
| **90%** | `--split-mode sorted --train-subset-fraction 0.90` | Mid capture-stress |
| **75%** | `--split-mode sorted --train-subset-fraction 0.75` | Lower capture-stress |

```bash
bash wriva_work/scripts/generate_nested_budget_packs.sh

python wriva_work/scripts/assert_nested_budget_packs.py \
  --pack100 ..._nested_100 --pack90 ..._nested_90 --pack75 ..._nested_75
```

Typical counts:

| Scene | Train 100 / 90 / 75 | Val | Test |
|-------|---------------------|-----|------|
| `t02` APL facade | 85 / 77 / 64 | 5 | 10 |
| `t04` varying altitude | 300 / 275 / 237 | 15 | 30 |

## Scene recreation (`train_incl`)

For dense **scene recreation**, generate packs with `TRAIN_INCL=1` (or `--train-includes-eval`). Val/test stems stay in the eval JSONs for scoring, but those stems are also present in `train_filenames`.

```bash
TRAIN_INCL=1 bash wriva_work/scripts/generate_nested_budget_packs.sh
# → .../t02_v01_s00_input_nested_{100,90,75}_train_incl
```

Do not mix `train_incl` aggregates with novel-view holdout aggregates without labeling the protocol.

## Topology ablation (not a capture budget)

**Interleaved** holdout (`--split-mode interleaved`) changes **which** frames are test vs train. It is **not** “90% capture.” Do **not** subtract aggregate metrics against nested-budget tables — test stems differ.

| Protocol | Generator | Role |
|----------|-----------|------|
| Contiguous-tail | `--split-mode sorted` (master nested packs) | Primary nested protocol |
| Interleaved | `--split-mode interleaved` | Separate topology / missing-view ablation |

Submit topology jobs with [`submit_interleaved_matrix.sh`](../wriva_work/scripts/submit_interleaved_matrix.sh); label results **topology_interleaved**, never “90%.”

## Pipeline A — shared WRIVA poses (rows 1–2)

Both Nerfacto and Splatfacto train on `nerfstudio-data` with the **same** WRIVA camera poses. This isolates renderer differences under identical calibration.

- Downscale factor: 4 (`images_4/`) for fair NeRF vs splat comparison
- Training iterations: 30,000
- Metrics: PSNR, SSIM, LPIPS, DreamSim (`open_clip_vitb32`) — **DreamSim is primary**

## Pipeline B — COLMAP (rows 3–4)

Prefer **train-only** SfM, then register val/test so holdout geometry does not initialize the splat cloud ([`run_colmap_train_only_register.py`](../wriva_work/scripts/run_colmap_train_only_register.py)). Re-run SfM **per nested budget** (do not reuse the 100% sparse model for 90%/75%).

On altitude-varying captures, incremental SfM often yields **multiple disconnected models**. This repo keeps the **largest** reconstruction for export. Report registration coverage alongside metrics when coverage is incomplete.

## Pipeline C — VGGT feedforward (rows 5–6)

VGGT produces **feedforward** camera/geometry estimates. The pipeline writes COLMAP-compatible `sparse/` binaries for Nerfstudio export; this is a **format bridge**, not classical COLMAP SfM refinement on top of VGGT.

## FSGR (separate study)

FSGR uses **WRIVA poses** plus a **VGGT feature cache** (saliency/attention) to steer Splatfacto optimization. See [`fsgr/README.md`](../fsgr/README.md) and [paper2-fsgr.md](paper2-fsgr.md).

## Metrics

- **PSNR / SSIM / LPIPS** — [`run_nerf_metrics.py`](../wriva_work/scripts/run_nerf_metrics.py)
- **DreamSim** — [`run_dreamsim_metrics.py`](../wriva_work/scripts/run_dreamsim_metrics.py) with `--dreamsim-type open_clip_vitb32` and pinned `dreamsim==0.2.1`
- Nested / train_incl / multi-scene aggregates — [`aggregate_nested_budget_tables.py`](../wriva_work/scripts/aggregate_nested_budget_tables.py)
- Topology tables (separate) — [`aggregate_split_deltas.py`](../wriva_work/scripts/aggregate_split_deltas.py)
- FSGR ablations — [`aggregate_fsgr_paper2.py`](../wriva_work/scripts/aggregate_fsgr_paper2.py)

## Full matrix submit

```bash
# Novel-view nested budgets (default packs)
bash wriva_work/scripts/submit_nested_budget_matrix.sh

# Point packs at train_incl or another scene via PACK100/PACK90/PACK75 env vars
PACK100=.../t04_..._nested_100_train_incl \
PACK90=.../t04_..._nested_90_train_incl \
PACK75=.../t04_..._nested_75_train_incl \
  bash wriva_work/scripts/submit_nested_budget_matrix.sh
```

GPU jobs should request a CUDA architecture compatible with the installed `gsplat` build (on Rivanna: `--constraint=a6000`).
