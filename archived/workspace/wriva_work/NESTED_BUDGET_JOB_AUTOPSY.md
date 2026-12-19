# Nested budget job autopsy (2026-09-04 → 09-05)

## What succeeded
WRIVA retrain array **19299879_[0-5]** COMPLETED — configs on all three nested packs:
- `outputs_ds4_nested_i30k/.../config.yml`
- `gs_nested/.../config.yml`

## Why dependents said DependencyNeverSatisfied

| Parent | Failure | Effect |
|--------|---------|--------|
| **19299880** nested_metrics | `source .../slurm_common.sh` from **Slurm spool** (BASH_SOURCE dirname) | WRIVA DreamSim never ran |
| **19299898/906/914** COLMAP SfM | same spool `SCRIPT_DIR` bug | COLMAP train/met stuck |
| **19299901/909/917_0** VGGT | `prepare_vggt_locked_pack.py` looked for `github/jhapl-nerf/github/jhapl-nerf/scripts/vggt/...` | VGGT train/met stuck |

Zombie pending jobs from that wave were **scancel**’d.

## Fixes applied
1. Metrics / COLMAP / DreamSim scripts resolve `SCRIPT_DIR` via `SLURM_SUBMIT_DIR` / `NERF_ROOT` first.
2. VGGT prep path prefers `REPO_ROOT/scripts/vggt/...` (in-repo).
3. Submitter unsets leaked `SCRIPT_DIR` and exports `NERF_ROOT`.

## Resubmit (2026-09-05 evening)

Zombies from the failed wave: already cleared (none left in queue).

**WRIVA metrics (reuse completed trainings):**
- nested_metrics **19343288** → DreamSim **19343289–91**

**COLMAP + VGGT (fixed SCRIPT_DIR / VGGT path):**

| Budget | COLMAP SfM | train | met | VGGT inf | nerf | splat | met | DreamSim |
|--------|------------|-------|-----|----------|------|-------|-----|----------|
| nested_100pct | 19343363 | 19343364 | 19343365 | 19343366 | 19343367 | 19343368 | 19343369 | 19343370 |
| nested_90pct | 19343371 | 19343372 | 19343373 | 19343374 | 19343375 | 19343376 | 19343377 | 19343378 |
| nested_75pct | 19343379 | 19343380 | 19343381 | 19343382 | 19343383 | 19343384 | 19343385 | 19343386 |

Submitter fix: keep `SCRIPT_DIR` for the login submit script; jobs use `SLURM_SUBMIT_DIR` / `NERF_ROOT`.
