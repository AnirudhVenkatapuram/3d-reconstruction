# Overnight monitor status

**Time:** 2026-07-21T04:14:00-04:00  
**Verdict:** Track A **DONE**; B/C still in queue

## Controllers
- Recover **exited normally** after Track A train/metrics/DreamSim completed (`17161985`/`17161986`/`17161987`). No restart needed.
- 10-minute `/loop` monitor still armed for B/C failures.

## Track A — COMPLETE
- SfM + QC pass; train/metrics/OpenCLIP DreamSim all **COMPLETED**.

## Track B/C — in flight
- a6000 COLMAP resubmits **17162479** / **17162482** (+ metrics/DreamSim deps) pending queue.
- FSGR trains **17161837** / **17161991** still running or pending metrics.
- Zombie deps **17161995** / **17162000** cancelled; **17161807** / **17161839** already dead.

## Code fixes (landed in repo)
1. FSGR `_resolve_layer_tokens` in `feature_extraction.py`
2. `#SBATCH --constraint=a6000` on `sbatch_colmap_locked_v2_train.slurm`
