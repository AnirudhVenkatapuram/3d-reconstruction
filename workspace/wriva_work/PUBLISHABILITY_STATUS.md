# Dual-paper publishability status

**Bar:** arXiv / workshop first. Second WRIVA scene deferred.

## Paper 1 (calibration × renderer × nested budget)

| Item | Status |
|------|--------|
| Nested 100/90/75 3×2 factorial + DreamSim | Done |
| Topology interleaved labeled separately | Done |
| mean±std nested tables + paired contrasts | Done (`aggregate_nested_budget_tables.py`) |
| Pose errors COLMAP/VGGT vs WRIVA | Done (`POSE_ERRORS_NESTED_100.md`) |
| Taxonomy checklist + panels | Done (`TAXONOMY_PUBLISHABILITY.md`, local panels) |
| Reproducibility appendix + draft outline | Done |
| Written LaTeX/PDF | **TODO** |
| Second scene | Deferred |
| Seed variance | Deferred |

## Paper 2 (FSGR boundary)

| Item | Status |
|------|--------|
| Ablation submitter A1–A4 × nested+interleaved | Done (`fsgr/scripts/submit_fsgr_paper2.sh`) |
| HP sweep flag `RUN_SWEEPS=1` | Done |
| Aggregate + tradeoff tables | Done (`aggregate_fsgr_paper2.py`) |
| Protocol doc | Done (`docs/paper2-fsgr.md`) |
| Job completion + filled tables | **In progress / after queue** |
| Qualitative FSGR panels | After metrics |
| Written draft | After results |

## Commands

```bash
# Paper 2 experiments
cd github/jhapl-nerf
bash fsgr/scripts/submit_fsgr_paper2.sh
RUN_SWEEPS=1 RUN_INTERLEAVED=0 bash fsgr/scripts/submit_fsgr_paper2.sh

# After jobs
python wriva_work/scripts/aggregate_fsgr_paper2.py
python wriva_work/scripts/aggregate_nested_budget_tables.py
python wriva_work/scripts/compute_pose_errors.py
```
