# Nested capture-budget matrix jobs (Neil Paper 1 fix)

Submitted from `github/jhapl-nerf` on Rivanna (`-A ml_at_uva`).

## Packs (asserted)

| Pack | Train | Val | Test |
|------|------:|----:|-----:|
| `t02_v01_s00_input_nested_100` | 85 | 5 | 10 |
| `t02_v01_s00_input_nested_90` | 77 | 5 | 10 |
| `t02_v01_s00_input_nested_75` | 64 | 5 | 10 |

Val/test identical; `train_75 ⊂ train_90 ⊂ train_100`.

## WRIVA rows 1–2

| Step | Job ID |
|------|--------|
| Retrain array 0–5 (nerf/splat × 100/90/75) | **19299879** |
| Metrics (all three packs) | **19299880** |
| DreamSim nested_100 | **19299934** |
| DreamSim nested_90 | **19299935** |
| DreamSim nested_75 | **19299936** |

## COLMAP + VGGT (per budget)

| Budget | COLMAP SfM | COLMAP train | COLMAP met | VGGT inf | VGGT nerf | VGGT splat | VGGT met | DreamSim |
|--------|------------|--------------|------------|----------|-----------|------------|----------|----------|
| nested_100pct | 19299898 | 19299899 | 19299900 | 19299901 | 19299902 | 19299903 | 19299904 | 19299905 |
| nested_90pct | 19299906 | 19299907 | 19299908 | 19299909 | 19299910 | 19299911 | 19299912 | 19299913 |
| nested_75pct | 19299914 | 19299915 | 19299916 | 19299917 | 19299918 | 19299919 | 19299920 | 19299921 |

FSGR not submitted (`INCLUDE_FSGR=0` — outside factorial).

## After completion

```bash
cd github/jhapl-nerf
conda activate ns2
python wriva_work/scripts/aggregate_nested_budget_tables.py
python wriva_work/scripts/generate_paper_matrix_bars.py
bash wriva_work/scripts/curate_failure_taxonomy_recipe.sh  # refresh nested_90/75 panels
```

Topology ablation remains separate (`aggregate_split_deltas.py`) — do not subtract vs nested tables.
