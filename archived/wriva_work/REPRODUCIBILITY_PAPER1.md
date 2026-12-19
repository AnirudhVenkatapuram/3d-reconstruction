# Paper 1 reproducibility notes

Factorial: **pose source × renderer × nested capture budget**. Topology (interleaved) and FSGR are outside the 3×2 core.

## Nested packs (`t02`)

| Pack (under `/scratch/$USER/wriva/wriva_work_exports/`) | Train | Val | Test |
|--------------------------------------------------------|------:|----:|-----:|
| `t02_v01_s00_input_nested_100` | **85** | 5 | 10 |
| `t02_v01_s00_input_nested_90` | **77** | 5 | 10 |
| `t02_v01_s00_input_nested_75` | **64** | 5 | 10 |

Also: `*_nested_{100,90,75}_train_incl` (scene recreation) and `t04_v01_s00_input_nested_*_train_incl` (altitude track).

- Val/test stems identical across budgets within a scene; `train_75 ⊂ train_90 ⊂ train_100`.
- Labels: `nested_100pct` / `nested_90pct` / `nested_75pct`.
- Assert via `bash wriva_work/scripts/generate_nested_budget_packs.sh`.

## Factorial core (3×2)

| Row | Method | Pose | Renderer |
|-----|--------|------|----------|
| 1 | WRIVA + NeRF | WRIVA export | Nerfacto |
| 2 | WRIVA + 3DGS | WRIVA export | Splatfacto |
| 3 | COLMAP + NeRF | COLMAP SfM | Nerfacto |
| 4 | COLMAP + 3DGS | COLMAP SfM | Splatfacto |
| 5 | VGGT + NeRF | VGGT feedforward | Nerfacto |
| 6 | VGGT + 3DGS | VGGT feedforward | Splatfacto |

## DreamSim pin

- Type: **`open_clip_vitb32`** (`DREAMSIM_TYPE=open_clip_vitb32`)
- Aggregate prefers `*_with_dreamsim*open_clip_vitb32*.json`

## COLMAP

Train-only SfM per budget, then register holdout (`run_colmap_train_only_register.py`). Unregistered views are dropped from pose exports. On altitude-varying packs, report largest-component coverage.

## Regenerate tables

```bash
# Prefer ns2 Python on Rivanna
python wriva_work/scripts/aggregate_nested_budget_tables.py
python wriva_work/scripts/aggregate_fsgr_paper2.py
```

Full procedure: [`docs/reproduction.md`](../docs/reproduction.md).
