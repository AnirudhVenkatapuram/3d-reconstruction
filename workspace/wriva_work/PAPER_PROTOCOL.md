# Frozen eval protocol (WRIVA · JHU APL) — update when you change checkpoints

**Dataset:** [WRIVA Public Data](https://ieee-dataport.org/open-access/wriva-public-data), DOI 10.21227/cjk5-gf33. Scene: processed pack under `wriva_work_exports` (e.g. `t02_v01_s00_input` = 100% frames; `t02_v01_s00_input_75pct` = 75% subset).

---

## Protocol v2 — locked splits + explicit eval (primary)

**Goal:** Identical **val/test** stems across **100% train** vs **75% train**; **75%** uses a deterministic subset of the **training pool** only. Implementation: [`SPLIT_PROTOCOL_V2.md`](SPLIT_PROTOCOL_V2.md), [`scripts/generate_locked_splits.py`](scripts/generate_locked_splits.py).

| Item | v1 (legacy) | v2 (Pipeline A — **current primary**) |
|------|-------------|----------------------------------------|
| NeRF / splat splits | `train_split_fraction` on merged frames (unless overridden) | Merged `transforms.json` includes **`train_filenames` / `val_filenames` / `test_filenames`** → dataparser locks train/val/test |
| 100% vs 75% | Different test stems (many v1 bundles) | Same **`transforms_val.json` / `transforms_test.json`**; only **`transforms_train.json`** shrinks |
| NeRF vs splat poses | Often mismatched (NeRF pack vs COLMAP splat) | **Both** on **`nerfstudio-data`** + WRIVA poses (pose parity for headline table) |
| COLMAP → splat (Pipeline B) | SfM on full bundle in older workflows | **Not completed** in this milestone — train-only SfM + `image_registrator` + separate 75% COLMAP still **TODO** |

### v2 locked packs (scratch)

| Condition | Path | Frames (train / val / test) |
|-----------|------|-----------------------------|
| Full training pool | `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100` | 85 / 5 / 10 |
| 75% of train only | `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75` | 64 / 5 / 10 |

`transforms_val.json` and `transforms_test.json` are **byte-identical** between `_100` and `_75`; `split_manifest_v2.json` in each directory.

**GPU training (first v2 attempt):** **11528020–11528023** → `outputs_ds4_locked_v2_i30k/`, `gs_locked_v2/` (merged `transforms.json` initially **without** filename lists).

**Explicit eval + retrain (primary checkpoints):** **11586728** (array 0–3) → **`outputs_ds4_locked_v2_explicit_split_i30k/`** (nerfacto), **`gs_locked_v2_explicit_split/`** (splatfacto). **Metrics:** **11586729** → [`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md) (`metrics_eval_locked_v2_explicit_split/`). **Worst-k:** [`worst_k_overlap_locked_v2_explicit.md`](worst_k_overlap_locked_v2_explicit.md). **Slides:** [`PRESENTATION_LOCKED_V2.md`](PRESENTATION_LOCKED_V2.md).

**Legacy metrics (do not use for v2 claims):** **11534663** used fractional eval on the old merged JSON — see historical section in [`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md).

---

## Legacy v1 checkpoint table

| Pipeline | Bundle / pack | Outputs dir | Config (example) | Checkpoint step | Train downscale | Eval split |
|----------|----------------|------------|------------------|-----------------|-----------------|------------|
| NeRF (nerfacto) | 100% | `.../t02_v01_s00_input/outputs_ds8/` | `.../2026-04-08_150440/config.yml` | 29999 | 8 | test (10 views) |
| NeRF (nerfacto) | 75% ds8 | `.../t02_v01_s00_input_75pct/outputs_ds8/` | `.../2026-04-08_150814/config.yml` | 29999 | 8 | test (7 views) |
| NeRF (nerfacto) | 75% ds4 qlt | `.../t02_v01_s00_input_75pct/outputs_ds4_qlt/` | `.../2026-04-08_200505/config.yml` | 39999 | 4 | test (7 views) |
| NeRF (nerfacto) | 75% ds4 i30k (fair baseline) | `.../t02_v01_s00_input_75pct/outputs_ds4_i30k/` | `.../2026-04-11_093405/config.yml` | 29999 | 4 | test — **run** `sbatch_nerf_metrics_compare_75pct_fair.slurm` |
| 3DGS (splatfacto) | VGGT 100% | `.../vggt_bundles/100pct/gs_outputs_colmap_v2/` | `.../2026-04-08_172038/config.yml` | 29999 | 4 (`images_4`) | test (13 views) |
| 3DGS (splatfacto) | VGGT 75% | `.../vggt_bundles/75pct/gs_outputs_colmap_v2/` | `.../2026-04-08_172919/config.yml` | 29999 | 4 | test (9 views) |

**Metrics JSON (on scratch):**  
- 3DGS 100 vs 75: `.../100pct/metrics_3dgs/splatfacto_100pct_gs_outputs_colmap_v2_11505769.json` (and 75% sibling + delta).  
- NeRF 75 ds8 vs ds4_qlt: `.../t02_v01_s00_input_75pct/metrics_eval/` job `11505744`.

**Cross-resolution warning:** Do not compare NeRF ds8 row to NeRF ds4 row as a single “improvement” number without a paragraph on GT resolution.

**Paper framing:** For v1 contribution, capture-budget wording, and 100% vs 75% splatfacto phrasing (aggregates vs paired stems), see [PAPER_SCOPE.md](PAPER_SCOPE.md). Related Work: [RELATED_WORK.md](RELATED_WORK.md). **Manuscript drafts** (pitch, takeaways, figure plan, outline): [PAPER_OUTLINE.md](PAPER_OUTLINE.md), [ELEVATOR_AND_CLAIMS.md](ELEVATOR_AND_CLAIMS.md), [PROGRESS_STATUS.md](../PROGRESS_STATUS.md) (key files table).
