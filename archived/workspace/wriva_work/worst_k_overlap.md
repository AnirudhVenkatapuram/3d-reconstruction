# Worst-5 overlap (`lowest_psnr`)

**Protocol v2 (locked splits, same test stems):** see [`worst_k_overlap_locked_v2.md`](worst_k_overlap_locked_v2.md) after the metrics Slurm job completes (regenerated from `metrics_eval_locked_v2/*.json`).

**Scope:** Intersections below are **only** among stems that appear in each pipeline’s **worst-k** list for `lowest_psnr`. They do **not** enumerate the full test-set stem intersection between bundles. For **fair same-budget** architecture comparisons (e.g. nerfacto 75% vs splatfacto 75% on shared test stems), see [TAXONOMY_COMPARISON_CAVEATS.md](TAXONOMY_COMPARISON_CAVEATS.md) and the `cross_pipeline_compare` column in [failure_taxonomy_template.tsv](failure_taxonomy_template.tsv).

- **nerf_75_ds4_i30k:** `image_000044, image_000056, image_000099, image_000083, image_000016`
- **splatfacto_100pct:** `image_000033, image_000083, image_000001, image_000066, image_000099`
- **splatfacto_75pct:** `image_000064, image_000074, image_000001, image_000054, image_000086`

## Pairwise intersections

- **nerf_75_ds4_i30k** ∩ **splatfacto_100pct** (2): `image_000083, image_000099`
- **nerf_75_ds4_i30k** ∩ **splatfacto_75pct** (0): `∅`
- **splatfacto_100pct** ∩ **splatfacto_75pct** (1): `image_000001`

## All pipelines (3-way)

- **Intersection:** `∅`
