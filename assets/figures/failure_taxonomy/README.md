# Failure taxonomy panels (not shipped)

GT|prediction composites include WRIVA ground-truth frames and are **not** committed to this repository (IEEE DataPort redistribution).

Regenerate locally (outside the git tree):

```bash
export FAILURE_TAXONOMY_ROOT="${FAILURE_TAXONOMY_ROOT:-$HOME/nerf/local_artifacts/failure_taxonomy}"

# Style contrast + nested budget residual (same locked test stems)
python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_NESTED_100" \
  --label nested_100pct --out-protocol nested_100 \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000095 image_000096 image_000093 image_000099

python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_NESTED_90" \
  --label nested_90pct --out-protocol nested_90 \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000095 image_000096

python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_NESTED_75" \
  --label nested_75pct --out-protocol nested_75 \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000095 image_000096

# Topology ablation (separate figure — not a capture budget)
python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_INTERLEAVED" \
  --label interleaved --out-protocol topology_interleaved \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000010 image_000070 image_000080 image_000090
```

Or run the recipe helper:

```bash
bash wriva_work/scripts/curate_failure_taxonomy_recipe.sh
```

Recommended figure set for Paper 1:

1. **Style contrast** — same stem, NeRF vs Splat (`095` / `096`) under `nested_100`
2. **Budget residual** — same stem `095` across `nested_100` / `nested_90` / `nested_75` for WRIVA NeRF and Splat
3. **Mild success** — at least one severity-1 panel (see `results/failure_taxonomy_sample.tsv`)
4. **Topology** — interleaved `010` / `070` under `topology_interleaved` (separate figure)

See [docs/failure-taxonomy.md](../../docs/failure-taxonomy.md).
