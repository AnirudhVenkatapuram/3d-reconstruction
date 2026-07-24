# Failure taxonomy panels (not shipped)

GT|prediction composites include WRIVA ground-truth frames and are **not** committed to this repository (IEEE DataPort redistribution).

Regenerate locally (outside the git tree), for example:

```bash
export FAILURE_TAXONOMY_ROOT="${FAILURE_TAXONOMY_ROOT:-$HOME/nerf/local_artifacts/failure_taxonomy}"

python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_100" \
  --label 100pct --out-protocol 100pct \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000095 image_000096 image_000093 image_000099

python wriva_work/scripts/curate_failure_taxonomy_panels.py \
  --pack "$PACK_90" \
  --label interleaved --out-protocol interleaved \
  --assets-root "$FAILURE_TAXONOMY_ROOT" \
  --stems image_000010 image_000070 image_000080 image_000090
```

See [docs/failure-taxonomy.md](../../docs/failure-taxonomy.md).
