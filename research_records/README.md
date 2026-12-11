# Local artifacts (not in git)

Machine-local outputs kept next to the clone but **outside** `github/jhapl-nerf/`.

## failure_taxonomy/

GT|prediction panels (WRIVA GT halves — not published with the repo).

Path: `~/nerf/local_artifacts/failure_taxonomy/`

| Subdir | Role |
|--------|------|
| `nested_100/` | Style-contrast + residual stems (legacy contiguous renders until nested jobs finish) |
| `nested_90/` / `nested_75/` | Budget residual (same stems) — refresh after nested metrics complete |
| `topology_interleaved/` | Topology ablation panels (`010`/`070`/…) — **not** a capture budget |
| `100pct/` / `interleaved/` | Legacy aliases from earlier curation |

Regenerate:

```bash
export FAILURE_TAXONOMY_ROOT=$HOME/nerf/local_artifacts/failure_taxonomy
bash github/jhapl-nerf/wriva_work/scripts/curate_failure_taxonomy_recipe.sh
```

### Paper figure recipe (minimum ≥6 panels)

1. **Style contrast:** `nested_100/nerfacto_image_000095_gt_pred.png` vs `splatfacto_image_000095_gt_pred.png` (and `096`)
2. **Milder residual:** `nested_100/splatfacto_image_000093_gt_pred.png` or `image_000100` (severity 2 in TSV)
3. **Topology catastrophe:** `topology_interleaved/fsgr_image_000010_gt_pred.png` + NeRF/splat on `010`/`070`
4. After nested jobs: same stem `095` under `nested_100` / `nested_90` / `nested_75` for WRIVA NeRF and Splat
