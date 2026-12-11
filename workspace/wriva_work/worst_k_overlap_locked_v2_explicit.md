# Worst-5 overlap — locked v2 **explicit eval** (job 11586729)

Source JSONs: `metrics_eval_locked_v2_explicit_split/*_11586729.json` on `_locked_v2_100` / `_locked_v2_75` packs. Same **10** test stems (`image_000091`–`image_000100`) for all four runs.

# Worst-5 overlap (`lowest_psnr`)
- **nerfacto_100:** `image_000095, image_000096, image_000093, image_000099, image_000100`
- **splat_100:** `image_000095, image_000096, image_000094, image_000093, image_000100`
- **nerfacto_75:** `image_000095, image_000096, image_000093, image_000094, image_000099`
- **splat_75:** `image_000095, image_000094, image_000096, image_000093, image_000092`

## Pairwise intersections

- **nerfacto_100** ∩ **splat_100** (4): `image_000093, image_000095, image_000096, image_000100`
- **nerfacto_100** ∩ **nerfacto_75** (4): `image_000093, image_000095, image_000096, image_000099`
- **nerfacto_100** ∩ **splat_75** (3): `image_000093, image_000095, image_000096`
- **splat_100** ∩ **nerfacto_75** (4): `image_000093, image_000094, image_000095, image_000096`
- **splat_100** ∩ **splat_75** (4): `image_000093, image_000094, image_000095, image_000096`
- **nerfacto_75** ∩ **splat_75** (4): `image_000093, image_000094, image_000095, image_000096`

## All pipelines (4-way)

- **Intersection:** `image_000093, image_000095, image_000096`
