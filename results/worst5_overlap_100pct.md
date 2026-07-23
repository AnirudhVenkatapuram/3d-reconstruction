# Worst-5 PSNR overlap — 100% (`100pct`)

Protocol: full contiguous training pool. Pack: `t02_v01_s00_input_locked_v2_100`. Metric: `lowest_psnr`, k=5.

- **nerfacto_100pct:** `image_000096, image_000093, image_000099, image_000095, image_000100`
- **splatfacto_100pct:** `image_000099, image_000096, image_000095, image_000100, image_000098`
- **colmap_nerf_100pct:** `image_000096, image_000093, image_000095, image_000097, image_000092`
- **colmap_splat_100pct:** `image_000093, image_000100, image_000091, image_000095, image_000098`
- **fsgr_100pct:** `image_000096, image_000099, image_000095, image_000093, image_000094`

## Pairwise intersections

- **nerfacto_100pct** ∩ **splatfacto_100pct** (4): `image_000095, image_000096, image_000099, image_000100`
- **nerfacto_100pct** ∩ **colmap_nerf_100pct** (3): `image_000093, image_000095, image_000096`
- **nerfacto_100pct** ∩ **colmap_splat_100pct** (3): `image_000093, image_000095, image_000100`
- **nerfacto_100pct** ∩ **fsgr_100pct** (4): `image_000093, image_000095, image_000096, image_000099`
- **splatfacto_100pct** ∩ **colmap_nerf_100pct** (2): `image_000095, image_000096`
- **splatfacto_100pct** ∩ **colmap_splat_100pct** (3): `image_000095, image_000098, image_000100`
- **splatfacto_100pct** ∩ **fsgr_100pct** (3): `image_000095, image_000096, image_000099`
- **colmap_nerf_100pct** ∩ **colmap_splat_100pct** (2): `image_000093, image_000095`
- **colmap_nerf_100pct** ∩ **fsgr_100pct** (3): `image_000093, image_000095, image_000096`
- **colmap_splat_100pct** ∩ **fsgr_100pct** (2): `image_000093, image_000095`

## All pipelines (5-way)

- **Intersection:** `image_000095`
