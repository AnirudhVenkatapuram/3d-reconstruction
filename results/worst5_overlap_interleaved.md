# Worst-5 PSNR overlap — 90% (`interleaved`)

Protocol: ~90% train; interleaved held-out test stems (`010,020,…,100`). Pack: `t02_v01_s00_input_locked_v2_100_interleaved`. Metric: `lowest_psnr`, k=5.

- **nerfacto_interleaved:** `image_000070, image_000010, image_000080, image_000040, image_000050`
- **splatfacto_interleaved:** `image_000090, image_000010, image_000060, image_000080, image_000070`
- **colmap_nerf_interleaved:** `image_000070, image_000010, image_000040, image_000050, image_000080`
- **colmap_splat_interleaved:** `image_000070, image_000010, image_000090, image_000040, image_000030`
- **fsgr_interleaved:** `image_000010, image_000070, image_000060, image_000090, image_000040`

## Pairwise intersections

- **nerfacto_interleaved** ∩ **splatfacto_interleaved** (3): `image_000010, image_000070, image_000080`
- **nerfacto_interleaved** ∩ **colmap_nerf_interleaved** (5): `image_000010, image_000040, image_000050, image_000070, image_000080`
- **nerfacto_interleaved** ∩ **colmap_splat_interleaved** (3): `image_000010, image_000040, image_000070`
- **nerfacto_interleaved** ∩ **fsgr_interleaved** (3): `image_000010, image_000040, image_000070`
- **splatfacto_interleaved** ∩ **colmap_nerf_interleaved** (3): `image_000010, image_000070, image_000080`
- **splatfacto_interleaved** ∩ **colmap_splat_interleaved** (3): `image_000010, image_000070, image_000090`
- **splatfacto_interleaved** ∩ **fsgr_interleaved** (4): `image_000010, image_000060, image_000070, image_000090`
- **colmap_nerf_interleaved** ∩ **colmap_splat_interleaved** (3): `image_000010, image_000040, image_000070`
- **colmap_nerf_interleaved** ∩ **fsgr_interleaved** (3): `image_000010, image_000040, image_000070`
- **colmap_splat_interleaved** ∩ **fsgr_interleaved** (4): `image_000010, image_000040, image_000070, image_000090`

## All pipelines (5-way)

- **Intersection:** `image_000010, image_000070`
