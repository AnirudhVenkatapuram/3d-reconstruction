# Worst-5 overlap (`lowest_psnr`)
- **nerfacto_100:** `image_000010, image_000070, image_000080, image_000050, image_000040`
- **splat_100:** `image_000090, image_000010, image_000070, image_000040, image_000099`
- **nerfacto_75:** `image_000045, image_000088, image_000012, image_000099, image_000056`
- **splat_75:** `image_000045, image_000088, image_000056, image_000012, image_000099`

## Pairwise intersections

- **nerfacto_100** ∩ **splat_100** (3): `image_000010, image_000040, image_000070`
- **nerfacto_100** ∩ **nerfacto_75** (0): `∅`
- **nerfacto_100** ∩ **splat_75** (0): `∅`
- **splat_100** ∩ **nerfacto_75** (1): `image_000099`
- **splat_100** ∩ **splat_75** (1): `image_000099`
- **nerfacto_75** ∩ **splat_75** (5): `image_000012, image_000045, image_000056, image_000088, image_000099`

## All pipelines (4-way)

- **Intersection:** `∅`
