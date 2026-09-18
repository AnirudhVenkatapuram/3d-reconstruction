# Nested paired contrasts (same test stems)

Paired per-image deltas on the **intersection** of `image_stem` at **nested_100** (locked val/test). Positive Δ = method B − method A.
Uses the same stem-intersection logic as `paired_stems_metrics.py`.

## WRIVA splat vs COLMAP splat

- **A:** row 2 `WRIVA + 3DGS`  · **B:** row 4 `COLMAP + 3DGS`
- Paired stems: **11** (A-only 19, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 21.06 | 23.09 | 2.03 | 1.19 | 1.56 |
| ssim | 0.579 | 0.688 | 0.109 | 0.044 | 0.111 |
| lpips | 0.625 | 0.379 | -0.246 | 0.110 | -0.210 |
| dreamsim | 0.387 | 0.067 | -0.320 | 0.210 | -0.260 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000271 | 0.591 | 0.050 | -0.541 |
| image_000274 | 0.155 | 0.033 | -0.123 |
| image_000280 | 0.731 | 0.126 | -0.605 |
| image_000283 | 0.498 | 0.046 | -0.452 |
| image_000284 | 0.619 | 0.093 | -0.526 |
| image_000286 | 0.284 | 0.024 | -0.260 |
| image_000290 | 0.305 | 0.133 | -0.171 |
| image_000293 | 0.140 | 0.025 | -0.115 |
| image_000295 | 0.077 | 0.022 | -0.055 |
| image_000297 | 0.123 | 0.031 | -0.092 |
| image_000299 | 0.736 | 0.158 | -0.578 |

</details>

## WRIVA NeRF vs WRIVA splat

- **A:** row 1 `WRIVA + NeRF`  · **B:** row 2 `WRIVA + 3DGS`
- Paired stems: **30** (A-only 0, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 14.45 | 22.80 | 8.36 | 2.84 | 8.35 |
| ssim | 0.376 | 0.649 | 0.273 | 0.123 | 0.235 |
| lpips | 0.811 | 0.502 | -0.309 | 0.158 | -0.319 |
| dreamsim | 0.596 | 0.217 | -0.379 | 0.213 | -0.410 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000271 | 0.555 | 0.591 | +0.035 |
| image_000272 | 0.632 | 0.189 | -0.443 |
| image_000273 | 0.391 | 0.029 | -0.362 |
| image_000274 | 0.346 | 0.155 | -0.190 |
| image_000275 | 0.664 | 0.081 | -0.582 |
| image_000276 | 0.539 | 0.138 | -0.401 |
| image_000277 | 0.784 | 0.144 | -0.641 |
| image_000278 | 0.564 | 0.230 | -0.334 |
| image_000279 | 0.706 | 0.037 | -0.669 |
| image_000280 | 0.695 | 0.731 | +0.035 |
| image_000281 | 0.629 | 0.210 | -0.419 |
| image_000282 | 0.507 | 0.038 | -0.468 |
| image_000283 | 0.765 | 0.498 | -0.266 |
| image_000284 | 0.621 | 0.619 | -0.002 |
| image_000285 | 0.530 | 0.248 | -0.281 |
| image_000286 | 0.717 | 0.284 | -0.433 |
| image_000287 | 0.442 | 0.221 | -0.221 |
| image_000288 | 0.690 | 0.190 | -0.500 |
| image_000289 | 0.716 | 0.023 | -0.692 |
| image_000290 | 0.572 | 0.305 | -0.267 |
| image_000291 | 0.376 | 0.031 | -0.346 |
| image_000292 | 0.635 | 0.042 | -0.593 |
| image_000293 | 0.782 | 0.140 | -0.642 |
| image_000294 | 0.443 | 0.188 | -0.255 |
| image_000295 | 0.522 | 0.077 | -0.445 |
| image_000296 | 0.657 | 0.072 | -0.584 |
| image_000297 | 0.321 | 0.123 | -0.198 |
| image_000298 | 0.761 | 0.103 | -0.658 |
| image_000299 | 0.742 | 0.736 | -0.006 |
| image_000300 | 0.593 | 0.039 | -0.554 |

</details>
