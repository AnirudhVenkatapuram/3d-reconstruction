# Nested paired contrasts (same test stems)

Paired per-image deltas on the **intersection** of `image_stem` at **nested_100** (locked val/test). Positive Δ = method B − method A.
Uses the same stem-intersection logic as `paired_stems_metrics.py`.

## WRIVA splat vs COLMAP splat

- **A:** row 2 `WRIVA + 3DGS`  · **B:** row 4 `COLMAP + 3DGS`
- Paired stems: **10** (A-only 0, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 14.23 | 14.88 | 0.65 | 2.51 | 0.39 |
| ssim | 0.307 | 0.319 | 0.013 | 0.083 | 0.026 |
| lpips | 0.554 | 0.567 | 0.013 | 0.148 | 0.057 |
| dreamsim | 0.403 | 0.276 | -0.127 | 0.197 | -0.105 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000091 | 0.303 | 0.205 | -0.098 |
| image_000092 | 0.357 | 0.416 | +0.058 |
| image_000093 | 0.568 | 0.473 | -0.095 |
| image_000094 | 0.532 | 0.119 | -0.413 |
| image_000095 | 0.609 | 0.272 | -0.337 |
| image_000096 | 0.657 | 0.237 | -0.420 |
| image_000097 | 0.121 | 0.289 | +0.167 |
| image_000098 | 0.196 | 0.299 | +0.103 |
| image_000099 | 0.412 | 0.289 | -0.123 |
| image_000100 | 0.270 | 0.158 | -0.112 |

</details>

## WRIVA NeRF vs WRIVA splat

- **A:** row 1 `WRIVA + NeRF`  · **B:** row 2 `WRIVA + 3DGS`
- Paired stems: **10** (A-only 0, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 15.30 | 14.23 | -1.07 | 1.64 | -1.14 |
| ssim | 0.313 | 0.307 | -0.006 | 0.062 | -0.024 |
| lpips | 0.718 | 0.554 | -0.164 | 0.111 | -0.186 |
| dreamsim | 0.359 | 0.403 | 0.044 | 0.132 | 0.053 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000091 | 0.198 | 0.303 | +0.105 |
| image_000092 | 0.376 | 0.357 | -0.019 |
| image_000093 | 0.535 | 0.568 | +0.033 |
| image_000094 | 0.261 | 0.532 | +0.272 |
| image_000095 | 0.533 | 0.609 | +0.076 |
| image_000096 | 0.424 | 0.657 | +0.232 |
| image_000097 | 0.251 | 0.121 | -0.130 |
| image_000098 | 0.351 | 0.196 | -0.155 |
| image_000099 | 0.460 | 0.412 | -0.048 |
| image_000100 | 0.198 | 0.270 | +0.072 |

</details>
