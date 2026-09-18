# Nested paired contrasts (same test stems)

Paired per-image deltas on the **intersection** of `image_stem` at **nested_100** (locked val/test). Positive Δ = method B − method A.
Uses the same stem-intersection logic as `paired_stems_metrics.py`.

## WRIVA splat vs COLMAP splat

- **A:** row 2 `WRIVA + 3DGS`  · **B:** row 4 `COLMAP + 3DGS`
- Paired stems: **10** (A-only 0, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 23.56 | 21.01 | -2.56 | 1.93 | -3.22 |
| ssim | 0.755 | 0.656 | -0.099 | 0.112 | -0.090 |
| lpips | 0.293 | 0.369 | 0.076 | 0.144 | 0.082 |
| dreamsim | 0.102 | 0.113 | 0.011 | 0.065 | 0.008 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000091 | 0.013 | 0.055 | +0.042 |
| image_000092 | 0.010 | 0.019 | +0.009 |
| image_000093 | 0.325 | 0.351 | +0.025 |
| image_000094 | 0.044 | 0.018 | -0.026 |
| image_000095 | 0.289 | 0.250 | -0.039 |
| image_000096 | 0.148 | 0.024 | -0.124 |
| image_000097 | 0.045 | 0.135 | +0.090 |
| image_000098 | 0.085 | 0.210 | +0.125 |
| image_000099 | 0.008 | 0.014 | +0.006 |
| image_000100 | 0.054 | 0.050 | -0.003 |

</details>

## WRIVA NeRF vs WRIVA splat

- **A:** row 1 `WRIVA + NeRF`  · **B:** row 2 `WRIVA + 3DGS`
- Paired stems: **10** (A-only 0, B-only 0)

| Metric | mean A | mean B | mean Δ (B−A) | std Δ | median Δ |
|--------|--------|--------|--------------|-------|----------|
| psnr | 15.65 | 23.56 | 7.91 | 1.91 | 8.31 |
| ssim | 0.322 | 0.755 | 0.432 | 0.095 | 0.456 |
| lpips | 0.700 | 0.293 | -0.406 | 0.130 | -0.443 |
| dreamsim | 0.288 | 0.102 | -0.186 | 0.047 | -0.189 |

<details><summary>Per-stem DreamSim (paired)</summary>

| image_stem | DreamSim A | DreamSim B | Δ |
|------------|------------|------------|---|
| image_000091 | 0.195 | 0.013 | -0.182 |
| image_000092 | 0.231 | 0.010 | -0.221 |
| image_000093 | 0.475 | 0.325 | -0.150 |
| image_000094 | 0.199 | 0.044 | -0.155 |
| image_000095 | 0.392 | 0.289 | -0.103 |
| image_000096 | 0.345 | 0.148 | -0.197 |
| image_000097 | 0.259 | 0.045 | -0.214 |
| image_000098 | 0.312 | 0.085 | -0.228 |
| image_000099 | 0.280 | 0.008 | -0.272 |
| image_000100 | 0.194 | 0.054 | -0.141 |

</details>
