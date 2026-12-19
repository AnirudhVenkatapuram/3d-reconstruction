# Corrected FSGR results

2026-10-19T02:46:58.956551+00:00

Completed metric sets: **6/6**. Same intended shared train/test views, seed 42, 30,000 steps.
DreamSim ↓ uses open_clip_vitb32. Missing results are not replaced by historical scores.

| Variant | Status | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Δ DS vs original same variant |
|---|---|---:|---:|---:|---:|---:|
| A0_splatfacto | complete | 24.5631 | 0.7885 | 0.2537 | 0.0539 | -0.0482 |
| A0_fsgr_control | complete | 24.0044 | 0.7553 | 0.2965 | 0.0998 | — |
| A1_sal_l1 | complete | 24.2518 | 0.7571 | 0.3019 | 0.0724 | -0.0576 |
| A2_densify | complete | 23.9445 | 0.7149 | 0.3735 | 0.1715 | 0.0101 |
| A3_perceptual | complete | 13.6519 | 0.3915 | 0.8734 | 0.8056 | 0.6837 |
| A4_full | complete | 13.5437 | 0.3987 | 0.8887 | 0.7789 | 0.5781 |

Original Splatfacto DreamSim: 0.1021. Original full FSGR: 0.2008.
Negative deltas indicate improvement. Single-seed comparisons do not establish statistical significance.

Slurm accounting:

```text
JobID|State|ExitCode
21534239|COMPLETED|0:0
21534239.batch|COMPLETED|0:0
21534240|COMPLETED|0:0
21534240.batch|COMPLETED|0:0
21534241|COMPLETED|0:0
21534241.batch|COMPLETED|0:0
21534242|COMPLETED|0:0
21534242.batch|COMPLETED|0:0
21534243|COMPLETED|0:0
21534243.batch|COMPLETED|0:0
21534243.0|COMPLETED|0:0
21534243.1|COMPLETED|0:0
21534244|COMPLETED|0:0
21534244.batch|COMPLETED|0:0
21534245|COMPLETED|0:0
21534245.batch|COMPLETED|0:0
```
