# Corrected FSGR results

Current recovered scores and retries are in [20261018_recovery_a100/RESULTS.md](../20261018_recovery_a100/RESULTS.md). Four metric sets are recovered; the perceptual/full runs are being retried. This file retains the earlier failed-evaluation summary.


2026-10-17T22:03:45.815106+00:00

Completed metric sets: **0/6**. Same intended shared train/test views, seed 42, 30,000 steps.
DreamSim ↓ uses open_clip_vitb32. Missing results are not replaced by historical scores.

| Variant | Status | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DreamSim ↓ | Δ DS vs original same variant |
|---|---|---:|---:|---:|---:|---:|
| A0_splatfacto | no completed metrics | — | — | — | — | — |
| A0_fsgr_control | no completed metrics | — | — | — | — | — |
| A1_sal_l1 | no completed metrics | — | — | — | — | — |
| A2_densify | no completed metrics | — | — | — | — | — |
| A3_perceptual | no completed metrics | — | — | — | — | — |
| A4_full | no completed metrics | — | — | — | — | — |

Original Splatfacto DreamSim: 0.1021. Original full FSGR: 0.2008.
Negative deltas indicate improvement. Single-seed comparisons do not establish statistical significance.

Slurm accounting:

```text
JobID|State|ExitCode
21505144|COMPLETED|0:0
21505144.batch|COMPLETED|0:0
21505145|COMPLETED|0:0
21505145.batch|COMPLETED|0:0
21505146|FAILED|1:0
21505146.batch|FAILED|1:0
21505147|COMPLETED|0:0
21505147.batch|COMPLETED|0:0
21505148|FAILED|1:0
21505148.batch|FAILED|1:0
21505149|COMPLETED|0:0
21505149.batch|COMPLETED|0:0
21505150|FAILED|1:0
21505150.batch|FAILED|1:0
21505151|COMPLETED|0:0
21505151.batch|COMPLETED|0:0
21505152|FAILED|1:0
21505152.batch|FAILED|1:0
21505153|FAILED|1:0
21505153.batch|FAILED|1:0
21505154|CANCELLED|0:0
21505155|FAILED|1:0
21505155.batch|FAILED|1:0
21505156|CANCELLED|0:0
```
