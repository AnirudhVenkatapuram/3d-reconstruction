# A2 exp train + DreamSim jobs (updated 2026-07-16)

Active / current chain job IDs:

| Step | JobID | State (as of check) |
|------|-------|---------------------|
| A2 nerfacto train | 17039453 | COMPLETED (01:48:53, 0:0) |
| A2 splatfacto train | 17039500 | COMPLETED (00:20:26, 0:0) |
| A2 metrics | 17039501 | COMPLETED (00:07:44, 0:0) |
| WRIVA rows 1-2 retrain (array) | 17039502 | task 0 COMPLETED (JobIDRaw 17040505, 01:55:25); task 2 PENDING (Priority) |
| Rerender pairs (all 7 rows) | 17039503 | PENDING (Dependency) |
| DreamSim final pass | 17039504 | PENDING (Dependency) |

## A2 metrics (`metrics_eval_exp_a2/`, job 17039501, num_images=30)

| Method | PSNR | SSIM | LPIPS |
|--------|------|------|-------|
| nerfacto | 12.3363 | 0.3096 | 0.8719 |
| splatfacto | 12.6046 | 0.3822 | 0.7561 |

JSON: `nerfacto_exp_a2_17039501.json`, `splatfacto_exp_a2_17039501.json`

CONDA_BASE=/sfs/weka/applications/202606_build/software/standard/core/miniforge/24.3.0-py3.11
