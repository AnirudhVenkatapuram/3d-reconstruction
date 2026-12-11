# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| stock | missing/failed | | | | | |
| fsgr_disabled | missing/failed | | | | | |
| saliency_rank | missing/failed | | | | | |

Status: incomplete. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
