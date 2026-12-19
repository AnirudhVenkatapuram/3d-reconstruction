# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Reconstruction selection views overlap training by design; no reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0.06367354 | 23.1335 | 0.722054 | 0.336306 | 0 |
| stock | 0.06414660 | 23.3717 | 0.725918 | 0.333746 | 10.87 |
| residual | 0.06407425 | 23.3717 | 0.725924 | 0.333608 | 397.62 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "residual": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "vs_frozen": {
      "mean_improved": false,
      "fraction_not_worse": 0.4,
      "large_regressions": [
        {
          "image": "image_000061",
          "change": 0.0021543502807617188
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
