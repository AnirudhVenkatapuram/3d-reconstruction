# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.12756031 | 22.2461 | 0.685023 | 0.441601 | 0 | 460710 |
| stock | 0.12152096 | 22.6350 | 0.691520 | 0.433427 | 60.95 | 460710 |
| fsgr_disabled | 0.12151460 | 22.6351 | 0.691519 | 0.433426 | 61.02 | 460710 |
| saliency_rank | 0.12163414 | 22.6466 | 0.691578 | 0.433444 | 72.85 | 460710 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "fsgr_disabled": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.5333333333333333,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.9333333333333333,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": false
  },
  "saliency_rank": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.5333333333333333,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.9333333333333333,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": false,
      "fraction_not_worse": 0.4666666666666667,
      "large_regressions": [],
      "pass_gate": false
    }
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
