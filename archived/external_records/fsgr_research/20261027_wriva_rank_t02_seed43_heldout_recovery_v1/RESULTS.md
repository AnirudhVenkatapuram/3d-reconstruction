# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.31215818 | 14.8207 | 0.356983 | 0.546691 | 0 | 1186672 |
| stock | 0.31166401 | 14.8115 | 0.357195 | 0.545752 | 98.98 | 1186672 |
| fsgr_disabled | 0.31170685 | 14.8116 | 0.357197 | 0.545767 | 99.00 | 1186672 |
| saliency_rank | 0.31145223 | 14.8154 | 0.357406 | 0.545672 | 106.90 | 1186672 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "fsgr_disabled": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.2,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "saliency_rank": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": true,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    }
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
