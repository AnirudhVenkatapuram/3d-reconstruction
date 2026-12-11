# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.39531207 | 14.1007 | 0.449938 | 0.637502 | 0 | 470793 |
| stock | 0.39257670 | 14.1178 | 0.450191 | 0.635117 | 64.35 | 470793 |
| fsgr_disabled | 0.39257107 | 14.1177 | 0.450191 | 0.635125 | 64.09 | 470793 |
| saliency_rank | 0.39225570 | 14.1199 | 0.450320 | 0.635021 | 76.94 | 470793 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "fsgr_disabled": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.4666666666666667,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.6666666666666666,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "saliency_rank": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.6666666666666666,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": true,
      "fraction_not_worse": 0.5333333333333333,
      "large_regressions": [],
      "pass_gate": false
    }
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
