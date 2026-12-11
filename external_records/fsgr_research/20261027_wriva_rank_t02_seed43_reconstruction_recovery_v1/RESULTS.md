# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.21620946 | 21.3694 | 0.666615 | 0.439162 | 0 | 850328 |
| stock | 0.21457660 | 21.3030 | 0.668871 | 0.442616 | 86.85 | 850328 |
| fsgr_disabled | 0.21406105 | 21.3097 | 0.668931 | 0.442575 | 87.17 | 850328 |
| saliency_rank | 0.21572789 | 21.2816 | 0.668794 | 0.442313 | 95.96 | 850328 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "fsgr_disabled": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [
        {
          "image": "image_000055",
          "change": 0.03581506013870239
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "saliency_rank": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [
        {
          "image": "image_000055",
          "change": 0.04522502422332764
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": false,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    }
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
