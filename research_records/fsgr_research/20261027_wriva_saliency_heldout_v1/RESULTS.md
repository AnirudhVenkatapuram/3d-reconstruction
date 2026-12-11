# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.30013642 | 15.0054 | 0.362953 | 0.556324 | 0 | 1269983 |
| stock | 0.29797794 | 15.0057 | 0.361714 | 0.555612 | 103.85 | 1269983 |
| fsgr_disabled | 0.29825909 | 15.0059 | 0.361676 | 0.555628 | 103.21 | 1269983 |
| saliency_05 | 0.29800005 | 15.0064 | 0.361796 | 0.555662 | 643.16 | 1269983 |
| saliency_10 | 0.29817713 | 15.0088 | 0.361889 | 0.555626 | 514.99 | 1269983 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "fsgr_disabled": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.0,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "saliency_05": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.4,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "saliency_10": {
    "vs_native": {
      "mean_improved": false,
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
    "advance_to_replication": false
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
