# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Selection uses explicit validation views; training overlap is recorded per protocol. No reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.05149367 | 24.3807 | 0.729595 | 0.323553 | 0 | 897804 |
| stock | 0.05057447 | 24.6504 | 0.735152 | 0.319088 | 88.12 | 897804 |
| fsgr_disabled | 0.05062240 | 24.6503 | 0.735155 | 0.319067 | 88.39 | 897804 |
| saliency_05 | 0.05046210 | 24.6554 | 0.735234 | 0.319007 | 481.67 | 897804 |
| saliency_10 | 0.05035268 | 24.6582 | 0.735269 | 0.318971 | 502.99 | 897804 |
| saliency_rank | 0.05014597 | 24.6584 | 0.735227 | 0.318979 | 97.02 | 897804 |
| feature_contrast | 0.05078481 | 24.6415 | 0.735099 | 0.319216 | 96.71 | 897804 |
| rgb_edges | 0.05064762 | 24.6534 | 0.735030 | 0.319201 | 97.24 | 897804 |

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
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": false
  },
  "saliency_05": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    }
  },
  "saliency_10": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": true,
    "vs_disabled": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    }
  },
  "saliency_rank": {
    "vs_native": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 1.0,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": true,
    "vs_disabled": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    }
  },
  "feature_contrast": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.0,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": false,
      "fraction_not_worse": 0.0,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_saliency_rank": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_rgb_edges": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [],
      "pass_gate": false
    },
    "feature_value_qualified": false
  },
  "rgb_edges": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": true,
      "fraction_not_worse": 0.8,
      "large_regressions": [],
      "pass_gate": true
    },
    "advance_to_replication": false,
    "vs_disabled": {
      "mean_improved": false,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    }
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
