# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Reconstruction selection views overlap training by design; no reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Frozen base | 0.06367354 | 23.1335 | 0.722054 | 0.336306 | 0 | 891975 |
| stock | 0.06380858 | 23.5497 | 0.728890 | 0.330062 | 93.10 | 891975 |
| native_allocation | 0.06857724 | 23.1782 | 0.713916 | 0.343012 | 106.43 | 1200000 |
| guided_allocation | 0.07038246 | 23.2275 | 0.716238 | 0.340087 | 171.24 | 1200000 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "native_allocation": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.010731279850006104
        },
        {
          "image": "image_000055",
          "change": 0.01001960039138794
        },
        {
          "image": "image_000061",
          "change": 0.003974318504333496
        }
      ],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.011572420597076416
        },
        {
          "image": "image_000061",
          "change": 0.009573936462402344
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "guided_allocation": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.6,
      "large_regressions": [
        {
          "image": "image_000055",
          "change": 0.037820279598236084
        }
      ],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": false,
      "fraction_not_worse": 0.4,
      "large_regressions": [
        {
          "image": "image_000055",
          "change": 0.032409608364105225
        },
        {
          "image": "image_000061",
          "change": 0.0023031234741210938
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_native_allocation": {
      "mean_improved": false,
      "fraction_not_worse": 0.6,
      "large_regressions": [
        {
          "image": "image_000055",
          "change": 0.027800679206848145
        }
      ],
      "pass_gate": false
    },
    "allocation_qualified": false
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
