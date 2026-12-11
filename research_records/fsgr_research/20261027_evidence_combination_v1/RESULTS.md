# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Reconstruction selection views overlap training by design; no reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0.06367354 | 23.1335 | 0.722054 | 0.336306 | 0 |
| stock | 0.06854084 | 23.1107 | 0.719672 | 0.337307 | 9.83 |
| residual | 0.06870369 | 23.0945 | 0.719379 | 0.336903 | 398.47 |
| wd_r | 0.09647716 | 21.9084 | 0.682188 | 0.339318 | 80.58 |
| wd_r_residual | 0.09577831 | 21.8833 | 0.682368 | 0.338589 | 469.42 |

Status: complete_discovery_only. This is one base training seed and one update-order seed.

## Fixed advancement gates

```json
{
  "residual": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.6,
      "large_regressions": [],
      "pass_gate": false
    },
    "vs_frozen": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.004978597164154053
        },
        {
          "image": "image_000061",
          "change": 0.015189170837402344
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "wd_r": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.029975712299346924
        },
        {
          "image": "image_000055",
          "change": 0.07919073104858398
        },
        {
          "image": "image_000061",
          "change": 0.03199338912963867
        },
        {
          "image": "image_000076",
          "change": 0.003472626209259033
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
          "change": 0.03522157669067383
        },
        {
          "image": "image_000055",
          "change": 0.08057999610900879
        },
        {
          "image": "image_000061",
          "change": 0.04823660850524902
        },
        {
          "image": "image_000076",
          "change": 0.004695594310760498
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false
  },
  "wd_r_residual": {
    "vs_native": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.028258323669433594
        },
        {
          "image": "image_000055",
          "change": 0.0781106948852539
        },
        {
          "image": "image_000061",
          "change": 0.031638264656066895
        },
        {
          "image": "image_000076",
          "change": 0.0034700632095336914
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
          "change": 0.0335041880607605
        },
        {
          "image": "image_000055",
          "change": 0.07949995994567871
        },
        {
          "image": "image_000061",
          "change": 0.047881484031677246
        },
        {
          "image": "image_000076",
          "change": 0.004693031311035156
        }
      ],
      "pass_gate": false
    },
    "advance_to_replication": false,
    "vs_residual": {
      "mean_improved": false,
      "fraction_not_worse": 0.2,
      "large_regressions": [
        {
          "image": "image_000050",
          "change": 0.028525590896606445
        },
        {
          "image": "image_000055",
          "change": 0.07587224245071411
        },
        {
          "image": "image_000061",
          "change": 0.0326923131942749
        },
        {
          "image": "image_000076",
          "change": 0.0033251047134399414
        }
      ],
      "pass_gate": false
    },
    "vs_wd_r": {
      "mean_improved": true,
      "fraction_not_worse": 1.0,
      "large_regressions": [],
      "pass_gate": true
    },
    "combination_qualified": false
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
