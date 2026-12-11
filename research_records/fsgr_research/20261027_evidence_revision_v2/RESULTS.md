# Validation discovery screen

Lower DreamSim/LPIPS and higher PSNR/SSIM are better.
Reconstruction selection views overlap training by design; no reporting-test selection.

| Option | DreamSim | PSNR | SSIM | LPIPS | Update/checkpoint seconds |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0.06367354 | 23.1335 | 0.722054 | 0.336306 | 0 |
| stock | 0.06854084 | 23.1107 | 0.719672 | 0.337307 | 9.83 |
| residual | 0.06870369 | 23.0945 | 0.719379 | 0.336903 | 398.47 |
| wd_r | 0.09647716 | 21.9084 | 0.682188 | 0.339318 | 80.58 |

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
  }
}
```

Time covers the update loop and checkpoint writing; startup, validation and metric extraction are excluded.
This is not a matched-wall-time comparison or an efficiency claim.
