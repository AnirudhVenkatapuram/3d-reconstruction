# WRIVA guide placement continuation screen

Validation only; DreamSim is primary (lower is better). These are continuation screens, not full training ablations.

| Protocol | Arm | DreamSim | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|
| reconstruction | frozen | 0.05149367 | 24.3807 | 0.729595 | 0.323553 |
| reconstruction | stock | 0.05057447 | 24.6504 | 0.735152 | 0.319088 |
| reconstruction | fsgr_disabled | 0.05062240 | 24.6503 | 0.735155 | 0.319067 |
| reconstruction | saliency_05 | 0.05046210 | 24.6554 | 0.735234 | 0.319007 |
| reconstruction | saliency_10 | 0.05035268 | 24.6582 | 0.735269 | 0.318971 |
| reconstruction | saliency_rank | 0.05014597 | 24.6584 | 0.735227 | 0.318979 |
| reconstruction | feature_contrast | 0.05078481 | 24.6415 | 0.735099 | 0.319216 |
| reconstruction | rgb_edges | 0.05064762 | 24.6534 | 0.735030 | 0.319201 |
| heldout | frozen | 0.30013642 | 15.0054 | 0.362953 | 0.556324 |
| heldout | stock | 0.29797794 | 15.0057 | 0.361714 | 0.555612 |
| heldout | fsgr_disabled | 0.29825909 | 15.0059 | 0.361676 | 0.555628 |
| heldout | saliency_05 | 0.29800005 | 15.0064 | 0.361796 | 0.555662 |
| heldout | saliency_10 | 0.29817713 | 15.0088 | 0.361889 | 0.555626 |
| heldout | saliency_rank | 0.29811876 | 15.0089 | 0.361899 | 0.555612 |
| heldout | feature_contrast | 0.29750222 | 15.0008 | 0.361494 | 0.555503 |
| heldout | rgb_edges | 0.29748147 | 15.0047 | 0.361559 | 0.555553 |

Status: complete_validation_discovery

A candidate must improve mean DreamSim over the frozen model and pass the original per-view gate versus both native and guidance-disabled continuation. A qualified discovery still requires t04 confirmation and a fresh training seed. t02/t04 are captures of the same campus, not independent sites.

```json
{
  "status": "complete_validation_discovery",
  "pose_source": "WRIVA",
  "reporting_test_scored": false,
  "protocols": {
    "reconstruction": {
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2",
      "status": "complete_discovery_only",
      "candidates": {
        "saliency_05": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "qualified_for_confirmation": false
        },
        "saliency_10": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "qualified_for_confirmation": true
        },
        "saliency_rank": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 1.0,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "qualified_for_confirmation": true
        },
        "feature_contrast": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.0,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": false,
            "fraction_not_worse": 0.0,
            "large_regressions": [],
            "pass_gate": false
          },
          "qualified_for_confirmation": false,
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
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "qualified_for_confirmation": false
        }
      },
      "control_mean_dreamsim_difference": 4.7934055328366365e-05,
      "num_train": 100,
      "num_validation": 5
    },
    "heldout": {
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_heldout_v2",
      "status": "complete_discovery_only",
      "candidates": {
        "saliency_05": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "qualified_for_confirmation": false
        },
        "saliency_10": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "qualified_for_confirmation": false
        },
        "saliency_rank": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 1.0,
            "large_regressions": [],
            "pass_gate": true
          },
          "qualified_for_confirmation": false
        },
        "feature_contrast": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "qualified_for_confirmation": false,
          "vs_saliency_rank": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "vs_rgb_edges": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [],
            "pass_gate": false
          },
          "feature_value_qualified": false
        },
        "rgb_edges": {
          "vs_frozen": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [],
            "pass_gate": false
          },
          "vs_disabled": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [],
            "pass_gate": true
          },
          "qualified_for_confirmation": false
        }
      },
      "control_mean_dreamsim_difference": 0.0002811551094055176,
      "num_train": 85,
      "num_validation": 5
    }
  },
  "cross_protocol_candidates": [],
  "positive_method_claim": false,
  "cross_protocol_feature_value_qualified": false
}
```
