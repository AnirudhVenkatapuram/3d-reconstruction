# Locked magnitude-rank confirmation

Two captures of the same campus; two actual initial training seeds for t02, one for t04. Validation only; no reporting-test selection.

| Case | Protocol | Native DreamSim | Disabled FSGR | Rank guide | Change vs native | Per-view gate |
|---|---|---:|---:|---:|---:|---|
| t02 seed42 | reconstruction | 0.05057447 | 0.05062240 | 0.05014597 | -0.847% | pass |
| t02 seed42 | heldout | 0.29797794 | 0.29825909 | 0.29811876 | +0.047% | fail |
| t04 seed42 | reconstruction | 0.12152096 | 0.12151460 | 0.12163414 | +0.093% | fail |
| t04 seed42 | heldout | 0.39257670 | 0.39257107 | 0.39225570 | -0.082% | fail |
| t02 seed43 | reconstruction | 0.21457660 | 0.21406105 | 0.21572789 | +0.537% | fail |
| t02 seed43 | heldout | 0.31166401 | 0.31170685 | 0.31145223 | -0.068% | fail |

Status: complete_locked_confirmation

A gate pass requires mean improvement over the frozen scene and the original per-view preservation gate against both native and disabled-guidance continuation. Small gains that fail confirmation remain negative replication results. Reporting-test views stay unused for choosing the next method.

```json
{
  "status": "complete_locked_confirmation",
  "cases": [
    {
      "case": "t02 seed42",
      "protocol": "reconstruction",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 24.650387954711913,
          "ssim": 0.7351519465446472,
          "lpips": 0.31908809542655947,
          "dreamsim": 0.05057446956634522,
          "dreamsim_std": 0.040368293734315816,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 24.650270843505858,
          "ssim": 0.7351550579071044,
          "lpips": 0.3190669775009155,
          "dreamsim": 0.050622403621673584,
          "dreamsim_std": 0.040374191212482737,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 24.658377838134765,
          "ssim": 0.7352265596389771,
          "lpips": 0.31897920966148374,
          "dreamsim": 0.050145971775054934,
          "dreamsim_std": 0.0399162287608163,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [],
          "pass_gate": true
        },
        "disabled": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [],
          "pass_gate": true
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 1.0,
          "large_regressions": [],
          "pass_gate": true
        }
      },
      "qualified": true,
      "relative_dreamsim_change_percent": -0.8472610686072857,
      "validation_images": [
        "image_000020",
        "image_000050",
        "image_000055",
        "image_000061",
        "image_000076"
      ],
      "metrics_sha256": {
        "stock": "4995f7f101dac52f3aae90eba4bb3bf32183df08c885e980dc49330cedd5836b",
        "fsgr_disabled": "c8e4e0d5e2fc4d9fb206d6115e65c874439a5197d82454a450feed42ff89ab56",
        "saliency_rank": "4c9290192f43ee3e5b8f51b3568153aa2831f161a35d2478aeb1f67f923e653f"
      }
    },
    {
      "case": "t02 seed42",
      "protocol": "heldout",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_heldout_v2",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 15.005650901794434,
          "ssim": 0.36171374320983884,
          "lpips": 0.5556116819381713,
          "dreamsim": 0.2979779362678528,
          "dreamsim_std": 0.09820483620383591,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 15.005907821655274,
          "ssim": 0.36167622208595274,
          "lpips": 0.5556276202201843,
          "dreamsim": 0.2982590913772583,
          "dreamsim_std": 0.09824350750928504,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 15.00891933441162,
          "ssim": 0.36189923286437986,
          "lpips": 0.5556124091148377,
          "dreamsim": 0.2981187582015991,
          "dreamsim_std": 0.09816706224770792,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": false,
          "fraction_not_worse": 0.6,
          "large_regressions": [],
          "pass_gate": false
        },
        "disabled": {
          "mean_improved": true,
          "fraction_not_worse": 1.0,
          "large_regressions": [],
          "pass_gate": true
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        }
      },
      "qualified": false,
      "relative_dreamsim_change_percent": 0.04725918150521036,
      "validation_images": [
        "image_000020",
        "image_000050",
        "image_000055",
        "image_000061",
        "image_000076"
      ],
      "metrics_sha256": {
        "stock": "88f473690b3edd7df30011a6f8c4a3a889eaa6fc41a2f5fa3f400919d81f6a64",
        "fsgr_disabled": "e8e3e57ca40b8d788eda224a416aad6f949204d239808a18bddfec55cf255b0c",
        "saliency_rank": "879e36a90b144d7605e7c6a94e26474f6153a6e458b407a2d6c79d85bb8d1f5b"
      }
    },
    {
      "case": "t04 seed42",
      "protocol": "reconstruction",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t04_reconstruction_v1",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 22.63503443400065,
          "ssim": 0.6915195405483245,
          "lpips": 0.43342744211355844,
          "dreamsim": 0.12152095635732015,
          "dreamsim_std": 0.09803136201568513,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 22.635070037841796,
          "ssim": 0.6915191570917766,
          "lpips": 0.4334264357884725,
          "dreamsim": 0.12151459852854411,
          "dreamsim_std": 0.09803956874983065,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 22.646611404418945,
          "ssim": 0.6915775696436565,
          "lpips": 0.4334443658590317,
          "dreamsim": 0.12163413763046264,
          "dreamsim_std": 0.0983363619205884,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": false,
          "fraction_not_worse": 0.5333333333333333,
          "large_regressions": [],
          "pass_gate": false
        },
        "disabled": {
          "mean_improved": false,
          "fraction_not_worse": 0.4666666666666667,
          "large_regressions": [],
          "pass_gate": false
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 0.9333333333333333,
          "large_regressions": [],
          "pass_gate": true
        }
      },
      "qualified": false,
      "relative_dreamsim_change_percent": 0.09313724688744252,
      "validation_images": [
        "image_000006",
        "image_000043",
        "image_000045",
        "image_000078",
        "image_000087",
        "image_000089",
        "image_000156",
        "image_000159",
        "image_000170",
        "image_000184",
        "image_000190",
        "image_000221",
        "image_000222",
        "image_000244",
        "image_000296"
      ],
      "metrics_sha256": {
        "stock": "c1a39085210584999f2d1db8fb02af3923633ecdbfa3050a32cfc71353b92148",
        "fsgr_disabled": "1168c52daac908ce89b5a85b6837bebb8b38349bc470d2eba43757456fda55c4",
        "saliency_rank": "c9d57ec138fba819924234311176c9d7ced0821f9309d5b5569a12069d5c1a8b"
      }
    },
    {
      "case": "t04 seed42",
      "protocol": "heldout",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t04_heldout_v1",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 14.117814000447591,
          "ssim": 0.4501911650101344,
          "lpips": 0.6351167023181915,
          "dreamsim": 0.3925767024358114,
          "dreamsim_std": 0.23421450302700864,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 14.117672411600749,
          "ssim": 0.450191401441892,
          "lpips": 0.6351245999336242,
          "dreamsim": 0.39257106781005857,
          "dreamsim_std": 0.23423511104773573,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 14.119944508870443,
          "ssim": 0.45031979779402415,
          "lpips": 0.6350208044052124,
          "dreamsim": 0.392255699634552,
          "dreamsim_std": 0.23403152354035384,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [],
          "pass_gate": false
        },
        "disabled": {
          "mean_improved": true,
          "fraction_not_worse": 0.5333333333333333,
          "large_regressions": [],
          "pass_gate": false
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 0.6666666666666666,
          "large_regressions": [],
          "pass_gate": false
        }
      },
      "qualified": false,
      "relative_dreamsim_change_percent": -0.08176817403265924,
      "validation_images": [
        "image_000006",
        "image_000043",
        "image_000045",
        "image_000078",
        "image_000087",
        "image_000089",
        "image_000156",
        "image_000159",
        "image_000170",
        "image_000184",
        "image_000190",
        "image_000221",
        "image_000222",
        "image_000244",
        "image_000296"
      ],
      "metrics_sha256": {
        "stock": "8598607b2a821344465e396b3e08c0f7203685bd26f8407cc86a7116b2b82f89",
        "fsgr_disabled": "d60b58b655cff3e71a8e93bf0f5d752f45ac73ed4b89981281f9249ab15c43e1",
        "saliency_rank": "52c940b990bc1e327f1cc136029f780413ce24aa9e013c89559c7f30f56838f8"
      }
    },
    {
      "case": "t02 seed43",
      "protocol": "reconstruction",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_reconstruction_recovery_v1",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 21.30295600891113,
          "ssim": 0.6688714385032654,
          "lpips": 0.44261597394943236,
          "dreamsim": 0.2145766019821167,
          "dreamsim_std": 0.22873400324772694,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 21.30968475341797,
          "ssim": 0.6689308643341064,
          "lpips": 0.4425745666027069,
          "dreamsim": 0.21406104564666747,
          "dreamsim_std": 0.228756238667277,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 21.28157958984375,
          "ssim": 0.6687942266464233,
          "lpips": 0.4423127412796021,
          "dreamsim": 0.21572788953781127,
          "dreamsim_std": 0.2293431744227961,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": false,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        },
        "disabled": {
          "mean_improved": false,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [
            {
              "image": "image_000055",
              "change": 0.04522502422332764
            }
          ],
          "pass_gate": false
        }
      },
      "qualified": false,
      "relative_dreamsim_change_percent": 0.5365391869662117,
      "validation_images": [
        "image_000020",
        "image_000050",
        "image_000055",
        "image_000061",
        "image_000076"
      ],
      "metrics_sha256": {
        "stock": "6e20eb72db6e13753b3280c99ae82a92eecc5c414979fbaa4ea04557312f259b",
        "fsgr_disabled": "675e5c321152deb1ae6d9c1ee1bcdc2dd06aa455137f1934f397026d3679d5f7",
        "saliency_rank": "10675f33a418082b827f1a76661025d8eb0fbffce6f509f49b054d9997649f1d"
      },
      "fresh_initial_training_seed_verified": true
    },
    {
      "case": "t02 seed43",
      "protocol": "heldout",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_rank_t02_seed43_heldout_recovery_v1",
      "status": "complete",
      "metrics": {
        "stock": {
          "psnr": 14.81152515411377,
          "ssim": 0.35719541907310487,
          "lpips": 0.5457517385482789,
          "dreamsim": 0.3116640090942383,
          "dreamsim_std": 0.12169838646927929,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "fsgr_disabled": {
          "psnr": 14.811598777770996,
          "ssim": 0.3571971595287323,
          "lpips": 0.5457667827606201,
          "dreamsim": 0.31170685291290284,
          "dreamsim_std": 0.12169852242873902,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "saliency_rank": {
          "psnr": 14.815363693237305,
          "ssim": 0.357405549287796,
          "lpips": 0.5456716001033783,
          "dreamsim": 0.31145223379135134,
          "dreamsim_std": 0.12142688578188644,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        },
        "disabled": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        },
        "frozen": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [],
          "pass_gate": false
        }
      },
      "qualified": false,
      "relative_dreamsim_change_percent": -0.06794987445051248,
      "validation_images": [
        "image_000020",
        "image_000050",
        "image_000055",
        "image_000061",
        "image_000076"
      ],
      "metrics_sha256": {
        "stock": "3fa7e895b81ad0c19c106d4c6d00a16dd346efe74bc594968a89090491e16ca9",
        "fsgr_disabled": "c0410788fe0a744297de3ce9b18ce355b247990f971804a6645d57b9850cbb1d",
        "saliency_rank": "84bfb5348bc3416e67682f3b847e3bc507c57fffa19dafcfd8f16b457bcfbaba"
      },
      "fresh_initial_training_seed_verified": true
    }
  ],
  "positive_method_claim": false,
  "scope": "Two captures of the same campus; two actual initial training seeds for t02, one for t04. Validation only; no reporting-test selection.",
  "all_dense_cases_qualified": false,
  "all_heldout_cases_qualified": false,
  "rank_configuration_replicated_across_both_protocols": false
}
```
