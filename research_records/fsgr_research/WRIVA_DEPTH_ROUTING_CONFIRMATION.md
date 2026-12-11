# Locked depth-gradient routing contrast

Fixed quantile targets and depth weight0.001. Validation only. Diagnostic gradient-routing contrast, not a promoted universal method. Two captures of one campus.

| Capture | Initial seed | Protocol | Native depth output | Coupled depth | Separate all | Shape frozen | Shape vs separate all | Original per-view gate |
|---|---:|---|---:|---:|---:|---:|---:|---|
| t02 | 42 | reconstruction | 0.04876513 | 0.04503924 | 0.05795357 | 0.04025352 | -30.54% | fail |
| t02 | 42 | heldout | 0.33168845 | 0.27532324 | 0.27035252 | 0.35381839 | +30.87% | fail |
| t04 | 42 | reconstruction | 0.10227954 | 0.10482287 | 0.12007596 | 0.12753344 | +6.21% | fail |
| t04 | 42 | heldout | 0.42439071 | 0.39058144 | 0.39465847 | 0.41342987 | +4.76% | fail |
| t02 | 43 | reconstruction | 0.04852533 | 0.07748729 | 0.15162475 | 0.14509457 | -4.31% | fail |
| t02 | 43 | heldout | 0.26772183 | 0.28189083 | 0.36177034 | 0.33206886 | -8.21% | fail |

Status: complete_fixed_contrast_replication

The discovery held-out penalty is dominated by one close-person view. A repeat of the mean direction alone does not establish a broad generalization boundary. Every view and original preservation gate remains in the record. Reporting tests do not select these settings.

```json
{
  "status": "complete_fixed_contrast_replication",
  "decision_sha256": "b2ff239b1aa8036b8e369b55f8ba68af50fa1030df3c3e540a2852ada72cb9da",
  "cases": [
    {
      "capture": "t02",
      "training_seed": 42,
      "protocol": "reconstruction",
      "phase": "discovery",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_reconstruction_routing_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 23.97989730834961,
          "ssim": 0.730156409740448,
          "lpips": 0.3196432739496231,
          "dreamsim": 0.048765134811401364,
          "dreamsim_std": 0.0272835161330298,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 24.322786712646483,
          "ssim": 0.7458681702613831,
          "lpips": 0.29523637890815735,
          "dreamsim": 0.045039236545562744,
          "dreamsim_std": 0.04016305529739294,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 23.76840744018555,
          "ssim": 0.724642276763916,
          "lpips": 0.3310018301010132,
          "dreamsim": 0.05795357227325439,
          "dreamsim_std": 0.03568535183483895,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 24.29272880554199,
          "ssim": 0.747621726989746,
          "lpips": 0.28347163200378417,
          "dreamsim": 0.040253520011901855,
          "dreamsim_std": 0.034654244513649915,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.02345806360244751
              },
              {
                "image": "image_000055",
                "change": 0.020502448081970215
              },
              {
                "image": "image_000061",
                "change": 0.01200413703918457
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.0,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.0014362335205078125
              },
              {
                "image": "image_000055",
                "change": 0.015180230140686035
              },
              {
                "image": "image_000061",
                "change": 0.044820964336395264
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.2,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.0014944076538085938
              },
              {
                "image": "image_000055",
                "change": 0.011273205280303955
              },
              {
                "image": "image_000061",
                "change": 0.023062169551849365
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.2,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.001737833023071289
              },
              {
                "image": "image_000055",
                "change": 0.014795660972595215
              },
              {
                "image": "image_000061",
                "change": 0.023398518562316895
              },
              {
                "image": "image_000076",
                "change": 0.0021672844886779785
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.0065528154373168945
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.0036429762840270996
              },
              {
                "image": "image_000061",
                "change": 0.0011611580848693848
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.003701150417327881
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.003944575786590576
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": true,
        "fraction_not_worse": 0.8,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.002206742763519287
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": -30.541779509114264,
      "direction_matches_discovery": true,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000020": 0.002206742763519287,
        "image_000050": -0.016905248165130615,
        "image_000055": -0.02569282054901123,
        "image_000061": -0.04365980625152588,
        "image_000076": -0.004449129104614258
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000020",
        "largest_signed_increase": 0.002206742763519287,
        "fraction_of_signed_total_increase": null
      },
      "metrics_sha256": {
        "stock_depth_output": "dfbb2f22eec4a42095fe65fd639c2a83528b7dfc16c66e02626c4a37f661e048",
        "depth_001": "2ecf09abe46823d13fee2e699ad58689e4abe8f03f4377131b1c11318c5f4733",
        "separate_all_001": "85be6374611e64502bd7b94bda8fa324de318aaebfec6c53799cb814a4667e04",
        "shape_frozen_001": "688294b0aa832e471ec2af0fc1c0507db4af5669ce9f0aacd112792ef7f282d3"
      }
    },
    {
      "capture": "t02",
      "training_seed": 42,
      "protocol": "heldout",
      "phase": "discovery",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_heldout_routing_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 14.397096824645995,
          "ssim": 0.36121706366539,
          "lpips": 0.5503689885139466,
          "dreamsim": 0.33168845176696776,
          "dreamsim_std": 0.12177676684424298,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 15.145113945007324,
          "ssim": 0.3677140176296234,
          "lpips": 0.5384908735752105,
          "dreamsim": 0.27532323598861697,
          "dreamsim_std": 0.07676277250615468,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 15.382500076293946,
          "ssim": 0.3650843262672424,
          "lpips": 0.5364491462707519,
          "dreamsim": 0.2703525185585022,
          "dreamsim_std": 0.10548553591716774,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 14.760113525390626,
          "ssim": 0.36237934827804563,
          "lpips": 0.5645280122756958,
          "dreamsim": 0.35381839275360105,
          "dreamsim_std": 0.15445930375446923,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.05222737789154053
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.044935643672943115
              },
              {
                "image": "image_000061",
                "change": 0.030832886695861816
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.029852747917175293
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.02978748083114624
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.03742903470993042
              },
              {
                "image": "image_000055",
                "change": 0.08800190687179565
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.030137300491333008
              },
              {
                "image": "image_000055",
                "change": 0.3207559585571289
              },
              {
                "image": "image_000061",
                "change": 0.06515884399414062
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.26942330598831177
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.2831484079360962
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": false,
        "fraction_not_worse": 0.2,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.008214056491851807
          },
          {
            "image": "image_000055",
            "change": 0.3888266086578369
          },
          {
            "image": "image_000061",
            "change": 0.03432595729827881
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": 30.872978228622472,
      "direction_matches_discovery": true,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000020": 0.008214056491851807,
        "image_000050": -0.014798343181610107,
        "image_000055": 0.3888266086578369,
        "image_000061": 0.03432595729827881,
        "image_000076": 0.0007610917091369629
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000055",
        "largest_signed_increase": 0.3888266086578369,
        "fraction_of_signed_total_increase": 0.9317019977505222
      },
      "metrics_sha256": {
        "stock_depth_output": "5bd01864a3dba2f99cb73fb03e32e900e079896ca281244417f15433e666f0e3",
        "depth_001": "a9f338cbc3582eba023c9c16e0ab6078a8c48a58520214ae61403440509f41ea",
        "separate_all_001": "aa113fdec300bf7e7b07ac05298b45b0d9ff312f80c5a370c1b9012000abf98c",
        "shape_frozen_001": "1f7959bfb8dd539aaee5de388687876b904933e42147ee771cdf2832984f9382"
      }
    },
    {
      "capture": "t04",
      "training_seed": 42,
      "protocol": "reconstruction",
      "phase": "fixed_contrast_replication",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_t04_seed42_reconstruction_routing_confirmation_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 23.059210586547852,
          "ssim": 0.6924110233783722,
          "lpips": 0.4272323101758957,
          "dreamsim": 0.10227953990300497,
          "dreamsim_std": 0.06130840420962944,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 22.838115564982097,
          "ssim": 0.6910664816697438,
          "lpips": 0.4318624347448349,
          "dreamsim": 0.1048228661219279,
          "dreamsim_std": 0.05707038286149199,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 22.515543619791668,
          "ssim": 0.6938940445582072,
          "lpips": 0.42356358766555785,
          "dreamsim": 0.12007596492767333,
          "dreamsim_std": 0.11236374114194489,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 22.20318209330241,
          "ssim": 0.6832006533940633,
          "lpips": 0.4486102819442749,
          "dreamsim": 0.1275334397951762,
          "dreamsim_std": 0.12206127581945378,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.5333333333333333,
            "large_regressions": [
              {
                "image": "image_000045",
                "change": 0.026896953582763672
              },
              {
                "image": "image_000078",
                "change": 0.137118399143219
              },
              {
                "image": "image_000156",
                "change": 0.0061051249504089355
              },
              {
                "image": "image_000159",
                "change": 0.07106119394302368
              },
              {
                "image": "image_000170",
                "change": 0.06431376934051514
              },
              {
                "image": "image_000184",
                "change": 0.25218337774276733
              },
              {
                "image": "image_000222",
                "change": 0.011891007423400879
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000045",
                "change": 0.03255343437194824
              },
              {
                "image": "image_000078",
                "change": 0.0967211127281189
              },
              {
                "image": "image_000087",
                "change": 0.02157604694366455
              },
              {
                "image": "image_000170",
                "change": 0.03309488296508789
              },
              {
                "image": "image_000184",
                "change": 0.2303953766822815
              },
              {
                "image": "image_000222",
                "change": 0.007860004901885986
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000045",
                "change": 0.0249556303024292
              },
              {
                "image": "image_000087",
                "change": 0.011384129524230957
              },
              {
                "image": "image_000156",
                "change": 0.010858535766601562
              },
              {
                "image": "image_000159",
                "change": 0.04799973964691162
              },
              {
                "image": "image_000184",
                "change": 0.06745553016662598
              },
              {
                "image": "image_000221",
                "change": 0.01865971088409424
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000045",
                "change": 0.029674172401428223
              },
              {
                "image": "image_000087",
                "change": 0.01909494400024414
              },
              {
                "image": "image_000156",
                "change": 0.01468425989151001
              },
              {
                "image": "image_000159",
                "change": 0.053334712982177734
              },
              {
                "image": "image_000184",
                "change": 0.08957654237747192
              },
              {
                "image": "image_000221",
                "change": 0.02452707290649414
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.26666666666666666,
            "large_regressions": [
              {
                "image": "image_000043",
                "change": 0.006227076053619385
              },
              {
                "image": "image_000045",
                "change": 0.010027766227722168
              },
              {
                "image": "image_000078",
                "change": 0.042815327644348145
              },
              {
                "image": "image_000087",
                "change": 0.05615353584289551
              },
              {
                "image": "image_000089",
                "change": 0.008290886878967285
              },
              {
                "image": "image_000159",
                "change": 0.022160887718200684
              },
              {
                "image": "image_000170",
                "change": 0.05780041217803955
              },
              {
                "image": "image_000184",
                "change": 0.30881267786026
              },
              {
                "image": "image_000221",
                "change": 0.020298480987548828
              },
              {
                "image": "image_000222",
                "change": 0.010472893714904785
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000006",
                "change": 0.006285130977630615
              },
              {
                "image": "image_000045",
                "change": 0.01568424701690674
              },
              {
                "image": "image_000087",
                "change": 0.1326214075088501
              },
              {
                "image": "image_000089",
                "change": 0.014914929866790771
              },
              {
                "image": "image_000170",
                "change": 0.026581525802612305
              },
              {
                "image": "image_000184",
                "change": 0.28702467679977417
              },
              {
                "image": "image_000221",
                "change": 0.024360299110412598
              },
              {
                "image": "image_000222",
                "change": 0.006441891193389893
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000045",
                "change": 0.008086442947387695
              },
              {
                "image": "image_000087",
                "change": 0.1224294900894165
              },
              {
                "image": "image_000184",
                "change": 0.12408483028411865
              },
              {
                "image": "image_000221",
                "change": 0.0461040735244751
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4666666666666667,
            "large_regressions": [
              {
                "image": "image_000006",
                "change": 0.012537539005279541
              },
              {
                "image": "image_000045",
                "change": 0.012804985046386719
              },
              {
                "image": "image_000087",
                "change": 0.1301403045654297
              },
              {
                "image": "image_000156",
                "change": 0.005477607250213623
              },
              {
                "image": "image_000159",
                "change": 0.004434406757354736
              },
              {
                "image": "image_000184",
                "change": 0.1462058424949646
              },
              {
                "image": "image_000221",
                "change": 0.051971435546875
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000006",
            "change": 0.015074193477630615
          },
          {
            "image": "image_000043",
            "change": 0.011645913124084473
          },
          {
            "image": "image_000087",
            "change": 0.11104536056518555
          },
          {
            "image": "image_000089",
            "change": 0.028190970420837402
          },
          {
            "image": "image_000184",
            "change": 0.056629300117492676
          },
          {
            "image": "image_000190",
            "change": 0.027664661407470703
          },
          {
            "image": "image_000221",
            "change": 0.02744436264038086
          },
          {
            "image": "image_000296",
            "change": 0.010303497314453125
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": 6.210630805252992,
      "direction_matches_discovery": false,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000006": 0.015074193477630615,
        "image_000043": 0.011645913124084473,
        "image_000045": -0.016869187355041504,
        "image_000078": -0.09430307149887085,
        "image_000087": 0.11104536056518555,
        "image_000089": 0.028190970420837402,
        "image_000156": -0.009206652641296387,
        "image_000159": -0.048900306224823,
        "image_000170": -0.006513357162475586,
        "image_000184": 0.056629300117492676,
        "image_000190": 0.027664661407470703,
        "image_000221": 0.02744436264038086,
        "image_000222": -0.0014181137084960938,
        "image_000244": 0.0010745525360107422,
        "image_000296": 0.010303497314453125
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000087",
        "largest_signed_increase": 0.11104536056518555,
        "fraction_of_signed_total_increase": 0.9926984896642307
      },
      "metrics_sha256": {
        "stock_depth_output": "8d1422cb16c4777a9d6a547c5fb0901dcc00041b32a2409d9346b029ba59b10e",
        "depth_001": "f872eb93b354553d47613046927340f9fceeb5631754fb30dc391c024c272e7d",
        "separate_all_001": "005ef9c554b10a1d11e9b5398c671032ec914dc84596466c26f697922b039ba0",
        "shape_frozen_001": "617047bf35d0d8f18aa0cecdef92b4543ee3732527075db9539f4344f762922e"
      }
    },
    {
      "capture": "t04",
      "training_seed": 42,
      "protocol": "heldout",
      "phase": "fixed_contrast_replication",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_t04_seed42_heldout_routing_confirmation_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 13.813251368204753,
          "ssim": 0.4435929795106252,
          "lpips": 0.6520908296108245,
          "dreamsim": 0.42439071337382,
          "dreamsim_std": 0.2307304871520794,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 13.836843045552571,
          "ssim": 0.4374746561050415,
          "lpips": 0.640287333726883,
          "dreamsim": 0.3905814369519552,
          "dreamsim_std": 0.21321069768042433,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 14.008855819702148,
          "ssim": 0.4519432634115219,
          "lpips": 0.6499564290046692,
          "dreamsim": 0.3946584741274516,
          "dreamsim_std": 0.2203132355137477,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 14.106082089742024,
          "ssim": 0.4506776541471481,
          "lpips": 0.6422609388828278,
          "dreamsim": 0.41342987219492594,
          "dreamsim_std": 0.23468902030001107,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": true,
            "fraction_not_worse": 0.6666666666666666,
            "large_regressions": [
              {
                "image": "image_000087",
                "change": 0.07386302947998047
              },
              {
                "image": "image_000156",
                "change": 0.015351057052612305
              },
              {
                "image": "image_000190",
                "change": 0.2289525866508484
              },
              {
                "image": "image_000296",
                "change": 0.016954481601715088
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000190",
                "change": 0.3075932264328003
              },
              {
                "image": "image_000296",
                "change": 0.005146026611328125
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000043",
                "change": 0.026424288749694824
              },
              {
                "image": "image_000078",
                "change": 0.03669208288192749
              },
              {
                "image": "image_000087",
                "change": 0.0913739800453186
              },
              {
                "image": "image_000156",
                "change": 0.04278421401977539
              },
              {
                "image": "image_000190",
                "change": 0.4466446042060852
              },
              {
                "image": "image_000296",
                "change": 0.01592189073562622
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.5333333333333333,
            "large_regressions": [
              {
                "image": "image_000043",
                "change": 0.02794170379638672
              },
              {
                "image": "image_000078",
                "change": 0.04331845045089722
              },
              {
                "image": "image_000087",
                "change": 0.08399605751037598
              },
              {
                "image": "image_000156",
                "change": 0.04799544811248779
              },
              {
                "image": "image_000190",
                "change": 0.4457905888557434
              },
              {
                "image": "image_000296",
                "change": 0.024329721927642822
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000006",
                "change": 0.04362773895263672
              },
              {
                "image": "image_000156",
                "change": 0.04210805892944336
              },
              {
                "image": "image_000221",
                "change": 0.07666659355163574
              },
              {
                "image": "image_000244",
                "change": 0.05237412452697754
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.4666666666666667,
            "large_regressions": [
              {
                "image": "image_000043",
                "change": 0.16494590044021606
              },
              {
                "image": "image_000078",
                "change": 0.02578681707382202
              },
              {
                "image": "image_000089",
                "change": 0.1671130657196045
              },
              {
                "image": "image_000156",
                "change": 0.02174663543701172
              },
              {
                "image": "image_000221",
                "change": 0.17661410570144653
              },
              {
                "image": "image_000244",
                "change": 0.0579911470413208
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4666666666666667,
            "large_regressions": [
              {
                "image": "image_000006",
                "change": 0.06540489196777344
              },
              {
                "image": "image_000043",
                "change": 0.18683791160583496
              },
              {
                "image": "image_000078",
                "change": 0.045979321002960205
              },
              {
                "image": "image_000089",
                "change": 0.08831000328063965
              },
              {
                "image": "image_000156",
                "change": 0.06954121589660645
              },
              {
                "image": "image_000190",
                "change": 0.12607043981552124
              },
              {
                "image": "image_000221",
                "change": 0.1290103793144226
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000006",
                "change": 0.07239317893981934
              },
              {
                "image": "image_000043",
                "change": 0.18835532665252686
              },
              {
                "image": "image_000078",
                "change": 0.05260568857192993
              },
              {
                "image": "image_000089",
                "change": 0.08254849910736084
              },
              {
                "image": "image_000156",
                "change": 0.07475244998931885
              },
              {
                "image": "image_000190",
                "change": 0.12521642446517944
              },
              {
                "image": "image_000221",
                "change": 0.13060706853866577
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": false,
        "fraction_not_worse": 0.3333333333333333,
        "large_regressions": [
          {
            "image": "image_000006",
            "change": 0.08354520797729492
          },
          {
            "image": "image_000043",
            "change": 0.16041362285614014
          },
          {
            "image": "image_000045",
            "change": 0.04356718063354492
          },
          {
            "image": "image_000089",
            "change": 0.2506856322288513
          },
          {
            "image": "image_000156",
            "change": 0.026757001876831055
          },
          {
            "image": "image_000159",
            "change": 0.020586848258972168
          },
          {
            "image": "image_000221",
            "change": 0.1862046718597412
          },
          {
            "image": "image_000244",
            "change": 0.05690193176269531
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": 4.75636513544424,
      "direction_matches_discovery": true,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000006": 0.08354520797729492,
        "image_000043": 0.16041362285614014,
        "image_000045": 0.04356718063354492,
        "image_000078": 0.009287238121032715,
        "image_000087": -0.2102261781692505,
        "image_000089": 0.2506856322288513,
        "image_000156": 0.026757001876831055,
        "image_000159": 0.020586848258972168,
        "image_000170": 0.005668520927429199,
        "image_000184": -0.0009504556655883789,
        "image_000190": -0.32057416439056396,
        "image_000221": 0.1862046718597412,
        "image_000222": -0.003443479537963867,
        "image_000244": 0.05690193176269531,
        "image_000296": -0.02685260772705078
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000089",
        "largest_signed_increase": 0.2506856322288513,
        "fraction_of_signed_total_increase": 0.8903106429180329
      },
      "metrics_sha256": {
        "stock_depth_output": "0cc1d871a90a4a942a5c4f0a735e9d50398d3f50b5a77fd953ee92764e993e5f",
        "depth_001": "213c5345c65e8d8f60ef7da10b4c12942e3ae2f4d1ea9e13715fbc6b30d5fa82",
        "separate_all_001": "47319e360fd22fa1551898a8588d1a3aa1741c994ffd243926cda3b36d9f49ac",
        "shape_frozen_001": "b35eb52b1f0f614772ddc5e16e49d3d5cd79092205c6db3cdf34ef7b34765383"
      }
    },
    {
      "capture": "t02",
      "training_seed": 43,
      "protocol": "reconstruction",
      "phase": "fixed_contrast_replication",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_t02_seed43_reconstruction_routing_confirmation_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 24.091735458374025,
          "ssim": 0.7305517315864563,
          "lpips": 0.3183522492647171,
          "dreamsim": 0.048525333404541016,
          "dreamsim_std": 0.033713496708898893,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 23.413396453857423,
          "ssim": 0.7090039491653443,
          "lpips": 0.35486301481723787,
          "dreamsim": 0.0774872899055481,
          "dreamsim_std": 0.062011311793275216,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 22.440822219848634,
          "ssim": 0.6836273670196533,
          "lpips": 0.40963873267173767,
          "dreamsim": 0.15162475109100343,
          "dreamsim_std": 0.1810711858016952,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 22.87486114501953,
          "ssim": 0.6960301160812378,
          "lpips": 0.3863340139389038,
          "dreamsim": 0.14509457349777222,
          "dreamsim_std": 0.1930887021392645,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.061881184577941895
              },
              {
                "image": "image_000061",
                "change": 0.4580012559890747
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.2,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.0024846792221069336
              },
              {
                "image": "image_000055",
                "change": 0.04845815896987915
              },
              {
                "image": "image_000061",
                "change": 0.3290024995803833
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.003443002700805664
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.004720866680145264
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000050",
                "change": 0.0071887969970703125
              },
              {
                "image": "image_000055",
                "change": 0.00810539722442627
              },
              {
                "image": "image_000061",
                "change": 0.47398483753204346
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.6,
            "large_regressions": [
              {
                "image": "image_000061",
                "change": 0.34498608112335205
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": true,
            "fraction_not_worse": 1.0,
            "large_regressions": [],
            "pass_gate": true
          },
          "stronger_native": {
            "mean_improved": true,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.001197516918182373
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": true,
        "fraction_not_worse": 0.6,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.010598063468933105
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": -4.306801855398845,
      "direction_matches_discovery": true,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000020": -0.0035233497619628906,
        "image_000050": 0.010598063468933105,
        "image_000055": -0.053775787353515625,
        "image_000061": 0.01598358154296875,
        "image_000076": -0.0019333958625793457
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000061",
        "largest_signed_increase": 0.01598358154296875,
        "fraction_of_signed_total_increase": null
      },
      "metrics_sha256": {
        "stock_depth_output": "644cdcac49ed722cdfb7f5b78b0302f47e0189548fc512e9d167bdfdc7bbeaec",
        "depth_001": "d789bca8d0350f7e106b8815df57272455953b2bafe4b8d52579c5a3828b3ea5",
        "separate_all_001": "c1b43b592eb80048181f12c1a8957bb2ba1cd1604b6213959e2ac96161528a0d",
        "shape_frozen_001": "45093905ba43b56746fa6aabb3c7cdc33a1808e4b67b9c2457c5eb5114fb0432"
      }
    },
    {
      "capture": "t02",
      "training_seed": 43,
      "protocol": "heldout",
      "phase": "fixed_contrast_replication",
      "run": "local_artifacts/fsgr_research/20261027_wriva_depth_t02_seed43_heldout_routing_confirmation_v1",
      "status": "complete",
      "metrics": {
        "stock_depth_output": {
          "psnr": 15.355645370483398,
          "ssim": 0.36738661527633665,
          "lpips": 0.5330617427825928,
          "dreamsim": 0.26772183179855347,
          "dreamsim_std": 0.0858583879846404,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "depth_001": {
          "psnr": 14.951276206970215,
          "ssim": 0.36219590306282046,
          "lpips": 0.5419039249420166,
          "dreamsim": 0.28189083337783816,
          "dreamsim_std": 0.08846540136210888,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "separate_all_001": {
          "psnr": 14.122728729248047,
          "ssim": 0.3679762244224548,
          "lpips": 0.5735082745552063,
          "dreamsim": 0.3617703437805176,
          "dreamsim_std": 0.2058514020616484,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "shape_frozen_001": {
          "psnr": 14.840217781066894,
          "ssim": 0.3630718529224396,
          "lpips": 0.5543965101242065,
          "dreamsim": 0.33206886053085327,
          "dreamsim_std": 0.15509683781800943,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "separate_all_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.4232613444328308
              },
              {
                "image": "image_000061",
                "change": 0.05675399303436279
              },
              {
                "image": "image_000076",
                "change": 0.034686923027038574
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.4719758629798889
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.01843959093093872
              },
              {
                "image": "image_000055",
                "change": 0.2818906307220459
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000020",
                "change": 0.018231868743896484
              },
              {
                "image": "image_000055",
                "change": 0.27903056144714355
              },
              {
                "image": "image_000061",
                "change": 0.024016499519348145
              }
            ],
            "pass_gate": false
          }
        },
        "shape_frozen_001": {
          "stock_depth_output": {
            "mean_improved": false,
            "fraction_not_worse": 0.2,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.2688053250312805
              },
              {
                "image": "image_000061",
                "change": 0.0328829288482666
              },
              {
                "image": "image_000076",
                "change": 0.04406100511550903
              }
            ],
            "pass_gate": false
          },
          "depth_001": {
            "mean_improved": false,
            "fraction_not_worse": 0.8,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.3175198435783386
              }
            ],
            "pass_gate": false
          },
          "original_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.1274346113204956
              }
            ],
            "pass_gate": false
          },
          "stronger_native": {
            "mean_improved": false,
            "fraction_not_worse": 0.4,
            "large_regressions": [
              {
                "image": "image_000055",
                "change": 0.12457454204559326
              }
            ],
            "pass_gate": false
          }
        }
      },
      "shape_vs_separate_all": {
        "mean_improved": true,
        "fraction_not_worse": 0.6,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.0382465124130249
          }
        ],
        "pass_gate": false
      },
      "shape_vs_separate_all_percent": -8.2100381527359,
      "direction_matches_discovery": false,
      "shape_passes_all_per_view_gates": false,
      "per_view_signed_change_shape_minus_separate": {
        "image_000020": -0.01780092716217041,
        "image_000050": 0.0382465124130249,
        "image_000055": -0.1544560194015503,
        "image_000061": -0.02387106418609619,
        "image_000076": 0.009374082088470459
      },
      "penalty_concentration": {
        "largest_worsening_view": "image_000050",
        "largest_signed_increase": 0.0382465124130249,
        "fraction_of_signed_total_increase": null
      },
      "metrics_sha256": {
        "stock_depth_output": "0647000e3bbed965f0c7298a3ac25761a94080f4d0684489216d84663e2d4d78",
        "depth_001": "bae46f7b807208dc461fbf81e78880a6d7e5fcd22fe8e92394b756803db1d884",
        "separate_all_001": "71d258ffcf100df0628b5264f16e310ead0f18104a9f6d1f26af4d9b7ad5d6cd",
        "shape_frozen_001": "95182662e6f3be992faf8c1710d08ceb597a4b2105c16285652e4c1c3adf291d"
      }
    }
  ],
  "positive_method_claim": false,
  "scope": "Fixed quantile targets and depth weight0.001. Validation only. Diagnostic gradient-routing contrast, not a promoted universal method. Two captures of one campus.",
  "direction_matches_discovery_in_all_cases": false
}
```
