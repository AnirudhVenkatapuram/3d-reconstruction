# Locked geometric-prior diagnostic replication

Validation only. Two captures of the same campus; true initial seeds42/43 for t02 and seed42 for t04. Diagnostic replication despite failed discovery per-view gates.

| Capture | Initial seed | Protocol | Original native30k | Stronger native33k | Native depth output30k | Depth prior30k | Change vs stronger native | All per-view gates |
|---|---:|---|---:|---:|---:|---:|---:|---|
| t02 | 42 | reconstruction | 0.05149367 | 0.05057447 | 0.04876513 | 0.04503924 | -10.94% | fail |
| t02 | 42 | heldout | 0.30013642 | 0.29797794 | 0.33168845 | 0.27532324 | -7.60% | fail |
| t04 | 42 | reconstruction | 0.12756031 | 0.12152096 | 0.10227954 | 0.10482287 | -13.74% | fail |
| t04 | 42 | heldout | 0.39531207 | 0.39257670 | 0.42439071 | 0.39058144 | -0.51% | fail |
| t02 | 43 | reconstruction | 0.21620946 | 0.21457660 | 0.04852533 | 0.07748729 | -63.89% | fail |
| t02 | 43 | heldout | 0.31215818 | 0.31166401 | 0.26772183 | 0.28189083 | -9.55% | fail |

Status: complete_locked_diagnostic_replication

Depth weight0.001 and quantile confidence mask were frozen after the complete t02seed42 sweep. No reporting-test result selected this setting. Reconstruction validation overlaps training by design; held-out validation is excluded from both student and teacher.

Mean improvements and per-view preservation are separate findings. A mean improvement does not erase a failed per-view gate. Fixed seeds do not imply deterministic rasterizer trajectories. Gaussian counts vary under native density control, so this is not a fixed-capacity or efficiency claim.

```json
{
  "status": "complete_locked_diagnostic_replication",
  "cases": [
    {
      "capture": "t02",
      "training_seed": 42,
      "protocol": "reconstruction",
      "phase": "discovery",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_reconstruction_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 24.380745315551756,
          "ssim": 0.7295945525169373,
          "lpips": 0.32355316281318663,
          "dreamsim": 0.05149366855621338,
          "dreamsim_std": 0.03975196456022468,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 24.650387954711913,
          "ssim": 0.7351519465446472,
          "lpips": 0.31908809542655947,
          "dreamsim": 0.05057446956634522,
          "dreamsim_std": 0.040368293734315816,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 23.97989730834961,
          "ssim": 0.730156409740448,
          "lpips": 0.3196432739496231,
          "dreamsim": 0.048765134811401364,
          "dreamsim_std": 0.0272835161330298,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 24.322786712646483,
          "ssim": 0.7458681702613831,
          "lpips": 0.29523637890815735,
          "dreamsim": 0.045039236545562744,
          "dreamsim_std": 0.04016305529739294,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [],
          "pass_gate": true
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [
            {
              "image": "image_000050",
              "change": 0.02154940366744995
            },
            {
              "image": "image_000055",
              "change": 0.00532221794128418
            }
          ],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": true,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -10.944717894710054,
      "metrics_sha256": {
        "original_native": "79e561482d0f31835c886386191b33bfa114271d98b1414ab4361461b76f677a",
        "stronger_native": "4995f7f101dac52f3aae90eba4bb3bf32183df08c885e980dc49330cedd5836b",
        "native_depth_output": "dfbb2f22eec4a42095fe65fd639c2a83528b7dfc16c66e02626c4a37f661e048",
        "candidate": "2ecf09abe46823d13fee2e699ad58689e4abe8f03f4377131b1c11318c5f4733"
      },
      "validation_view_sha256": {
        "image_000020": "57a90c62a1b0bb65e157bd14444d83f3d8056673b4fcc350316cd261b874d642",
        "image_000050": "6aaed610b60e029b3e0f45fa89e40bb70d49ad29e65ba3684264cfe2b3732cda",
        "image_000055": "188ebbf2b8cd52db36309cb0042e27a5e417acf6d8664499298b9d5a02489943",
        "image_000061": "6868dae7303a4ebbdce5e95cc3e89194a06e971d4bbbca7b0d2a82e811c5d962",
        "image_000076": "1f38e85557ccdeeb12598a711c8ce377d845b9b07e57aeb5fbd3fc3f1ccd97be"
      }
    },
    {
      "capture": "t02",
      "training_seed": 42,
      "protocol": "heldout",
      "phase": "discovery",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_heldout_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 15.005369949340821,
          "ssim": 0.3629526078701019,
          "lpips": 0.5563241064548492,
          "dreamsim": 0.3001364231109619,
          "dreamsim_std": 0.09801638729145261,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 15.005650901794434,
          "ssim": 0.36171374320983884,
          "lpips": 0.5556116819381713,
          "dreamsim": 0.2979779362678528,
          "dreamsim_std": 0.09820483620383591,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 14.397096824645995,
          "ssim": 0.36121706366539,
          "lpips": 0.5503689885139466,
          "dreamsim": 0.33168845176696776,
          "dreamsim_std": 0.12177676684424298,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 15.145113945007324,
          "ssim": 0.3677140176296234,
          "lpips": 0.5384908735752105,
          "dreamsim": 0.27532323598861697,
          "dreamsim_std": 0.07676277250615468,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [
            {
              "image": "image_000076",
              "change": 0.03200864791870117
            }
          ],
          "pass_gate": false
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [
            {
              "image": "image_000076",
              "change": 0.03153681755065918
            }
          ],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": true,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -7.60281132320867,
      "metrics_sha256": {
        "original_native": "88a2085237f0b7ed7783e700b63f4b6e41714e30feebfd9f0582d289f4e0d02b",
        "stronger_native": "88f473690b3edd7df30011a6f8c4a3a889eaa6fc41a2f5fa3f400919d81f6a64",
        "native_depth_output": "5bd01864a3dba2f99cb73fb03e32e900e079896ca281244417f15433e666f0e3",
        "candidate": "a9f338cbc3582eba023c9c16e0ab6078a8c48a58520214ae61403440509f41ea"
      },
      "validation_view_sha256": {
        "image_000020": "57a90c62a1b0bb65e157bd14444d83f3d8056673b4fcc350316cd261b874d642",
        "image_000050": "6aaed610b60e029b3e0f45fa89e40bb70d49ad29e65ba3684264cfe2b3732cda",
        "image_000055": "188ebbf2b8cd52db36309cb0042e27a5e417acf6d8664499298b9d5a02489943",
        "image_000061": "6868dae7303a4ebbdce5e95cc3e89194a06e971d4bbbca7b0d2a82e811c5d962",
        "image_000076": "1f38e85557ccdeeb12598a711c8ce377d845b9b07e57aeb5fbd3fc3f1ccd97be"
      }
    },
    {
      "capture": "t04",
      "training_seed": 42,
      "protocol": "reconstruction",
      "phase": "locked_diagnostic_replication",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_t04_seed42_reconstruction_confirmation_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 22.246050516764324,
          "ssim": 0.6850234905878703,
          "lpips": 0.4416005045175552,
          "dreamsim": 0.1275603135426839,
          "dreamsim_std": 0.10102197849580752,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 22.63503443400065,
          "ssim": 0.6915195405483245,
          "lpips": 0.43342744211355844,
          "dreamsim": 0.12152095635732015,
          "dreamsim_std": 0.09803136201568513,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 23.059210586547852,
          "ssim": 0.6924110233783722,
          "lpips": 0.4272323101758957,
          "dreamsim": 0.10227953990300497,
          "dreamsim_std": 0.06130840420962944,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 22.838115564982097,
          "ssim": 0.6910664816697438,
          "lpips": 0.4318624347448349,
          "dreamsim": 0.1048228661219279,
          "dreamsim_std": 0.05707038286149199,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [
            {
              "image": "image_000043",
              "change": 0.013110160827636719
            },
            {
              "image": "image_000156",
              "change": 0.011732935905456543
            },
            {
              "image": "image_000159",
              "change": 0.05916982889175415
            },
            {
              "image": "image_000190",
              "change": 0.02214372158050537
            },
            {
              "image": "image_000221",
              "change": 0.0217437744140625
            },
            {
              "image": "image_000244",
              "change": 0.020655393600463867
            }
          ],
          "pass_gate": false
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4666666666666667,
          "large_regressions": [
            {
              "image": "image_000006",
              "change": 0.006252408027648926
            },
            {
              "image": "image_000043",
              "change": 0.01626765727996826
            },
            {
              "image": "image_000156",
              "change": 0.01555866003036499
            },
            {
              "image": "image_000159",
              "change": 0.06450480222702026
            },
            {
              "image": "image_000190",
              "change": 0.027796030044555664
            },
            {
              "image": "image_000221",
              "change": 0.027611136436462402
            },
            {
              "image": "image_000244",
              "change": 0.019356191158294678
            },
            {
              "image": "image_000296",
              "change": 0.005001962184906006
            }
          ],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": false,
          "fraction_not_worse": 0.4666666666666667,
          "large_regressions": [
            {
              "image": "image_000043",
              "change": 0.022988498210906982
            },
            {
              "image": "image_000078",
              "change": 0.0403972864151001
            },
            {
              "image": "image_000156",
              "change": 0.006979525089263916
            },
            {
              "image": "image_000159",
              "change": 0.08223128318786621
            },
            {
              "image": "image_000170",
              "change": 0.031218886375427246
            },
            {
              "image": "image_000184",
              "change": 0.02178800106048584
            },
            {
              "image": "image_000222",
              "change": 0.004031002521514893
            },
            {
              "image": "image_000296",
              "change": 0.005619227886199951
            }
          ],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": false,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -13.740914107269852,
      "metrics_sha256": {
        "original_native": "7c1326d579e48be1e2d5b19fcbc8ed1b290138e145fd4482b6df42c461d8bd8b",
        "stronger_native": "c1a39085210584999f2d1db8fb02af3923633ecdbfa3050a32cfc71353b92148",
        "native_depth_output": "8d1422cb16c4777a9d6a547c5fb0901dcc00041b32a2409d9346b029ba59b10e",
        "candidate": "f872eb93b354553d47613046927340f9fceeb5631754fb30dc391c024c272e7d"
      },
      "validation_view_sha256": {
        "image_000006": "41468d6d315bac93cb7ce61ac96b727e633467eda53271c3e4b33a95fc370aae",
        "image_000043": "e37632767dbeee523bcc86c37c099b350307fb60de3d6e8db3a690fac5459038",
        "image_000045": "1eea1900db1cb2a460eadd47f50275d03348cd98e3a785d0d12d4c5e9891b31d",
        "image_000078": "c148aa62bdd7d46bcff6bd8935c76f8437c4e0c620e2e8cbdfe7c31e6d213220",
        "image_000087": "85bd6c3abd7022f073a2ca964c28e8cb6599b5ce281f4065042584f75d5f66d2",
        "image_000089": "1b9ef01451a136a0435c8a170b9ec72d25a097e1efeb4b44f8cf891389c8c08a",
        "image_000156": "1ce87651c846c26fda3b7110720e4dacac0c5110ca86665e9bd8fdfb51511b68",
        "image_000159": "47fcc5221a9f6e83f9a4a747d43178190d2dec9e487d367d4d3aff9c799d2206",
        "image_000170": "235f303e52f44069a9a1980b1acac862ae2f80eef9b8d24f2b25cf078a5484f1",
        "image_000184": "f5effe73afaea8435671aa38b51a49b353a9ec506765a218709836c111116c4b",
        "image_000190": "767d54e85d89148e762306a17ab4d74d354123b7784fed2de90fafdc72d342be",
        "image_000221": "8b11a24714ced35a567ca3f9851e69384d8e92c9be3310f280c5c8a476e08c5d",
        "image_000222": "76140c4f45b2a10ed0780b87351e9144645e9a3fb5d308ff07e15c181114b7b8",
        "image_000244": "e6a71d5274653618dd81097a7d6e6590df8305b2f17a61af38ec48ae73d6c4c3",
        "image_000296": "6627a39fdae50e4844d41a73731401f8aeee22d5505de31bd78ab243b93b7938"
      }
    },
    {
      "capture": "t04",
      "training_seed": 42,
      "protocol": "heldout",
      "phase": "locked_diagnostic_replication",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_t04_seed42_heldout_confirmation_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 14.10068302154541,
          "ssim": 0.4499382774035136,
          "lpips": 0.6375016192595164,
          "dreamsim": 0.3953120748202006,
          "dreamsim_std": 0.23244484654191808,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 14.117814000447591,
          "ssim": 0.4501911650101344,
          "lpips": 0.6351167023181915,
          "dreamsim": 0.3925767024358114,
          "dreamsim_std": 0.23421450302700864,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 13.813251368204753,
          "ssim": 0.4435929795106252,
          "lpips": 0.6520908296108245,
          "dreamsim": 0.42439071337382,
          "dreamsim_std": 0.2307304871520794,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 13.836843045552571,
          "ssim": 0.4374746561050415,
          "lpips": 0.640287333726883,
          "dreamsim": 0.3905814369519552,
          "dreamsim_std": 0.21321069768042433,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4666666666666667,
          "large_regressions": [
            {
              "image": "image_000006",
              "change": 0.04072296619415283
            },
            {
              "image": "image_000043",
              "change": 0.021892011165618896
            },
            {
              "image": "image_000078",
              "change": 0.020192503929138184
            },
            {
              "image": "image_000087",
              "change": 0.07312017679214478
            },
            {
              "image": "image_000156",
              "change": 0.04779458045959473
            },
            {
              "image": "image_000190",
              "change": 0.1390513777732849
            },
            {
              "image": "image_000222",
              "change": 0.004647433757781982
            },
            {
              "image": "image_000296",
              "change": 0.010775864124298096
            }
          ],
          "pass_gate": false
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [
            {
              "image": "image_000006",
              "change": 0.04771125316619873
            },
            {
              "image": "image_000043",
              "change": 0.02340942621231079
            },
            {
              "image": "image_000078",
              "change": 0.02681887149810791
            },
            {
              "image": "image_000087",
              "change": 0.06574225425720215
            },
            {
              "image": "image_000156",
              "change": 0.05300581455230713
            },
            {
              "image": "image_000190",
              "change": 0.13819736242294312
            },
            {
              "image": "image_000222",
              "change": 0.007456660270690918
            },
            {
              "image": "image_000296",
              "change": 0.019183695316314697
            }
          ],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": true,
          "fraction_not_worse": 0.5333333333333333,
          "large_regressions": [
            {
              "image": "image_000087",
              "change": 0.05560922622680664
            },
            {
              "image": "image_000156",
              "change": 0.02036142349243164
            },
            {
              "image": "image_000159",
              "change": 0.012274980545043945
            },
            {
              "image": "image_000170",
              "change": 0.05163836479187012
            },
            {
              "image": "image_000222",
              "change": 0.025171756744384766
            },
            {
              "image": "image_000296",
              "change": 0.011808454990386963
            }
          ],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": true,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -0.5082485719290597,
      "metrics_sha256": {
        "original_native": "bd14bc5ada34acedbdeebb5735f7ef79708e70ea4fcee83b140edadda9d944ae",
        "stronger_native": "8598607b2a821344465e396b3e08c0f7203685bd26f8407cc86a7116b2b82f89",
        "native_depth_output": "0cc1d871a90a4a942a5c4f0a735e9d50398d3f50b5a77fd953ee92764e993e5f",
        "candidate": "213c5345c65e8d8f60ef7da10b4c12942e3ae2f4d1ea9e13715fbc6b30d5fa82"
      },
      "validation_view_sha256": {
        "image_000006": "41468d6d315bac93cb7ce61ac96b727e633467eda53271c3e4b33a95fc370aae",
        "image_000043": "e37632767dbeee523bcc86c37c099b350307fb60de3d6e8db3a690fac5459038",
        "image_000045": "1eea1900db1cb2a460eadd47f50275d03348cd98e3a785d0d12d4c5e9891b31d",
        "image_000078": "c148aa62bdd7d46bcff6bd8935c76f8437c4e0c620e2e8cbdfe7c31e6d213220",
        "image_000087": "85bd6c3abd7022f073a2ca964c28e8cb6599b5ce281f4065042584f75d5f66d2",
        "image_000089": "1b9ef01451a136a0435c8a170b9ec72d25a097e1efeb4b44f8cf891389c8c08a",
        "image_000156": "1ce87651c846c26fda3b7110720e4dacac0c5110ca86665e9bd8fdfb51511b68",
        "image_000159": "47fcc5221a9f6e83f9a4a747d43178190d2dec9e487d367d4d3aff9c799d2206",
        "image_000170": "235f303e52f44069a9a1980b1acac862ae2f80eef9b8d24f2b25cf078a5484f1",
        "image_000184": "f5effe73afaea8435671aa38b51a49b353a9ec506765a218709836c111116c4b",
        "image_000190": "767d54e85d89148e762306a17ab4d74d354123b7784fed2de90fafdc72d342be",
        "image_000221": "8b11a24714ced35a567ca3f9851e69384d8e92c9be3310f280c5c8a476e08c5d",
        "image_000222": "76140c4f45b2a10ed0780b87351e9144645e9a3fb5d308ff07e15c181114b7b8",
        "image_000244": "e6a71d5274653618dd81097a7d6e6590df8305b2f17a61af38ec48ae73d6c4c3",
        "image_000296": "6627a39fdae50e4844d41a73731401f8aeee22d5505de31bd78ab243b93b7938"
      }
    },
    {
      "capture": "t02",
      "training_seed": 43,
      "protocol": "reconstruction",
      "phase": "locked_diagnostic_replication",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_t02_seed43_reconstruction_confirmation_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 21.369407653808594,
          "ssim": 0.6666154503822327,
          "lpips": 0.43916159868240356,
          "dreamsim": 0.21620945930480956,
          "dreamsim_std": 0.24267138164804242,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 21.30295600891113,
          "ssim": 0.6688714385032654,
          "lpips": 0.44261597394943236,
          "dreamsim": 0.2145766019821167,
          "dreamsim_std": 0.22873400324772694,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 24.091735458374025,
          "ssim": 0.7305517315864563,
          "lpips": 0.3183522492647171,
          "dreamsim": 0.048525333404541016,
          "dreamsim_std": 0.033713496708898893,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 23.413396453857423,
          "ssim": 0.7090039491653443,
          "lpips": 0.35486301481723787,
          "dreamsim": 0.0774872899055481,
          "dreamsim_std": 0.062011311793275216,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.8,
          "large_regressions": [],
          "pass_gate": true
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.6,
          "large_regressions": [
            {
              "image": "image_000020",
              "change": 0.00223618745803833
            }
          ],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": false,
          "fraction_not_worse": 0.2,
          "large_regressions": [
            {
              "image": "image_000050",
              "change": 0.00701451301574707
            },
            {
              "image": "image_000055",
              "change": 0.013423025608062744
            },
            {
              "image": "image_000061",
              "change": 0.1289987564086914
            }
          ],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": false,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -63.88828549349195,
      "metrics_sha256": {
        "original_native": "e20339f2879343762d57d408e767cfeda30d3b38c38bc283505c581165d522ec",
        "stronger_native": "6e20eb72db6e13753b3280c99ae82a92eecc5c414979fbaa4ea04557312f259b",
        "native_depth_output": "644cdcac49ed722cdfb7f5b78b0302f47e0189548fc512e9d167bdfdc7bbeaec",
        "candidate": "d789bca8d0350f7e106b8815df57272455953b2bafe4b8d52579c5a3828b3ea5"
      },
      "validation_view_sha256": {
        "image_000020": "57a90c62a1b0bb65e157bd14444d83f3d8056673b4fcc350316cd261b874d642",
        "image_000050": "6aaed610b60e029b3e0f45fa89e40bb70d49ad29e65ba3684264cfe2b3732cda",
        "image_000055": "188ebbf2b8cd52db36309cb0042e27a5e417acf6d8664499298b9d5a02489943",
        "image_000061": "6868dae7303a4ebbdce5e95cc3e89194a06e971d4bbbca7b0d2a82e811c5d962",
        "image_000076": "1f38e85557ccdeeb12598a711c8ce377d845b9b07e57aeb5fbd3fc3f1ccd97be"
      }
    },
    {
      "capture": "t02",
      "training_seed": 43,
      "protocol": "heldout",
      "phase": "locked_diagnostic_replication",
      "run": "/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_depth_t02_seed43_heldout_confirmation_v1",
      "status": "complete",
      "metrics": {
        "original_native": {
          "psnr": 14.820721626281738,
          "ssim": 0.35698300004005434,
          "lpips": 0.546691071987152,
          "dreamsim": 0.3121581792831421,
          "dreamsim_std": 0.12143540676440424,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "stronger_native": {
          "psnr": 14.81152515411377,
          "ssim": 0.35719541907310487,
          "lpips": 0.5457517385482789,
          "dreamsim": 0.3116640090942383,
          "dreamsim_std": 0.12169838646927929,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "native_depth_output": {
          "psnr": 15.355645370483398,
          "ssim": 0.36738661527633665,
          "lpips": 0.5330617427825928,
          "dreamsim": 0.26772183179855347,
          "dreamsim_std": 0.0858583879846404,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        },
        "candidate": {
          "psnr": 14.951276206970215,
          "ssim": 0.36219590306282046,
          "lpips": 0.5419039249420166,
          "dreamsim": 0.28189083337783816,
          "dreamsim_std": 0.08846540136210888,
          "dreamsim_type": "open_clip_vitb32",
          "dreamsim_version": "0.2.1"
        }
      },
      "comparisons": {
        "original_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [
            {
              "image": "image_000020",
              "change": 0.020840883255004883
            },
            {
              "image": "image_000061",
              "change": 0.02182871103286743
            },
            {
              "image": "image_000076",
              "change": 0.01716369390487671
            }
          ],
          "pass_gate": false
        },
        "stronger_native": {
          "mean_improved": true,
          "fraction_not_worse": 0.4,
          "large_regressions": [
            {
              "image": "image_000020",
              "change": 0.020633161067962646
            },
            {
              "image": "image_000061",
              "change": 0.029021799564361572
            },
            {
              "image": "image_000076",
              "change": 0.016692519187927246
            }
          ],
          "pass_gate": false
        },
        "native_depth_output": {
          "mean_improved": false,
          "fraction_not_worse": 0.4,
          "large_regressions": [
            {
              "image": "image_000061",
              "change": 0.06175929307937622
            },
            {
              "image": "image_000076",
              "change": 0.061003804206848145
            }
          ],
          "pass_gate": false
        }
      },
      "mean_improves_all_references": false,
      "all_per_view_gates_passed": false,
      "relative_change_vs_stronger_native_percent": -9.552972062102171,
      "metrics_sha256": {
        "original_native": "8e3d5ead08a51c4221a9cb0c1574971ba35ed8bc260028a420a6f4acfc2334d3",
        "stronger_native": "3fa7e895b81ad0c19c106d4c6d00a16dd346efe74bc594968a89090491e16ca9",
        "native_depth_output": "0647000e3bbed965f0c7298a3ac25761a94080f4d0684489216d84663e2d4d78",
        "candidate": "bae46f7b807208dc461fbf81e78880a6d7e5fcd22fe8e92394b756803db1d884"
      },
      "validation_view_sha256": {
        "image_000020": "57a90c62a1b0bb65e157bd14444d83f3d8056673b4fcc350316cd261b874d642",
        "image_000050": "6aaed610b60e029b3e0f45fa89e40bb70d49ad29e65ba3684264cfe2b3732cda",
        "image_000055": "188ebbf2b8cd52db36309cb0042e27a5e417acf6d8664499298b9d5a02489943",
        "image_000061": "6868dae7303a4ebbdce5e95cc3e89194a06e971d4bbbca7b0d2a82e811c5d962",
        "image_000076": "1f38e85557ccdeeb12598a711c8ce377d845b9b07e57aeb5fbd3fc3f1ccd97be"
      }
    }
  ],
  "positive_method_claim": false,
  "discovery_per_view_gate_passed": false,
  "decision_sha256": "a6e54996a020dc3348afc4e0395ff75f9571b948ff2a3ea6b34655b35a460195",
  "scope": "Validation only. Two captures of the same campus; true initial seeds42/43 for t02 and seed42 for t04. Diagnostic replication despite failed discovery per-view gates.",
  "mean_improves_all_references_in_all_cases": false,
  "all_per_view_gates_passed": false
}
```
