# Rendering-channel numerical probe

Read-only t02 WRIVA seed42 native checkpoint; three canonical validation cameras; no optimizer updates and all parameter hashes unchanged.

RGB and RGB+ED forward RGB values matched exactly on all probed views. Repeated RGB backwards and RGB+ED backwards have small nonzero floating-point gradient differences. This single-step probe does not establish deterministic 30k training or prove that the rendering channel caused final scene-quality differences. Retain the matched native depth-output control and fresh initial-seed checks.

```json
{
  "checkpoint": "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/recovery/20261027_splat_ninja_v1/training/t02_100_reconstruction_wriva_splatfacto_seed42/training/paper1_v2_wriva_reconstruction_s42/splatfacto/fixed/nerfstudio_models/step-000029999.ckpt",
  "step": 29999,
  "optimizer_updates": 0,
  "parameters_unchanged": true,
  "parameter_sha256": {
    "features_dc": "9b1af6e3bb24e1c9b81d4a4b4261095ee7b713e05999ee7f76678ca95e39526c",
    "features_rest": "b5df4b86a25f537df7f590e5e228f99c414d95c684eb6a8bfa3bf77ffe872ddd",
    "means": "790692abfe5a3806d96c57f4193bc9d05272e3113020f85a3cedaedb859ce91d",
    "opacities": "14c46425fe7e72c4da9b31183e658fad6d8069657cca02ed82c22662bbadaf8e",
    "quats": "f0113c42e676edafe40ee49fb517aa7dff43dbdec6b37d06764e355cdbfcd983",
    "scales": "b6d91007bac3a20f9348994bc6b65f77cfe640cbb016a6cf2184cc25e5654705"
  },
  "reporting_test_scored": false,
  "validation_images_only": true,
  "per_image": [
    {
      "image_index": 0,
      "records": {
        "rgb_a": {
          "photo_loss": 0.11173680424690247
        },
        "rgb_b": {
          "photo_loss": 0.11173680424690247
        },
        "rgb_ed": {
          "photo_loss": 0.11173680424690247
        }
      },
      "comparisons_to_rgb_a": {
        "rgb_b": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 1.3033420032115828e-07,
              "max_absolute": 2.1827872842550278e-11
            },
            "features_rest": {
              "relative_l2": 1.2923314329782443e-07,
              "max_absolute": 3.637978807091713e-11
            },
            "means": {
              "relative_l2": 2.0179911643936066e-06,
              "max_absolute": 1.1467491276562214e-06
            },
            "opacities": {
              "relative_l2": 1.2981267616396508e-07,
              "max_absolute": 7.275957614183426e-12
            },
            "quats": {
              "relative_l2": 0.00019605936540756375,
              "max_absolute": 5.399306246545166e-07
            },
            "scales": {
              "relative_l2": 8.52990251587471e-06,
              "max_absolute": 2.070308369184204e-09
            },
            "native_projected_absgrad": {
              "relative_l2": 1.0309004494502005e-07,
              "max_absolute": 1.2732925824820995e-11
            }
          }
        },
        "rgb_ed": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 1.4102519685366133e-07,
              "max_absolute": 1.0913936421275139e-11
            },
            "features_rest": {
              "relative_l2": 1.416275665633293e-07,
              "max_absolute": 2.9103830456733704e-11
            },
            "means": {
              "relative_l2": 8.799630109024292e-07,
              "max_absolute": 3.1324452720582485e-07
            },
            "opacities": {
              "relative_l2": 1.2520530390247586e-07,
              "max_absolute": 5.4569682106375694e-12
            },
            "quats": {
              "relative_l2": 8.916120714275166e-05,
              "max_absolute": 1.6288686310872436e-07
            },
            "scales": {
              "relative_l2": 6.863000635348726e-06,
              "max_absolute": 1.3908447726862505e-09
            },
            "native_projected_absgrad": {
              "relative_l2": 1.0624885504739723e-07,
              "max_absolute": 1.4551915228366852e-11
            }
          }
        }
      }
    },
    {
      "image_index": 1,
      "records": {
        "rgb_a": {
          "photo_loss": 0.0929102674126625
        },
        "rgb_b": {
          "photo_loss": 0.0929102674126625
        },
        "rgb_ed": {
          "photo_loss": 0.0929102674126625
        }
      },
      "comparisons_to_rgb_a": {
        "rgb_b": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 1.4018105787272361e-07,
              "max_absolute": 2.1827872842550278e-11
            },
            "features_rest": {
              "relative_l2": 1.4311363827346213e-07,
              "max_absolute": 4.3655745685100555e-11
            },
            "means": {
              "relative_l2": 5.708943263016408e-06,
              "max_absolute": 2.1904706954956055e-06
            },
            "opacities": {
              "relative_l2": 1.125296194004477e-07,
              "max_absolute": 7.275957614183426e-12
            },
            "quats": {
              "relative_l2": 0.003552609123289585,
              "max_absolute": 1.254229573532939e-05
            },
            "scales": {
              "relative_l2": 0.00013312583905644715,
              "max_absolute": 1.3961471267975867e-07
            },
            "native_projected_absgrad": {
              "relative_l2": 1.022649840365375e-07,
              "max_absolute": 1.8189894035458565e-11
            }
          }
        },
        "rgb_ed": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 1.6272987579668552e-07,
              "max_absolute": 3.637978807091713e-11
            },
            "features_rest": {
              "relative_l2": 1.6328721130776103e-07,
              "max_absolute": 5.820766091346741e-11
            },
            "means": {
              "relative_l2": 6.134052910056198e-06,
              "max_absolute": 2.3632310330867767e-06
            },
            "opacities": {
              "relative_l2": 1.5939012598664704e-07,
              "max_absolute": 1.8189894035458565e-11
            },
            "quats": {
              "relative_l2": 0.00016892557323444635,
              "max_absolute": 5.381662049330771e-07
            },
            "scales": {
              "relative_l2": 9.479916116106324e-06,
              "max_absolute": 7.2211321366921766e-09
            },
            "native_projected_absgrad": {
              "relative_l2": 1.166367198379703e-07,
              "max_absolute": 4.3655745685100555e-11
            }
          }
        }
      }
    },
    {
      "image_index": 2,
      "records": {
        "rgb_a": {
          "photo_loss": 0.04526875540614128
        },
        "rgb_b": {
          "photo_loss": 0.04526875540614128
        },
        "rgb_ed": {
          "photo_loss": 0.04526875540614128
        }
      },
      "comparisons_to_rgb_a": {
        "rgb_b": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 4.493195149279927e-07,
              "max_absolute": 4.656612873077393e-10
            },
            "features_rest": {
              "relative_l2": 4.4737282678397605e-07,
              "max_absolute": 7.566995918750763e-10
            },
            "means": {
              "relative_l2": 5.453738594951574e-06,
              "max_absolute": 3.7401914596557617e-06
            },
            "opacities": {
              "relative_l2": 2.2138824817830027e-07,
              "max_absolute": 3.637978807091713e-11
            },
            "quats": {
              "relative_l2": 1.3329573448572773e-05,
              "max_absolute": 8.994538802653551e-08
            },
            "scales": {
              "relative_l2": 1.8371390979154967e-05,
              "max_absolute": 5.9459125623106956e-08
            },
            "native_projected_absgrad": {
              "relative_l2": 1.7169807620120991e-07,
              "max_absolute": 4.001776687800884e-11
            }
          }
        },
        "rgb_ed": {
          "rgb_max_absolute": 0.0,
          "gradient_errors": {
            "features_dc": {
              "relative_l2": 4.910103257316223e-07,
              "max_absolute": 5.238689482212067e-10
            },
            "features_rest": {
              "relative_l2": 4.865381697527482e-07,
              "max_absolute": 8.731149137020111e-10
            },
            "means": {
              "relative_l2": 8.754722330195364e-06,
              "max_absolute": 7.045455276966095e-06
            },
            "opacities": {
              "relative_l2": 1.5893299121216842e-07,
              "max_absolute": 1.8189894035458565e-11
            },
            "quats": {
              "relative_l2": 0.0002661040925886482,
              "max_absolute": 2.265587681904435e-06
            },
            "scales": {
              "relative_l2": 6.6600496211322024e-06,
              "max_absolute": 1.1583324521780014e-08
            },
            "native_projected_absgrad": {
              "relative_l2": 1.8103879995123862e-07,
              "max_absolute": 3.637978807091713e-11
            }
          }
        }
      }
    }
  ],
  "interpretation": "Repeated RGB backward is a local numerical-noise control. Single-step parity does not establish deterministic 30k training or causally explain scene-quality differences."
}
```
