# Observed-ray empty-space control

Fresh native-RGB training with a matched disabled density/sampling graph. Canonical validation only; supplied WRIVA poses fixed.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | Maximum raw density |
|---|---:|---:|---:|---:|---:|---:|
| disabled | 0.14716326 | 22.7613 | 0.695285 | 0.387469 | 858495 | 23.8482 |
| free_0001 | 0.19702160 | 22.0290 | 0.684599 | 0.403727 | 803517 | 15.411 |
| free_001 | 0.09171237 | 23.1594 | 0.698801 | 0.382464 | 820322 | 13.0706 |

Status: complete_validation_discovery

Free-space density is a volumetric surrogate motivated by near-camera occlusion regularization. It is not a FreeNeRF reproduction or a new architecture claim. Relative depth, sampled free space and supplied cameras can all be imperfect. Keep all failures, primitive counts and per-view gates; fixed initialization does not imply deterministic CUDA training.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "disabled": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.761271667480468,
        "ssim": 0.6952847003936767,
        "lpips": 0.3874689519405365,
        "dreamsim": 0.14716325998306273,
        "dreamsim_std": 0.1954193781999791,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "disabled",
        "canary": false,
        "iterations": 30000,
        "weight": 0.0,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 858495,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 23.848241806030273,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 7.45957413528231e-06,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06465809792280197
              }
            },
            {
              "step": 2000,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 1.2749521438593092e-08,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.20737773180007935
              }
            },
            {
              "step": 2199,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 1.9459228042251198e-06,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.42519229650497437
              }
            },
            {
              "step": 29999,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 1.7631438822718337e-05,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06657157093286514
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "9a3600cb7014f6afd8327d4c890fa3686a07af4573c9633b2011dc16588eeebc",
        "teacher_targets_loaded": 100,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "78836bcb93ae378a39fd981bdbbe7c75b1e38d78ae58c26238291c9ab9524260",
          "full.sh": "5b4d369ff89c931647078af5abd7d8d532cd327cb1c8a3dffe5df5c0ac6ba27b",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86"
        }
      }
    },
    "free_0001": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.029024505615233,
        "ssim": 0.6845993280410767,
        "lpips": 0.4037274122238159,
        "dreamsim": 0.19702160358428955,
        "dreamsim_std": 0.23007608158726725,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "free_0001",
        "canary": false,
        "iterations": 30000,
        "weight": 0.0001,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 803517,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 15.41098403930664,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 2.6375988306225883e-20,
              "diagnostics": {
                "free_space_raw": 2.6375987982260596e-13,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06465809792280197
              }
            },
            {
              "step": 2000,
              "weighted_loss": 1.1113655135064349e-11,
              "diagnostics": {
                "free_space_raw": 1.1113655062899852e-07,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.20737773180007935
              }
            },
            {
              "step": 2199,
              "weighted_loss": 2.3024194106824325e-08,
              "diagnostics": {
                "free_space_raw": 0.00023024194524623454,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.42519229650497437
              }
            },
            {
              "step": 29999,
              "weighted_loss": 2.8030489040986595e-10,
              "diagnostics": {
                "free_space_raw": 2.8030490284436382e-06,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06657157093286514
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "9a3600cb7014f6afd8327d4c890fa3686a07af4573c9633b2011dc16588eeebc",
        "teacher_targets_loaded": 100,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "78836bcb93ae378a39fd981bdbbe7c75b1e38d78ae58c26238291c9ab9524260",
          "full.sh": "5b4d369ff89c931647078af5abd7d8d532cd327cb1c8a3dffe5df5c0ac6ba27b",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86"
        }
      }
    },
    "free_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 23.159436416625976,
        "ssim": 0.6988011598587036,
        "lpips": 0.3824639320373535,
        "dreamsim": 0.09171236753463745,
        "dreamsim_std": 0.08198779026611687,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "free_001",
        "canary": false,
        "iterations": 30000,
        "weight": 0.001,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 820322,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 13.070551872253418,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 1.1132343658015742e-10,
              "diagnostics": {
                "free_space_raw": 0.00011132343934150413,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06465809792280197
              }
            },
            {
              "step": 2000,
              "weighted_loss": 2.944612435828997e-12,
              "diagnostics": {
                "free_space_raw": 2.9446123317455886e-09,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.20737773180007935
              }
            },
            {
              "step": 2199,
              "weighted_loss": 2.1020470520466406e-12,
              "diagnostics": {
                "free_space_raw": 2.102046980922978e-09,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.42519229650497437
              }
            },
            {
              "step": 29999,
              "weighted_loss": 9.14380677841109e-08,
              "diagnostics": {
                "free_space_raw": 9.143806528300047e-05,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.06657157093286514
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "9a3600cb7014f6afd8327d4c890fa3686a07af4573c9633b2011dc16588eeebc",
        "teacher_targets_loaded": 100,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "78836bcb93ae378a39fd981bdbbe7c75b1e38d78ae58c26238291c9ab9524260",
          "full.sh": "5b4d369ff89c931647078af5abd7d8d532cd327cb1c8a3dffe5df5c0ac6ba27b",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86"
        }
      }
    }
  },
  "comparisons": {
    "free_0001": {
      "disabled": {
        "mean_improved": false,
        "fraction_not_worse": 0.2,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.002062976360321045
          },
          {
            "image": "image_000050",
            "change": 0.02428954839706421
          },
          {
            "image": "image_000055",
            "change": 0.11597061157226562
          },
          {
            "image": "image_000061",
            "change": 0.11302077770233154
          }
        ],
        "pass_gate": false
      },
      "fresh_native_rgb": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0013260245323181152
          },
          {
            "image": "image_000050",
            "change": 0.013071060180664062
          },
          {
            "image": "image_000055",
            "change": 0.12395095825195312
          }
        ],
        "pass_gate": false
      },
      "native_depth_output": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.03325235843658447
          },
          {
            "image": "image_000055",
            "change": 0.12091982364654541
          },
          {
            "image": "image_000061",
            "change": 0.6005198955535889
          }
        ],
        "pass_gate": false
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.0,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.11521303653717041
          },
          {
            "image": "image_000061",
            "change": 0.6119142770767212
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false
    },
    "free_001": {
      "disabled": {
        "mean_improved": true,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0028536319732666016
          },
          {
            "image": "image_000050",
            "change": 0.00938957929611206
          },
          {
            "image": "image_000055",
            "change": 0.014577209949493408
          }
        ],
        "pass_gate": false
      },
      "fresh_native_rgb": {
        "mean_improved": true,
        "fraction_not_worse": 0.6,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.002116680145263672
          },
          {
            "image": "image_000055",
            "change": 0.022557556629180908
          }
        ],
        "pass_gate": false
      },
      "native_depth_output": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.018352389335632324
          },
          {
            "image": "image_000055",
            "change": 0.019526422023773193
          },
          {
            "image": "image_000061",
            "change": 0.1950244903564453
          }
        ],
        "pass_gate": false
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0012133121490478516
          },
          {
            "image": "image_000055",
            "change": 0.013819634914398193
          },
          {
            "image": "image_000061",
            "change": 0.20641887187957764
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false
    }
  },
  "positive_method_claim": false,
  "scope": "Fresh native-RGB training with a matched disabled density/sampling graph. Canonical validation only; supplied WRIVA poses fixed."
}
```
