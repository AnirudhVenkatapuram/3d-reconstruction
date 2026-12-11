# Observed-ray empty-space control

Fresh native-RGB training with a matched disabled density/sampling graph. Canonical validation only; supplied WRIVA poses fixed.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians | Maximum raw density |
|---|---:|---:|---:|---:|---:|---:|
| disabled | 0.28201551 | 14.9858 | 0.366666 | 0.536599 | 1234566 | 41.6478 |
| free_0001 | 0.30670838 | 14.7848 | 0.354442 | 0.547213 | 1133038 | 17.4049 |
| free_001 | 0.30156553 | 15.1127 | 0.365866 | 0.544153 | 1113469 | 11.2664 |

Status: complete_validation_discovery

Free-space density is a volumetric surrogate motivated by near-camera occlusion regularization. It is not a FreeNeRF reproduction or a new architecture claim. Relative depth, sampled free space and supplied cameras can all be imperfect. Keep all failures, primitive counts and per-view gates; fixed initialization does not imply deterministic CUDA training.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "disabled": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.985773849487305,
        "ssim": 0.366665905714035,
        "lpips": 0.5365987360477448,
        "dreamsim": 0.2820155143737793,
        "dreamsim_std": 0.1300205769562406,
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
        "final_count": 1234566,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 41.6478271484375,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 2.294301793881459e-06,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.23265200853347778
              }
            },
            {
              "step": 2000,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 5.6722950989018806e-12,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.1630232185125351
              }
            },
            {
              "step": 2199,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 0.04396624118089676,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19698885083198547
              }
            },
            {
              "step": 29999,
              "weighted_loss": 0.0,
              "diagnostics": {
                "free_space_raw": 7.997734069824219,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19406485557556152
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "ea39e3929dac67d5153ad415649b450d7580938271942718a5eb142b3fa3a1a9",
        "teacher_targets_loaded": 85,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "de896c0045e67671c8637bcd292288ca70011236413323edb68476f6e40214ce",
          "full.sh": "0d04075586c94e5ab526cfe7a0cb2c229cb9254c077c4d8a659068498966d2a5",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789"
        }
      }
    },
    "free_0001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.784788703918457,
        "ssim": 0.3544417262077332,
        "lpips": 0.547213363647461,
        "dreamsim": 0.30670838356018065,
        "dreamsim_std": 0.12413801192143631,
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
        "final_count": 1133038,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 17.404911041259766,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 1.1475538841930217e-16,
              "diagnostics": {
                "free_space_raw": 1.1475538297389676e-09,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.23265200853347778
              }
            },
            {
              "step": 2000,
              "weighted_loss": 7.052253382029455e-16,
              "diagnostics": {
                "free_space_raw": 7.052253312572754e-12,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.1630232185125351
              }
            },
            {
              "step": 2199,
              "weighted_loss": 4.99720220759059e-09,
              "diagnostics": {
                "free_space_raw": 4.997202267986722e-05,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19698885083198547
              }
            },
            {
              "step": 29999,
              "weighted_loss": 0.00021142986952327192,
              "diagnostics": {
                "free_space_raw": 2.1142988204956055,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19406485557556152
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "ea39e3929dac67d5153ad415649b450d7580938271942718a5eb142b3fa3a1a9",
        "teacher_targets_loaded": 85,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "de896c0045e67671c8637bcd292288ca70011236413323edb68476f6e40214ce",
          "full.sh": "0d04075586c94e5ab526cfe7a0cb2c229cb9254c077c4d8a659068498966d2a5",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789"
        }
      }
    },
    "free_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 15.11272964477539,
        "ssim": 0.3658663868904114,
        "lpips": 0.5441527426242828,
        "dreamsim": 0.3015655279159546,
        "dreamsim_std": 0.09517070344782924,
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
        "final_count": 1113469,
        "statistics": {
          "active_steps": 28999,
          "full_strength_seen": true,
          "maximum_raw_density": 11.266375541687012,
          "samples": [
            {
              "step": 1001,
              "weighted_loss": 1.3260842944562423e-11,
              "diagnostics": {
                "free_space_raw": 1.3260842933959793e-05,
                "free_space_strength": 0.0010000000474974513,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.23265200853347778
              }
            },
            {
              "step": 2000,
              "weighted_loss": 9.618198876508877e-16,
              "diagnostics": {
                "free_space_raw": 9.618198165001202e-13,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.1630232185125351
              }
            },
            {
              "step": 2199,
              "weighted_loss": 2.0683328330051154e-05,
              "diagnostics": {
                "free_space_raw": 0.020683327689766884,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19698885083198547
              }
            },
            {
              "step": 29999,
              "weighted_loss": 0.00011324859224259853,
              "diagnostics": {
                "free_space_raw": 0.11324858665466309,
                "free_space_strength": 1.0,
                "free_space_samples": 16.0,
                "free_space_maximum_z": 0.19406485557556152
              }
            }
          ],
          "gradient_route_audit": null,
          "sampler_rng_unchanged": true
        },
        "depth_cache_index_sha256": "ea39e3929dac67d5153ad415649b450d7580938271942718a5eb142b3fa3a1a9",
        "teacher_targets_loaded": 85,
        "training_only_teacher": true,
        "reporting_test_scored": false,
        "output_depth_during_training": false,
        "source_sha256": {
          "canary.sh": "de896c0045e67671c8637bcd292288ca70011236413323edb68476f6e40214ce",
          "full.sh": "0d04075586c94e5ab526cfe7a0cb2c229cb9254c077c4d8a659068498966d2a5",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/verify.py": "54202ef053cd2db739d92f916e2e9ec2950a4e7232fd3d765ddf481ed6f6c619",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/run_free_space_control.py": "6b4063b0a813652d747fec86108790b480f54bafc5aec02a2d6a7b7de610bc17",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/model.py": "9d0d19daa2ec1d427a3f8b27246b2e4569dd3de85526d3d597f4a6492dc1fd64",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/config.py": "04a41b00d752f2f2ac5bb9215ca7ad748cd603c8637aca6d47a694871b88a937",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/free_space.py": "97bff9ca377e52cfc53d57a0ba9efe0ca860130eb2939c69342ccdbee6a4cea1",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/camera_clearance.py": "f8a1f9a9a6ebccf74a699cfffb06283f828ab1ce2678d82df8179271a2b789b0",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789"
        }
      }
    }
  },
  "comparisons": {
    "free_0001": {
      "disabled": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.01895195245742798
          },
          {
            "image": "image_000055",
            "change": 0.26296961307525635
          }
        ],
        "pass_gate": false
      },
      "fresh_native_rgb": {
        "mean_improved": false,
        "fraction_not_worse": 0.8,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.2185990810394287
          }
        ],
        "pass_gate": false
      },
      "native_depth_output": {
        "mean_improved": true,
        "fraction_not_worse": 0.8,
        "large_regressions": [],
        "pass_gate": true
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.8,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.17547094821929932
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false
    },
    "free_001": {
      "disabled": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.04088723659515381
          },
          {
            "image": "image_000050",
            "change": 0.03450644016265869
          },
          {
            "image": "image_000055",
            "change": 0.13707971572875977
          }
        ],
        "pass_gate": false
      },
      "fresh_native_rgb": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.09270918369293213
          }
        ],
        "pass_gate": false
      },
      "native_depth_output": {
        "mean_improved": true,
        "fraction_not_worse": 0.6,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.022712349891662598
          }
        ],
        "pass_gate": false
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.049581050872802734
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
