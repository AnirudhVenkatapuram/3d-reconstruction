# Expected-depth prior control

Fresh 30,000-update training with fixed WRIVA poses and identical random initialization. Validation only. Not a full DNGaussian or VGGS reproduction.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |
|---|---:|---:|---:|---:|---:|
| stock_depth_output | 0.26772183 | 15.3556 | 0.367387 | 0.533062 | 1350115 |
| depth_001 | 0.28189083 | 14.9513 | 0.362196 | 0.541904 | 1281544 |
| separate_all_001 | 0.36177034 | 14.1227 | 0.367976 | 0.573508 | 1183255 |
| shape_frozen_001 | 0.33206886 | 14.8402 | 0.363072 | 0.554397 | 1167162 |

Status: complete_validation_discovery

Qualification requires the original mean/per-view gate against the native expected-depth-channel control, original 30k native scene and stronger 33k native continuation. A pass is a discovery requiring fixed-setting confirmation, not a novelty or publication claim.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "stock_depth_output": {
      "status": "complete",
      "aggregate": {
        "psnr": 15.355645370483398,
        "ssim": 0.36738661527633665,
        "lpips": 0.5330617427825928,
        "dreamsim": 0.26772183179855347,
        "dreamsim_std": 0.0858583879846404,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "stock_depth_output",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 1350115,
        "depth_statistics": {
          "active_steps": 0,
          "first_active_step": null,
          "full_strength_seen": false,
          "samples": []
        },
        "teacher_targets_loaded": 0,
        "geometry_cache_index_sha256": "4d46b5d701b192ee0c2d2e7d14865b31f2a1ef1745f3e313844061cf2b1d8a4d",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "fa748696d25a42579b6b8ee164c5f34c92712018cc3208612c1ead4d3023eab2",
          "pilot.sh": "f44e07fc0427a0203a72da6ae2ebffe7a9aedc77e93e0fbdc6103d4f457e6043",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93"
        }
      }
    },
    "depth_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.951276206970215,
        "ssim": 0.36219590306282046,
        "lpips": 0.5419039249420166,
        "dreamsim": 0.28189083337783816,
        "dreamsim_std": 0.08846540136210888,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "depth_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 1281544,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 3.0753270152672485e-07,
              "diagnostics": {
                "depth_global": 0.12554655969142914,
                "depth_local": 0.48951882123947144,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.3075326979160309,
                "depth_strength": 0.0010000000474974513
              }
            },
            {
              "step": 2000,
              "loss": 0.0001523794053355232,
              "diagnostics": {
                "depth_global": 0.07119555026292801,
                "depth_local": 0.23356322944164276,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.15237939357757568,
                "depth_strength": 1.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0003086379438173026,
              "diagnostics": {
                "depth_global": 0.18979108333587646,
                "depth_local": 0.42748475074768066,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.30863791704177856,
                "depth_strength": 1.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0005091738421469927,
              "diagnostics": {
                "depth_global": 0.5256360769271851,
                "depth_local": 0.4927115738391876,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.5091738104820251,
                "depth_strength": 1.0
              }
            }
          ]
        },
        "teacher_targets_loaded": 85,
        "geometry_cache_index_sha256": "4d46b5d701b192ee0c2d2e7d14865b31f2a1ef1745f3e313844061cf2b1d8a4d",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "fa748696d25a42579b6b8ee164c5f34c92712018cc3208612c1ead4d3023eab2",
          "pilot.sh": "f44e07fc0427a0203a72da6ae2ebffe7a9aedc77e93e0fbdc6103d4f457e6043",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93"
        }
      }
    },
    "separate_all_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.122728729248047,
        "ssim": 0.3679762244224548,
        "lpips": 0.5735082745552063,
        "dreamsim": 0.3617703437805176,
        "dreamsim_std": 0.2058514020616484,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "separate_all_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 1183255,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 2.855442744476022e-07,
              "diagnostics": {
                "depth_global": 0.11563104391098022,
                "depth_local": 0.45545753836631775,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.2855442762374878,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.00016174001211766154,
              "diagnostics": {
                "depth_global": 0.07364647090435028,
                "depth_local": 0.24983355402946472,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.1617400050163269,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0002594697871245444,
              "diagnostics": {
                "depth_global": 0.14718683063983917,
                "depth_local": 0.3717527389526367,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.25946977734565735,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0005034151836298406,
              "diagnostics": {
                "depth_global": 0.5695860981941223,
                "depth_local": 0.4372442364692688,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.5034151673316956,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 85,
        "geometry_cache_index_sha256": "4d46b5d701b192ee0c2d2e7d14865b31f2a1ef1745f3e313844061cf2b1d8a4d",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "f63846bf2f78e5baad79b4dc69c09f776038478f7aa605655a9df5275e0892cc",
          "pilot.sh": "9220d75a0a8e47ee953394f05cfe6212a53e673b053abf8f651fc640962e7455",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2"
        }
      }
    },
    "shape_frozen_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.840217781066894,
        "ssim": 0.3630718529224396,
        "lpips": 0.5543965101242065,
        "dreamsim": 0.33206886053085327,
        "dreamsim_std": 0.15509683781800943,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "shape_frozen_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 1167162,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 2.8253319328541693e-07,
              "diagnostics": {
                "depth_global": 0.1262243241071701,
                "depth_local": 0.4388420581817627,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.282533198595047,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.00013483794464264065,
              "diagnostics": {
                "depth_global": 0.06776214390993118,
                "depth_local": 0.2019137442111969,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.13483794033527374,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.00024478210252709687,
              "diagnostics": {
                "depth_global": 0.1305418461561203,
                "depth_local": 0.359022319316864,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.24478209018707275,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0004503794480115175,
              "diagnostics": {
                "depth_global": 0.4309346079826355,
                "depth_local": 0.46982428431510925,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.4503794312477112,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 85,
        "geometry_cache_index_sha256": "4d46b5d701b192ee0c2d2e7d14865b31f2a1ef1745f3e313844061cf2b1d8a4d",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "f63846bf2f78e5baad79b4dc69c09f776038478f7aa605655a9df5275e0892cc",
          "pilot.sh": "9220d75a0a8e47ee953394f05cfe6212a53e673b053abf8f651fc640962e7455",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2"
        }
      }
    }
  },
  "comparisons": {
    "depth_001": {
      "vs_native_depth_output": {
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
      },
      "vs_original_native": {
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
      "vs_continued_native": {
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
      "qualified_for_confirmation": false
    },
    "separate_all_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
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
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
        "mean_improved": false,
        "fraction_not_worse": 0.8,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.4719758629798889
          }
        ],
        "pass_gate": false
      }
    },
    "shape_frozen_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000055",
            "change": 0.12457454204559326
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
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
      "vs_separate_all_001": {
        "mean_improved": true,
        "fraction_not_worse": 0.6,
        "large_regressions": [
          {
            "image": "image_000050",
            "change": 0.0382465124130249
          }
        ],
        "pass_gate": false
      }
    }
  },
  "positive_method_claim": false,
  "confidence_policy": "quantile",
  "reference_native_run": "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_t02_seed43_heldout_confirmation_v1"
}
```
