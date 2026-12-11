# Expected-depth prior control

Fresh 30,000-update training with fixed WRIVA poses and identical random initialization. Validation only. Not a full DNGaussian or VGGS reproduction.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |
|---|---:|---:|---:|---:|---:|
| stock_depth_output | 0.10227954 | 23.0592 | 0.692411 | 0.427232 | 455162 |
| depth_001 | 0.10482287 | 22.8381 | 0.691066 | 0.431862 | 455632 |
| separate_all_001 | 0.12007596 | 22.5155 | 0.693894 | 0.423564 | 465556 |
| shape_frozen_001 | 0.12753344 | 22.2032 | 0.683201 | 0.448610 | 456925 |

Status: complete_validation_discovery

Qualification requires the original mean/per-view gate against the native expected-depth-channel control, original 30k native scene and stronger 33k native continuation. A pass is a discovery requiring fixed-setting confirmation, not a novelty or publication claim.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "stock_depth_output": {
      "status": "complete",
      "aggregate": {
        "psnr": 23.059210586547852,
        "ssim": 0.6924110233783722,
        "lpips": 0.4272323101758957,
        "dreamsim": 0.10227953990300497,
        "dreamsim_std": 0.06130840420962944,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "stock_depth_output",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 455162,
        "depth_statistics": {
          "active_steps": 0,
          "first_active_step": null,
          "full_strength_seen": false,
          "samples": []
        },
        "teacher_targets_loaded": 0,
        "geometry_cache_index_sha256": "71bf6ec83998ae65072d3cb9cc0a395c34b6b622ced569b40a30e10ee64dd771",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "pilot.sh": "6bbc03c264c7a16cc879e38a5d6c4b47a3f01c70a6e88be1542a7669c4a16ba9",
          "canary.sh": "03681e9db3ff11fa8fbca2579d0b1bd035740d6c584db9735de9e4873755a14e",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9"
        }
      }
    },
    "depth_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.838115564982097,
        "ssim": 0.6910664816697438,
        "lpips": 0.4318624347448349,
        "dreamsim": 0.1048228661219279,
        "dreamsim_std": 0.05707038286149199,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "depth_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 455632,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 4.189679145838454e-07,
              "diagnostics": {
                "depth_global": 0.3256574869155884,
                "depth_local": 0.5122783184051514,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.4189679026603699,
                "depth_strength": 0.0010000000474974513
              }
            },
            {
              "step": 2000,
              "loss": 0.0004994734190404415,
              "diagnostics": {
                "depth_global": 0.4341609477996826,
                "depth_local": 0.564785897731781,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.4994734227657318,
                "depth_strength": 1.0
              }
            },
            {
              "step": 2199,
              "loss": 0.00033036162494681776,
              "diagnostics": {
                "depth_global": 0.2389124631881714,
                "depth_local": 0.42181074619293213,
                "depth_valid_fraction": 0.7000325918197632,
                "depth_raw": 0.33036160469055176,
                "depth_strength": 1.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0005365813849493861,
              "diagnostics": {
                "depth_global": 0.5597923994064331,
                "depth_local": 0.5133702754974365,
                "depth_valid_fraction": 0.9991862177848816,
                "depth_raw": 0.5365813374519348,
                "depth_strength": 1.0
              }
            }
          ]
        },
        "teacher_targets_loaded": 300,
        "geometry_cache_index_sha256": "71bf6ec83998ae65072d3cb9cc0a395c34b6b622ced569b40a30e10ee64dd771",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "pilot.sh": "6bbc03c264c7a16cc879e38a5d6c4b47a3f01c70a6e88be1542a7669c4a16ba9",
          "canary.sh": "03681e9db3ff11fa8fbca2579d0b1bd035740d6c584db9735de9e4873755a14e",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9"
        }
      }
    },
    "separate_all_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.515543619791668,
        "ssim": 0.6938940445582072,
        "lpips": 0.42356358766555785,
        "dreamsim": 0.12007596492767333,
        "dreamsim_std": 0.11236374114194489,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "separate_all_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 465556,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 4.764598031670175e-07,
              "diagnostics": {
                "depth_global": 0.3970932066440582,
                "depth_local": 0.5558264255523682,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.476459801197052,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.0004657376557588577,
              "diagnostics": {
                "depth_global": 0.3990110456943512,
                "depth_local": 0.5324642658233643,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.46573764085769653,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0002532734943088144,
              "diagnostics": {
                "depth_global": 0.12543021142482758,
                "depth_local": 0.38111674785614014,
                "depth_valid_fraction": 0.7000325918197632,
                "depth_raw": 0.25327348709106445,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0005569044733420014,
              "diagnostics": {
                "depth_global": 0.6290785074234009,
                "depth_local": 0.4847303330898285,
                "depth_valid_fraction": 0.9991862177848816,
                "depth_raw": 0.5569044351577759,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 300,
        "geometry_cache_index_sha256": "71bf6ec83998ae65072d3cb9cc0a395c34b6b622ced569b40a30e10ee64dd771",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "e193bcf3e2bc3ae7ffb873b55a4d39203cfc1c9598ce2dc46e2e613dc49aed99",
          "pilot.sh": "897da1d44bae451dcce7a536e28e7474e90ad3de75e753f1fe8f89eb38ddfdd4",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a"
        }
      }
    },
    "shape_frozen_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.20318209330241,
        "ssim": 0.6832006533940633,
        "lpips": 0.4486102819442749,
        "dreamsim": 0.1275334397951762,
        "dreamsim_std": 0.12206127581945378,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "shape_frozen_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 456925,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 4.515027285378892e-07,
              "diagnostics": {
                "depth_global": 0.40652570128440857,
                "depth_local": 0.4964798092842102,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.4515027403831482,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.0005142219597473741,
              "diagnostics": {
                "depth_global": 0.4763578474521637,
                "depth_local": 0.5520859956741333,
                "depth_valid_fraction": 1.0,
                "depth_raw": 0.5142219066619873,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.00027303010574541986,
              "diagnostics": {
                "depth_global": 0.1775420904159546,
                "depth_local": 0.36851808428764343,
                "depth_valid_fraction": 0.7000325918197632,
                "depth_raw": 0.2730301022529602,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0006195972673594952,
              "diagnostics": {
                "depth_global": 0.6506543159484863,
                "depth_local": 0.5885401964187622,
                "depth_valid_fraction": 0.9991862177848816,
                "depth_raw": 0.6195972561836243,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 300,
        "geometry_cache_index_sha256": "71bf6ec83998ae65072d3cb9cc0a395c34b6b622ced569b40a30e10ee64dd771",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "e193bcf3e2bc3ae7ffb873b55a4d39203cfc1c9598ce2dc46e2e613dc49aed99",
          "pilot.sh": "897da1d44bae451dcce7a536e28e7474e90ad3de75e753f1fe8f89eb38ddfdd4",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a"
        }
      }
    }
  },
  "comparisons": {
    "depth_001": {
      "vs_native_depth_output": {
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
      },
      "vs_original_native": {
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
      "vs_continued_native": {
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
      "qualified_for_confirmation": false
    },
    "separate_all_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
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
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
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
      }
    },
    "shape_frozen_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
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
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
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
      "vs_separate_all_001": {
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
      }
    }
  },
  "positive_method_claim": false,
  "confidence_policy": "quantile",
  "reference_native_run": "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_t04_seed42_reconstruction_confirmation_v1"
}
```
