# Expected-depth prior control

Fresh 30,000-update training with fixed WRIVA poses and identical random initialization. Validation only. Not a full DNGaussian or VGGS reproduction.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |
|---|---:|---:|---:|---:|---:|
| stock_depth_output | 0.42439071 | 13.8133 | 0.443593 | 0.652091 | 467931 |
| depth_001 | 0.39058144 | 13.8368 | 0.437475 | 0.640287 | 452564 |
| separate_all_001 | 0.39465847 | 14.0089 | 0.451943 | 0.649956 | 468225 |
| shape_frozen_001 | 0.41342987 | 14.1061 | 0.450678 | 0.642261 | 465873 |

Status: complete_validation_discovery

Qualification requires the original mean/per-view gate against the native expected-depth-channel control, original 30k native scene and stronger 33k native continuation. A pass is a discovery requiring fixed-setting confirmation, not a novelty or publication claim.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "stock_depth_output": {
      "status": "complete",
      "aggregate": {
        "psnr": 13.813251368204753,
        "ssim": 0.4435929795106252,
        "lpips": 0.6520908296108245,
        "dreamsim": 0.42439071337382,
        "dreamsim_std": 0.2307304871520794,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "stock_depth_output",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 467931,
        "depth_statistics": {
          "active_steps": 0,
          "first_active_step": null,
          "full_strength_seen": false,
          "samples": []
        },
        "teacher_targets_loaded": 0,
        "geometry_cache_index_sha256": "8c0bf8804d500a0dbadaf417e4377af22786f0a057791bafb7024190597f7c97",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "pilot.sh": "7db3f01cd88e1efd9c2be07eb7ae1ceaf5c34cdca124d83e751385470d8db3be",
          "canary.sh": "4d377ed70f26c57da3d274deee9b936dc38d05224479f213b71e0e25db1b7939",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a"
        }
      }
    },
    "depth_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 13.836843045552571,
        "ssim": 0.4374746561050415,
        "lpips": 0.640287333726883,
        "dreamsim": 0.3905814369519552,
        "dreamsim_std": 0.21321069768042433,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "depth_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 452564,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 6.616672294512682e-07,
              "diagnostics": {
                "depth_global": 0.7411601543426514,
                "depth_local": 0.5821742415428162,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.6616672277450562,
                "depth_strength": 0.0010000000474974513
              }
            },
            {
              "step": 2000,
              "loss": 0.000271285098278895,
              "diagnostics": {
                "depth_global": 0.1369055062532425,
                "depth_local": 0.40566468238830566,
                "depth_valid_fraction": 0.69891357421875,
                "depth_raw": 0.2712850868701935,
                "depth_strength": 1.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0005867121508345008,
              "diagnostics": {
                "depth_global": 0.6469826102256775,
                "depth_local": 0.5264416933059692,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.586712121963501,
                "depth_strength": 1.0
              }
            },
            {
              "step": 29999,
              "loss": 0.00035165983717888594,
              "diagnostics": {
                "depth_global": 0.28543558716773987,
                "depth_local": 0.41788411140441895,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.3516598343849182,
                "depth_strength": 1.0
              }
            }
          ]
        },
        "teacher_targets_loaded": 255,
        "geometry_cache_index_sha256": "8c0bf8804d500a0dbadaf417e4377af22786f0a057791bafb7024190597f7c97",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "pilot.sh": "7db3f01cd88e1efd9c2be07eb7ae1ceaf5c34cdca124d83e751385470d8db3be",
          "canary.sh": "4d377ed70f26c57da3d274deee9b936dc38d05224479f213b71e0e25db1b7939",
          "scripts/collect_depth_control.py": "1e0f89c2245f93ab05acffb87f0d861a261626a9e7735372a7722c23d7f6929d",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59",
          "scripts/run_depth_control.py": "a9faf8ab35503361a889cfdce53e3ad73ca710294174e137a481c94e29d326a3",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/model.py": "ab89c6e5b486307087df1c4d0f6197cf217dd66e7954bb29819338b393d43ef9",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "1254eee1c838cdf9493eeef95020a4db6dd2a43695458efe0d2a023f8be8d412",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a"
        }
      }
    },
    "separate_all_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.008855819702148,
        "ssim": 0.4519432634115219,
        "lpips": 0.6499564290046692,
        "dreamsim": 0.3946584741274516,
        "dreamsim_std": 0.2203132355137477,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "separate_all_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 468225,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 4.3737847477132163e-07,
              "diagnostics": {
                "depth_global": 0.35400161147117615,
                "depth_local": 0.5207552909851074,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.437378466129303,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.00038266784395091236,
              "diagnostics": {
                "depth_global": 0.28146693110466003,
                "depth_local": 0.4838687777519226,
                "depth_valid_fraction": 0.69891357421875,
                "depth_raw": 0.3826678395271301,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0007340215961448848,
              "diagnostics": {
                "depth_global": 0.8586746454238892,
                "depth_local": 0.6093685030937195,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.7340215444564819,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.000312258955091238,
              "diagnostics": {
                "depth_global": 0.24255143105983734,
                "depth_local": 0.38196641206741333,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.31225892901420593,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 255,
        "geometry_cache_index_sha256": "8c0bf8804d500a0dbadaf417e4377af22786f0a057791bafb7024190597f7c97",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "d1bea50f8cd8beda0b81e0dcb7dc27df7ee4ec6f95e3f6e3c1209110f7b4db45",
          "pilot.sh": "a8bc6646412a698d8e701c9155782d90374966289cec274c2c56d234df37b72b",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59"
        }
      }
    },
    "shape_frozen_001": {
      "status": "complete",
      "aggregate": {
        "psnr": 14.106082089742024,
        "ssim": 0.4506776541471481,
        "lpips": 0.6422609388828278,
        "dreamsim": 0.41342987219492594,
        "dreamsim_std": 0.23468902030001107,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "shape_frozen_001",
        "canary": false,
        "iterations": 30000,
        "initial_parameters_identical_to_native": true,
        "initial_count": 50000,
        "final_count": 465873,
        "depth_statistics": {
          "active_steps": 28999,
          "first_active_step": 1001,
          "full_strength_seen": true,
          "samples": [
            {
              "step": 1001,
              "loss": 5.238841822574614e-07,
              "diagnostics": {
                "depth_global": 0.44795989990234375,
                "depth_local": 0.5998085141181946,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.5238841772079468,
                "depth_strength": 0.0010000000474974513,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2000,
              "loss": 0.0003375349042471498,
              "diagnostics": {
                "depth_global": 0.2318928837776184,
                "depth_local": 0.44317686557769775,
                "depth_valid_fraction": 0.69891357421875,
                "depth_raw": 0.3375348746776581,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 2199,
              "loss": 0.0005680969916284084,
              "diagnostics": {
                "depth_global": 0.6085892915725708,
                "depth_local": 0.5276045799255371,
                "depth_valid_fraction": 0.70001220703125,
                "depth_raw": 0.568096935749054,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            },
            {
              "step": 29999,
              "loss": 0.0004306372138671577,
              "diagnostics": {
                "depth_global": 0.3990999162197113,
                "depth_local": 0.4621744453907013,
                "depth_valid_fraction": 0.6999918818473816,
                "depth_raw": 0.4306371808052063,
                "depth_strength": 1.0,
                "depth_render_parity_max": 0.0
              }
            }
          ],
          "gradient_route_audit": null
        },
        "teacher_targets_loaded": 255,
        "geometry_cache_index_sha256": "8c0bf8804d500a0dbadaf417e4377af22786f0a057791bafb7024190597f7c97",
        "reporting_test_scored": false,
        "reporting_test_evaluator_loaded": false,
        "source_snapshot_sha256": {
          "canary.sh": "d1bea50f8cd8beda0b81e0dcb7dc27df7ee4ec6f95e3f6e3c1209110f7b4db45",
          "pilot.sh": "a8bc6646412a698d8e701c9155782d90374966289cec274c2c56d234df37b72b",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/vggt/heads/camera_head.py": "d177f3d64d53210209b7bbb8496faaaec91f3fc51d04a4ee8d9d6b70f053e132",
          "python/vggt/heads/head_act.py": "428bdb087f457b809a66e22d7d01147c1cb4dab43bb0d98bc61c7f05d8383a1e",
          "python/vggt/heads/track_head.py": "5838f10401ad4c614e5608314f7b27b9195af8839e8bbb3321bfb6aad41a3e59",
          "python/vggt/heads/utils.py": "2dce4c0dca1974a5250cc5d5d95bd3417e3ba9494978437a12d5ab6bbff4d4df",
          "python/vggt/heads/dpt_head.py": "b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17",
          "python/vggt/heads/track_modules/blocks.py": "7c00a9edec0c4ce0ba773063ba72e578004731dc3f9a6386478f2c1d2f06e948",
          "python/vggt/heads/track_modules/utils.py": "0480f9c7a452310affc4cf4566c6ba37fde80675c476123ee61a4eab121f4917",
          "python/vggt/heads/track_modules/base_track_predictor.py": "8afb4311f71b74a85a2faf12386e72a782678e8d5e223a95645b951e6fbae185",
          "python/vggt/heads/track_modules/modules.py": "3b86a7580cee368ddb97a37a879b82943a8f82ca539979ecdd3218c27a4aa811",
          "python/vggt/heads/track_modules/__init__.py": "3cb62676c3fad403516673b2e99cdb6cbc0b71f814c3bb7f551bfa1e8495e062",
          "python/vggt/models/aggregator.py": "c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5",
          "python/vggt/models/vggt.py": "dbc92d6214882161d9042b1bc60cc932a9fd6bb609fc913d14906328f7833607",
          "python/vggt/layers/attention.py": "883b82b8fd1d833e4b7060a97cff44aa677288e2f91415763d0deac48d111469",
          "python/vggt/layers/patch_embed.py": "c2543ec293951d081db662b2125027625f6e632971630facaa7f911c2377d335",
          "python/vggt/layers/__init__.py": "e3c28c7b775165b6844000eb69f44d104d6c3803ac7da5d59f6ac3ecfb46d9d8",
          "python/vggt/layers/vision_transformer.py": "857932a5a7cf8fa062535464b4831493544715cdfb729648a83a10098a5eae87",
          "python/vggt/layers/mlp.py": "255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa",
          "python/vggt/layers/layer_scale.py": "83586eaa81ef11828b1001f3dd85747ba362df23ddb57c8454b2eba279f5a558",
          "python/vggt/layers/swiglu_ffn.py": "af287ee5b7e6a2a5608ed78cf8d392a00191718825a3889c224ccaa0fd914089",
          "python/vggt/layers/rope.py": "c56b073724f4d56cc531e381835a2c3dc348f192aefd9e855e3e59ab3c7d6641",
          "python/vggt/layers/block.py": "4f2303fb83b63655d17aac7d4937772093dcc5b27c73b6ea2f727a4068131b51",
          "python/vggt/layers/drop_path.py": "b9f8236e86054b9d9a71275efcad2a9ecaa1f86b529d4b8d6109ddb5e806f67a",
          "python/vggt/utils/helper.py": "5182cf8d6a35b9100922d8056c6d91cdfda2b53ff5dde21c061e976e47ef0bb0",
          "python/vggt/utils/visual_track.py": "b6b6103f62dfa470565100a1c6166c87fad234fcef75ffb78af70157ac2746de",
          "python/vggt/utils/pose_enc.py": "845fc3a46cb851bebf0720b8fc2b9f34334ae8e11f1982376ba59f90ff18f22b",
          "python/vggt/utils/rotation.py": "ad3a904e243c6654f0aa5f1d0206ace5f2d61011bc1bf8f492b40e0b76cb2070",
          "python/vggt/utils/geometry.py": "c6f505182e4e926629c04adbdf633eb80238da3a3c87eb8337b6f130ab01ab93",
          "python/vggt/utils/load_fn.py": "d57b7a16c2e04333a2e68d365aa21f1dd61759e984f744cbcbe6b66d787f37ef",
          "python/vggt/dependency/vggsfm_utils.py": "6a5bf8d2a669672aae8cfc4e66192a065a3f64268792fe5b64f86fe326d1b569",
          "python/vggt/dependency/vggsfm_tracker.py": "6ca09da1d20e4fd2aceb3e7a0ea240738d5d2a766ce5d378ee548a41bf64b283",
          "python/vggt/dependency/track_predict.py": "8ee1dc033ef059a895c8176625e13d7bcef135a59c1bb30b6ecf75c8a09fc628",
          "python/vggt/dependency/np_to_pycolmap.py": "bbb233d3a36aad00a89caf252ecc7e3ba6518bbd3c9be32eaf3efe46ef3a3b3d",
          "python/vggt/dependency/projection.py": "000536f56bdaa25b6f53b388c385d97f828e7b17f47d45dfd9deeeca702732c7",
          "python/vggt/dependency/distortion.py": "d95ab35395ea5887138e0855599298a91d55bb9c49e0c4025af5f2e1879bf5e8",
          "python/vggt/dependency/__init__.py": "3302fe9db9c9a08956c81e3ee7a3cd3fde0e830ab65f692cc89959c984464da1",
          "python/vggt/dependency/track_modules/blocks.py": "52f7c528830c57131393a33c3a0a2add6af27e04f77b754cf2c636cccaedc0e4",
          "python/vggt/dependency/track_modules/modules.py": "3fed3272583f4ff98e149105439548f75221f7fab49d34a140571fb630ba0629",
          "python/vggt/dependency/track_modules/track_refine.py": "9eb0f1be662c2665402b61980001f118e61d4b02e051caf1f0de7c9e1b38ae37",
          "python/vggt/dependency/track_modules/utils.py": "d6f2f2c87000d96c6e744e658c338416dbd05626b8df66b9c979132e4ab25d3a",
          "python/vggt/dependency/track_modules/base_track_predictor.py": "55dae69b226352e4a7d78fc4444a45d3b9decb054c78785ad09a9ea3943779e7",
          "python/vggt/dependency/track_modules/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "licenses/VGGT-UPSTREAM.txt": "55b1fba863cf6a15c91af2c543dabcd2e939bb598cfa294b5f4dc3e7e0e063e9",
          "scripts/run_depth_control.py": "0f1c2d0b1788448d5a87afe320681f1175f91578167024667d90ad2afcd37f88",
          "scripts/make_evidence_panels.py": "7ef54e2dab0e4c38eca20e083015ce51f6512e041e70601a98a96b59f6adb89a",
          "scripts/collect_depth_control.py": "554b84096b8db98da4ef022fe84fbb607d75d98cf86a46563262e517148385de",
          "scripts/paper1_v2_run.py": "68f99a6f3b5cc54b0b74c3d01307675045e1d3741752d41ed3eac17548e42e86",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/prepare_depth_prior.py": "67f0b659fa117540b30054c301446de7e51518080226bafeb1f1e982f7b095b8",
          "scripts/verify_depth_canaries.py": "c7111a2d9fbfc6e69f5832cef0a236584245f986d1b428881ab636584375ff59"
        }
      }
    }
  },
  "comparisons": {
    "depth_001": {
      "vs_native_depth_output": {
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
      },
      "vs_original_native": {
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
      "vs_continued_native": {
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
      "qualified_for_confirmation": false
    },
    "separate_all_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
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
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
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
      }
    },
    "shape_frozen_001": {
      "vs_native_depth_output": {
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
      "vs_original_native": {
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
      "vs_continued_native": {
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
      },
      "qualified_for_confirmation": false,
      "vs_coupled_depth_001": {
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
      "vs_separate_all_001": {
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
      }
    }
  },
  "positive_method_claim": false,
  "confidence_policy": "quantile",
  "reference_native_run": "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_t04_seed42_heldout_confirmation_v1"
}
```
