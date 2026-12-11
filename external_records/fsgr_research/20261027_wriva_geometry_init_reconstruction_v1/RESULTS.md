# Training-prior Gaussian initialization controls

Native Gaussian initialization controls; no feature or geometry loss. Validation only; no reporting-test selection.

| Arm | DreamSim | PSNR | SSIM | LPIPS | Final Gaussians |
|---|---:|---:|---:|---:|---:|
| native_rgb | 0.17728330 | 22.5420 | 0.692004 | 0.387124 | 848371 |
| prior_geometry | 0.31093389 | 20.3709 | 0.636494 | 0.489776 | 737512 |
| prior_geometry_rgb | 0.28894041 | 20.8328 | 0.640116 | 0.488315 | 710009 |

Status: complete_validation_discovery

Geometric and color initialization are conventional controls, not a new FSGR architecture or a quality claim without fixed-setting replication. Counts and updates are matched initially; native density control can change final counts.

```json
{
  "status": "complete_validation_discovery",
  "arms": {
    "native_rgb": {
      "status": "complete",
      "aggregate": {
        "psnr": 22.541973114013672,
        "ssim": 0.6920044302940369,
        "lpips": 0.3871236026287079,
        "dreamsim": 0.1772832989692688,
        "dreamsim_std": 0.2555931894233031,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "native_rgb",
        "canary": false,
        "iterations": 30000,
        "initialization": {
          "initial_count": 50000,
          "native_parameter_sha256": {
            "features_dc": "3b9532c2e0055017f4533a0ca9e2d126369efbc2378ad74709de7f0a2391376a",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "6c1cd497b0d4b7b882de15820e8b3f0dadba4cdab325efa07bd84f2b285a9654",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "9f934428ca1c9d6a8750cdbc71027f2f6d752a5a8dddd43866f9ae989c608dc6"
          },
          "initialized_parameter_sha256": {
            "features_dc": "3b9532c2e0055017f4533a0ca9e2d126369efbc2378ad74709de7f0a2391376a",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "6c1cd497b0d4b7b882de15820e8b3f0dadba4cdab325efa07bd84f2b285a9654",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "9f934428ca1c9d6a8750cdbc71027f2f6d752a5a8dddd43866f9ae989c608dc6"
          },
          "changed_groups": []
        },
        "coordinates": {
          "training_stems": [
            "image_000001",
            "image_000002",
            "image_000003",
            "image_000004",
            "image_000005",
            "image_000006",
            "image_000007",
            "image_000008",
            "image_000009",
            "image_000010",
            "image_000011",
            "image_000012",
            "image_000013",
            "image_000014",
            "image_000015",
            "image_000016",
            "image_000017",
            "image_000018",
            "image_000019",
            "image_000020",
            "image_000021",
            "image_000022",
            "image_000023",
            "image_000024",
            "image_000025",
            "image_000026",
            "image_000027",
            "image_000028",
            "image_000029",
            "image_000030",
            "image_000031",
            "image_000032",
            "image_000033",
            "image_000034",
            "image_000035",
            "image_000036",
            "image_000037",
            "image_000038",
            "image_000039",
            "image_000040",
            "image_000041",
            "image_000042",
            "image_000043",
            "image_000044",
            "image_000045",
            "image_000046",
            "image_000047",
            "image_000048",
            "image_000049",
            "image_000050",
            "image_000051",
            "image_000052",
            "image_000053",
            "image_000054",
            "image_000055",
            "image_000056",
            "image_000057",
            "image_000058",
            "image_000059",
            "image_000060",
            "image_000061",
            "image_000062",
            "image_000063",
            "image_000064",
            "image_000065",
            "image_000066",
            "image_000067",
            "image_000068",
            "image_000069",
            "image_000070",
            "image_000071",
            "image_000072",
            "image_000073",
            "image_000074",
            "image_000075",
            "image_000076",
            "image_000077",
            "image_000078",
            "image_000079",
            "image_000080",
            "image_000081",
            "image_000082",
            "image_000083",
            "image_000084",
            "image_000085",
            "image_000086",
            "image_000087",
            "image_000088",
            "image_000089",
            "image_000090",
            "image_000091",
            "image_000092",
            "image_000093",
            "image_000094",
            "image_000095",
            "image_000096",
            "image_000097",
            "image_000098",
            "image_000099",
            "image_000100"
          ],
          "pose_max_absolute_error": 2.979275659509284e-08,
          "training_only": true
        },
        "final_count": 848371,
        "reporting_test_scored": false,
        "geometry_loss": false,
        "feature_loss": false,
        "output_depth_during_training": false,
        "input_sha256": {
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/consistent_training_points.npz": "f06c9131909d206b0cb5801e8e26ab33c7ca2f0f75ffd97237c12dad66e70813",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/RESULTS.json": "7c4b1990675b79ba3112456b44f67cfefd07ade8cfc8c32c844a264e5fe8f54c",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/probe.py": "872d88b7f5cc6747c1f643078fc55e7bef2c52b4c639ea4f94aabfa171806a3b",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/recovery/20261027_splat_ninja_v1/training/t02_100_reconstruction_wriva_splatfacto_seed42/initialization.json": "d11b41f326be20d15d5f2a64d1f0b9e093f07948d0d5e13e133c531c4cf866c0",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_reconstruction_v1/depth_cache/index.json": "d996cd2d57665cf30932aa0c2532ac2b42d7bd38189578ba9f07a44d0f34785c",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/splits/t02/reconstruction/100/transforms.json": "78ce4efd7ba43c19da9c6d9ffc101c87318cd4b62d144b01033771dd1e944e9a"
        },
        "source_sha256": {
          "full.sh": "d80589482ee04c7988478ff8a0a7789ee7b9e6a2b0b7736cc6fa5f30149b7446",
          "canary.sh": "47387310df0bae772f3191b5f31b3b1b9b6466310a85f6a4bc11fdb9b94d0319",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "scripts/paper1_v2_run.py": "26a94212b8768da54e92a2603295a77a40e2b3034cbe9c7a8b2cdfad4db0e661",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_geometry_initialization.py": "d39ac72824b584eb8db370d4374c891b87b9c6e61f9530bd2164f7640fd50d91",
          "scripts/verify.py": "5725127538998b500405506cecd4008f8d9982a5a78a6ff9717baa73ff8103a9",
          "scripts/collect_geometry_initialization.py": "e50b9cf0050c4938eed4ed9faca9f4dbfdcac975b4f6214f4ebeb7359d6d14f3"
        }
      }
    },
    "prior_geometry": {
      "status": "complete",
      "aggregate": {
        "psnr": 20.370939636230467,
        "ssim": 0.6364938497543335,
        "lpips": 0.4897760093212128,
        "dreamsim": 0.3109338879585266,
        "dreamsim_std": 0.2950621153637896,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "prior_geometry",
        "canary": false,
        "iterations": 30000,
        "initialization": {
          "native_parameter_sha256": {
            "features_dc": "3b9532c2e0055017f4533a0ca9e2d126369efbc2378ad74709de7f0a2391376a",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "6c1cd497b0d4b7b882de15820e8b3f0dadba4cdab325efa07bd84f2b285a9654",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "9f934428ca1c9d6a8750cdbc71027f2f6d752a5a8dddd43866f9ae989c608dc6"
          },
          "initialized_parameter_sha256": {
            "features_dc": "3b9532c2e0055017f4533a0ca9e2d126369efbc2378ad74709de7f0a2391376a",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "91726aab48b61fae5fb72cf9576427bc43bded99dbf3e54237088531944ac0ce",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "e2b14dee6875734927046ea077c4de6a0655fa5f43ea80395e28fc9158fc3609"
          },
          "changed_groups": [
            "means",
            "scales"
          ],
          "initial_count": 50000,
          "source_points": 59652,
          "selected_indices_sha256": "dabf9da05af66b4f420d1dfd0a80c719e543c78c4e68f4ecf06c7013a42c8b53",
          "seed": 42,
          "use_colors": false
        },
        "coordinates": {
          "training_stems": [
            "image_000001",
            "image_000002",
            "image_000003",
            "image_000004",
            "image_000005",
            "image_000006",
            "image_000007",
            "image_000008",
            "image_000009",
            "image_000010",
            "image_000011",
            "image_000012",
            "image_000013",
            "image_000014",
            "image_000015",
            "image_000016",
            "image_000017",
            "image_000018",
            "image_000019",
            "image_000020",
            "image_000021",
            "image_000022",
            "image_000023",
            "image_000024",
            "image_000025",
            "image_000026",
            "image_000027",
            "image_000028",
            "image_000029",
            "image_000030",
            "image_000031",
            "image_000032",
            "image_000033",
            "image_000034",
            "image_000035",
            "image_000036",
            "image_000037",
            "image_000038",
            "image_000039",
            "image_000040",
            "image_000041",
            "image_000042",
            "image_000043",
            "image_000044",
            "image_000045",
            "image_000046",
            "image_000047",
            "image_000048",
            "image_000049",
            "image_000050",
            "image_000051",
            "image_000052",
            "image_000053",
            "image_000054",
            "image_000055",
            "image_000056",
            "image_000057",
            "image_000058",
            "image_000059",
            "image_000060",
            "image_000061",
            "image_000062",
            "image_000063",
            "image_000064",
            "image_000065",
            "image_000066",
            "image_000067",
            "image_000068",
            "image_000069",
            "image_000070",
            "image_000071",
            "image_000072",
            "image_000073",
            "image_000074",
            "image_000075",
            "image_000076",
            "image_000077",
            "image_000078",
            "image_000079",
            "image_000080",
            "image_000081",
            "image_000082",
            "image_000083",
            "image_000084",
            "image_000085",
            "image_000086",
            "image_000087",
            "image_000088",
            "image_000089",
            "image_000090",
            "image_000091",
            "image_000092",
            "image_000093",
            "image_000094",
            "image_000095",
            "image_000096",
            "image_000097",
            "image_000098",
            "image_000099",
            "image_000100"
          ],
          "pose_max_absolute_error": 2.979275659509284e-08,
          "training_only": true
        },
        "final_count": 737512,
        "reporting_test_scored": false,
        "geometry_loss": false,
        "feature_loss": false,
        "output_depth_during_training": false,
        "input_sha256": {
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/consistent_training_points.npz": "f06c9131909d206b0cb5801e8e26ab33c7ca2f0f75ffd97237c12dad66e70813",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/RESULTS.json": "7c4b1990675b79ba3112456b44f67cfefd07ade8cfc8c32c844a264e5fe8f54c",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/probe.py": "872d88b7f5cc6747c1f643078fc55e7bef2c52b4c639ea4f94aabfa171806a3b",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/recovery/20261027_splat_ninja_v1/training/t02_100_reconstruction_wriva_splatfacto_seed42/initialization.json": "d11b41f326be20d15d5f2a64d1f0b9e093f07948d0d5e13e133c531c4cf866c0",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_reconstruction_v1/depth_cache/index.json": "d996cd2d57665cf30932aa0c2532ac2b42d7bd38189578ba9f07a44d0f34785c",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/splits/t02/reconstruction/100/transforms.json": "78ce4efd7ba43c19da9c6d9ffc101c87318cd4b62d144b01033771dd1e944e9a"
        },
        "source_sha256": {
          "full.sh": "d80589482ee04c7988478ff8a0a7789ee7b9e6a2b0b7736cc6fa5f30149b7446",
          "canary.sh": "47387310df0bae772f3191b5f31b3b1b9b6466310a85f6a4bc11fdb9b94d0319",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "scripts/paper1_v2_run.py": "26a94212b8768da54e92a2603295a77a40e2b3034cbe9c7a8b2cdfad4db0e661",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_geometry_initialization.py": "d39ac72824b584eb8db370d4374c891b87b9c6e61f9530bd2164f7640fd50d91",
          "scripts/verify.py": "5725127538998b500405506cecd4008f8d9982a5a78a6ff9717baa73ff8103a9",
          "scripts/collect_geometry_initialization.py": "e50b9cf0050c4938eed4ed9faca9f4dbfdcac975b4f6214f4ebeb7359d6d14f3"
        }
      }
    },
    "prior_geometry_rgb": {
      "status": "complete",
      "aggregate": {
        "psnr": 20.832823944091796,
        "ssim": 0.6401158332824707,
        "lpips": 0.48831499814987184,
        "dreamsim": 0.28894040584564207,
        "dreamsim_std": 0.2641767009166928,
        "dreamsim_type": "open_clip_vitb32",
        "dreamsim_version": "0.2.1"
      },
      "audit": {
        "arm": "prior_geometry_rgb",
        "canary": false,
        "iterations": 30000,
        "initialization": {
          "native_parameter_sha256": {
            "features_dc": "3b9532c2e0055017f4533a0ca9e2d126369efbc2378ad74709de7f0a2391376a",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "6c1cd497b0d4b7b882de15820e8b3f0dadba4cdab325efa07bd84f2b285a9654",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "9f934428ca1c9d6a8750cdbc71027f2f6d752a5a8dddd43866f9ae989c608dc6"
          },
          "initialized_parameter_sha256": {
            "features_dc": "6c06ac86d28572635e25bd77ce9425912b5b4feac42a791a894b002fedcc91c8",
            "features_rest": "177ffe9ef4bc54e6880afccabfbdb0273a15b89c0e663eabeeb8e9cda211f21f",
            "means": "91726aab48b61fae5fb72cf9576427bc43bded99dbf3e54237088531944ac0ce",
            "opacities": "8ef55956261c313a626093eb6156defff47ea10cf598c1b5659fcf28ad308762",
            "quats": "37d5dd55cb26e57ef14a540d8296c4c79ecd0316c0aa4676cc1777480c34fb0b",
            "scales": "e2b14dee6875734927046ea077c4de6a0655fa5f43ea80395e28fc9158fc3609"
          },
          "changed_groups": [
            "features_dc",
            "means",
            "scales"
          ],
          "initial_count": 50000,
          "source_points": 59652,
          "selected_indices_sha256": "dabf9da05af66b4f420d1dfd0a80c719e543c78c4e68f4ecf06c7013a42c8b53",
          "seed": 42,
          "use_colors": true
        },
        "coordinates": {
          "training_stems": [
            "image_000001",
            "image_000002",
            "image_000003",
            "image_000004",
            "image_000005",
            "image_000006",
            "image_000007",
            "image_000008",
            "image_000009",
            "image_000010",
            "image_000011",
            "image_000012",
            "image_000013",
            "image_000014",
            "image_000015",
            "image_000016",
            "image_000017",
            "image_000018",
            "image_000019",
            "image_000020",
            "image_000021",
            "image_000022",
            "image_000023",
            "image_000024",
            "image_000025",
            "image_000026",
            "image_000027",
            "image_000028",
            "image_000029",
            "image_000030",
            "image_000031",
            "image_000032",
            "image_000033",
            "image_000034",
            "image_000035",
            "image_000036",
            "image_000037",
            "image_000038",
            "image_000039",
            "image_000040",
            "image_000041",
            "image_000042",
            "image_000043",
            "image_000044",
            "image_000045",
            "image_000046",
            "image_000047",
            "image_000048",
            "image_000049",
            "image_000050",
            "image_000051",
            "image_000052",
            "image_000053",
            "image_000054",
            "image_000055",
            "image_000056",
            "image_000057",
            "image_000058",
            "image_000059",
            "image_000060",
            "image_000061",
            "image_000062",
            "image_000063",
            "image_000064",
            "image_000065",
            "image_000066",
            "image_000067",
            "image_000068",
            "image_000069",
            "image_000070",
            "image_000071",
            "image_000072",
            "image_000073",
            "image_000074",
            "image_000075",
            "image_000076",
            "image_000077",
            "image_000078",
            "image_000079",
            "image_000080",
            "image_000081",
            "image_000082",
            "image_000083",
            "image_000084",
            "image_000085",
            "image_000086",
            "image_000087",
            "image_000088",
            "image_000089",
            "image_000090",
            "image_000091",
            "image_000092",
            "image_000093",
            "image_000094",
            "image_000095",
            "image_000096",
            "image_000097",
            "image_000098",
            "image_000099",
            "image_000100"
          ],
          "pose_max_absolute_error": 2.979275659509284e-08,
          "training_only": true
        },
        "final_count": 710009,
        "reporting_test_scored": false,
        "geometry_loss": false,
        "feature_loss": false,
        "output_depth_during_training": false,
        "input_sha256": {
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/consistent_training_points.npz": "f06c9131909d206b0cb5801e8e26ab33c7ca2f0f75ffd97237c12dad66e70813",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/reconstruction/RESULTS.json": "7c4b1990675b79ba3112456b44f67cfefd07ade8cfc8c32c844a264e5fe8f54c",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_training_depth_consistency_v1/probe.py": "872d88b7f5cc6747c1f643078fc55e7bef2c52b4c639ea4f94aabfa171806a3b",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/recovery/20261027_splat_ninja_v1/training/t02_100_reconstruction_wriva_splatfacto_seed42/initialization.json": "d11b41f326be20d15d5f2a64d1f0b9e093f07948d0d5e13e133c531c4cf866c0",
          "/sfs/weka/scratch/qzf7nj/wriva/fsgr_research/20261027_wriva_depth_reconstruction_v1/depth_cache/index.json": "d996cd2d57665cf30932aa0c2532ac2b42d7bd38189578ba9f07a44d0f34785c",
          "/sfs/weka/scratch/qzf7nj/wriva/paper1_v2/splits/t02/reconstruction/100/transforms.json": "78ce4efd7ba43c19da9c6d9ffc101c87318cd4b62d144b01033771dd1e944e9a"
        },
        "source_sha256": {
          "full.sh": "d80589482ee04c7988478ff8a0a7789ee7b9e6a2b0b7736cc6fa5f30149b7446",
          "canary.sh": "47387310df0bae772f3191b5f31b3b1b9b6466310a85f6a4bc11fdb9b94d0319",
          "python/fsgr/feature_extraction.py": "acb70fb75001a2b294411568330bc43c745c3275e7370c4655b2fdfa17268f12",
          "python/fsgr/residual_guidance.py": "cdffcca472bd629caee6ef665b0f4309fbcc70a2164be3258f6f4ffc9ca6c1f8",
          "python/fsgr/model.py": "853439ccf8b2856e51cd0057d38e86c6f4ec94cf1851c582ec48a4a8653bef6c",
          "python/fsgr/depth_guidance.py": "af8a3383137ac3a89511541e6ab4ecb21a8868853716c03f6d0a32943c041549",
          "python/fsgr/perceptual_objectives.py": "200d12a188b877f97de5b687a70aa0df29519f75ffcef6dc409a7825108159e0",
          "python/fsgr/method_config.py": "23350650f23d575dba08e7a8f7fa87aa907d0099061cb0d4dd6b360f3b7ae5b5",
          "python/fsgr/losses.py": "f53fed294b84f06d72c5675cb5ca565329d9b3b4d4ff9f88e67861d2c4e848d4",
          "python/fsgr/vggt_backbone.py": "07dacb545ce0ee916762c1aad3c3a10ecd7c3f60a5e32e22336e48bae1ec3306",
          "python/fsgr/__init__.py": "5c32cc87ef9677b96f52953e21ff02faddd9c4312bb827950150a801ff1d5b4a",
          "python/fsgr/precompute_features.py": "b74811c7fa16a3891c5923060a4ee774f40674ac5c9a4a17f2619b0dcde5ba97",
          "python/fsgr/feature_steered_strategy.py": "425487fc9f286037e04cfb843508717d91b711763f9b3aeb67d2020c935d047b",
          "python/fsgr/feature_cache.py": "be2d66fdfb3b002016b4bf0e5f73667afc4ee67e86cad23517832525532b11e8",
          "python/fsgr/config.py": "7f061be1f71f030dc2fc2af1b26e4174e1c4dbe66705d779907f9d1d2146bdd0",
          "python/fsgr/research/spatial.py": "48acd755ac288dee32f46b3e6124da987293f4e06e91eda7abe180b8297a4c5c",
          "python/fsgr/research/pilot.py": "674e714434fa417c4092c39c563fa47c6d58e3596f93bb6ffb2c0fae7c895cfd",
          "python/fsgr/research/appearance.py": "fff0bfc702c14b38ba169015e3c6b95d1620281cab9cc44b71ed1306b368b6a2",
          "python/fsgr/research/rendering.py": "316c3158c13949bb0adf00910fb3aeceda941c936d55f97f8bc9022c7835dd00",
          "python/fsgr/research/depth_geometry.py": "0b536bf132a31e1c7e992a215a9a1efad6ab06658ed19d0655da1d56bdce6ddb",
          "python/fsgr/research/depth_rendering.py": "9b3adc88fe5a41cdecc6518b0a5ee1bbf4b973ddd4eacf344da9c46113cbe5bf",
          "python/fsgr/research/guide_maps.py": "e4ae52930edb9fb141d3ffa791491609a648841d3353cdf1e23b19e1e91a21a9",
          "python/fsgr/research/controls.py": "30cc84e2388be584fe81d0a39f58d2d132e6d498852102046aaeea149c354afa",
          "python/fsgr/research/__init__.py": "340e47f743462895aafcb887f6c73ca56a8a57ac07e7004ae5416c199b595865",
          "python/fsgr/research/geometry_initialization.py": "bfe56f9b6e3a36d81f10fb0be6111f83ac9eb2cdf09f7dc41784cf3f9efd4dab",
          "python/fsgr/research/footprint.py": "46fb53ffaa78d1edbf5d86244cb3f60d470f5e130c2b5a081ffac1aca1355e3a",
          "python/fsgr/standalone/data.py": "ba04bace2b71d29a74350b726a7fcf20c1ff2f8ec1ea5010824ee67b6d2eb9ed",
          "python/fsgr/standalone/__init__.py": "985a5fed7f59667c6450b686a153209c4e17ce760aae427f30c9c3bc972cce4c",
          "python/fsgr/standalone/train_standalone.py": "cf61a697ddf5f5ee61035756a66142c2371e5acd9ebce7a49c6c539f380b2789",
          "python/fsgr/standalone/render_standalone.py": "73af3afb0c207df803f090a6f5afec5a83fbd436e90800947ec8aeb919b70e69",
          "scripts/paper1_v2_run.py": "26a94212b8768da54e92a2603295a77a40e2b3034cbe9c7a8b2cdfad4db0e661",
          "scripts/collect_evidence_revision.py": "0fbc12c3643e20fba08152a87a4a33ec2ff7046beb8735967d13b55dab37e8b5",
          "scripts/validate_depth_control.py": "8e865fa45d527bc805411addc1003f3086fa79d66b95c730625dd8e5320662a2",
          "scripts/paper1_v2_dreamsim.py": "e238721428019244a602c1238fc54fa128a9dc12636ce4e72436ff207085d622",
          "scripts/run_geometry_initialization.py": "d39ac72824b584eb8db370d4374c891b87b9c6e61f9530bd2164f7640fd50d91",
          "scripts/verify.py": "5725127538998b500405506cecd4008f8d9982a5a78a6ff9717baa73ff8103a9",
          "scripts/collect_geometry_initialization.py": "e50b9cf0050c4938eed4ed9faca9f4dbfdcac975b4f6214f4ebeb7359d6d14f3"
        }
      }
    }
  },
  "comparisons": {
    "prior_geometry": {
      "fresh_native_rgb": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.003508150577545166
          },
          {
            "image": "image_000050",
            "change": 0.045809268951416016
          },
          {
            "image": "image_000055",
            "change": 0.664171576499939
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
            "change": 0.06599056720733643
          },
          {
            "image": "image_000055",
            "change": 0.6611404418945312
          },
          {
            "image": "image_000061",
            "change": 0.5995620489120483
          }
        ],
        "pass_gate": false
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.2,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0026047825813293457
          },
          {
            "image": "image_000050",
            "change": 0.03732872009277344
          },
          {
            "image": "image_000055",
            "change": 0.6554336547851562
          },
          {
            "image": "image_000061",
            "change": 0.6109564304351807
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false
    },
    "prior_geometry_rgb": {
      "fresh_native_rgb": {
        "mean_improved": false,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0066075921058654785
          },
          {
            "image": "image_000050",
            "change": 0.05198931694030762
          },
          {
            "image": "image_000055",
            "change": 0.5550357103347778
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
            "change": 0.07217061519622803
          },
          {
            "image": "image_000055",
            "change": 0.5520045757293701
          },
          {
            "image": "image_000061",
            "change": 0.5866350531578064
          }
        ],
        "pass_gate": false
      },
      "stronger_native_33k": {
        "mean_improved": false,
        "fraction_not_worse": 0.2,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.005704224109649658
          },
          {
            "image": "image_000050",
            "change": 0.04350876808166504
          },
          {
            "image": "image_000055",
            "change": 0.5462977886199951
          },
          {
            "image": "image_000061",
            "change": 0.5980294346809387
          }
        ],
        "pass_gate": false
      },
      "qualified_for_confirmation": false,
      "vs_geometry_without_color": {
        "mean_improved": true,
        "fraction_not_worse": 0.4,
        "large_regressions": [
          {
            "image": "image_000020",
            "change": 0.0030994415283203125
          },
          {
            "image": "image_000076",
            "change": 0.0028159618377685547
          }
        ],
        "pass_gate": false
      }
    }
  },
  "positive_fsgr_claim": false,
  "scope": "Native Gaussian initialization controls; no feature or geometry loss. Validation only; no reporting-test selection."
}
```
