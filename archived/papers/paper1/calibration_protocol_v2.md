# Fresh calibration implementation and launch record

The corrected calibration jobs use the canonical undistorted RGB grids, with one new calibration solution per capture and image budget shared by both renderer tracks. Historical COLMAP/VGGT bundles are not reused. Runtime completion and coverage must be read from the new job outputs; submission alone is not an experimental result.

## Common camera and gauge policy

Both methods receive selected non-evaluation support plus every fixed validation/scoring RGB image. A positive-scale Umeyama Sim(3) aligns estimated camera centers into the frozen WRIVA normalized coordinate frame, using only successfully registered **non-evaluation support** identities. All camera rotations receive the same global rotation, and all camera centers receive the same scale, rotation and translation. This resolves a global coordinate gauge; it cannot repair per-camera calibration errors. Scoring/validation reference centers do not fit that alignment. Fewer than three support cameras, rank-one/collinear centers, non-finite centers, or invalid scales cause explicit failure.

The two renderer tracks use identical estimated cameras and calibration RGBs. Reconstruction trains on all registered available views. Held-out fitting excludes every designated validation/scoring image. Both use target-assisted calibration, so held-out results do not establish strictly target-unseen calibration.

## COLMAP

- `pycolmap==3.10.0`, CPU SIFT, exhaustive matching, incremental mapping.
- Eight CPU threads, maximum 8,192 SIFT features, first octave zero, feature image maximum dimension 1,600; current canonical images are smaller.
- Independent `PINHOLE` intrinsics per image, initialized by COLMAP's own focal heuristic. WRIVA intrinsics are not supplied to COLMAP after canonical preprocessing. Focal refinement follows the mapper defaults; principal-point refinement remains disabled. Distortion parameters cannot be introduced by PINHOLE cameras, and extra-parameter refinement is disabled.
- The largest registered component is selected without reference to rendering quality or scoring-image quality. All component sizes and mapper options are recorded.
- No sparse points initialize renderer geometry; renderer initialization remains a separate controlled choice.

The camera exporter converts COLMAP/OpenCV world-to-camera into Nerfstudio/OpenGL camera-to-world using `inverse(w2c) @ diag(1,-1,-1,1)`. Native image grids and zero-distortion coefficients remain unchanged. Camera registration failures remain visible in each export's `coverage.json`, with the original designated scoring identities and denominator.

## VGGT

- Torch `2.6.0+cu124` in the existing `ns2` environment; local VGGT checkout `/scratch/qzf7nj/vggt`, local pretrained checkpoint `/home/qzf7nj/.cache/torch/hub/checkpoints/model.pt`.
- Feedforward aggregator plus camera head, without depth, point, tracking, or bundle-adjustment stages. Unused heads are disabled and only their unused checkpoint keys are excluded; relevant weights load strictly.
- Every available image is processed jointly at 518×518 using the checkout's square black-padding and bicubic-resize loader. Padding coordinates are inverted per image, including portrait/landscape grids, to return predicted intrinsics to the unchanged native canonical grid.
- Aggregator arithmetic uses bfloat16 on A100; camera head and pose decoding use float32, following the checkout's `VGGT.forward` precision boundary. Only the last aggregator output is retained because the camera head consumes only that layer; this affects memory retention, not the attention computation or prediction rule.
- Input order, checkpoint SHA-256, relevant source hashes, git commit, torch/CUDA/GPU identifiers, memory peak, and runtime are recorded in completed output metadata.

This is a specifically defined **VGGT camera-head calibration pipeline**. It should not be called VGGT with bundle adjustment, nor conflated with the historical VGGT sparse-output pipeline.

## Numerical and protocol verification

Four tests pass:

1. A known positive Sim(3) is recovered to numerical precision; a deliberately corrupted scored target does not change fitted alignment. Camera orientations receive the expected global rotation, and inputs remain unchanged.
2. Collinear center configurations fail explicitly rather than silently selecting an arbitrary rotation.
3. Native intrinsics are recovered exactly from synthetic square-padding/resizing for portrait, landscape and odd-sized grids.
4. Track validation rejects scored views in held-out training and nonzero distortion; missing registered targets preserve designated coverage denominators and make an empty-scoring export non-runnable.

```bash
/home/qzf7nj/.conda/envs/ns2/bin/python -m unittest discover \
  -s wriva_work/scripts -p 'test_paper1_v2_calibrate.py' -v
```

## Submitted jobs

Submission receipts: `calibration_submissions_v2.json`.

| Pipeline | Slurm array | Tasks | Concurrency | Per-task allocation |
|---|---|---|---:|---|
| COLMAP | 21606511 | 0–5 | 2 | standard, 8 CPUs, 64 GB RAM, 4 h |
| VGGT t02 | 21606705 | 0–2 | 1 | supported Ampere GPU, 8 CPUs, 48 GB host RAM, 30 min |
| VGGT t04 memory probe | 21606706 | 3 | 1 | A6000/A40/A100 80 GB, 8 CPUs, 64 GB host RAM, 15 min |
| VGGT t04 remaining | 21606712 | 4–5 | 1 | same GPU policy, 8 CPUs, 64 GB host RAM, 30 min; after probe terminates |
| VGGT resource recovery | 21606890 | 0–5, conditional | 1 | A100 80 GB, 8 CPUs, 64 GB host RAM, 45 min |
| Recovery guard | 21606891 | single CPU task | 1 | cancels unnecessary GPU recovery tasks after primary jobs terminate |

Tasks 0/1/2 are t02 at 100/90/75; tasks 3/4/5 are t04 at 100/90/75. All arrays use account `torrey-group`. The initial A100-80-only array 21606512 was cancelled before execution because its queue estimate exceeded two days. Replacement arrays broaden compatible GPU choices without changing images, frame count, network computation, or resolution. An OOM or timeout must retain its failure record and trigger an explicit A100-80 retry; silent frame chunking or resolution changes are prohibited. The receipt's `vggt_dependency_job_ids` lists all current VGGT arrays.

Outputs are versioned below `/scratch/qzf7nj/wriva/paper1_v2/calibration/{scene}/{budget}/{colmap,vggt}`; an existing output is refused. Each completed solution exports `reconstruction` and `heldout` packs.

The remaining t04 budgets depend on **afterany** termination of the 100% probe, so a large-bundle memory failure cannot strand smaller independent budgets. A fixed recovery array and CPU guard provide durable handling if the interactive workspace ends. The guard cancels recovery tasks for completed primaries and arbitrary source/model bugs; only OOM, timeout or node failure receives a bounded A100-80 retry. The original failed directory remains intact, and the retry writes into sibling `vggt_a10080_retry`. A successful retry creates `recovery_pointer.json` in the primary directory with `selected_output` pointing to the retry root; the renderer launcher and calibration collector resolve this pointer. The shared `calibration_selected_paths.json` registry also records selections. Two resource-recovery tests passed, including rejection of arbitrary source bugs and preference for a completed primary.

Calibration collector job 21606772 now depends on afterany completion of COLMAP and every primary, recovery and guard job. The receipt includes the exact dependency list. Its outputs are `results_v2/calibration_status.json` and `results_v2/calibration_reference_discrepancies.csv`, containing original designated identities, missing flags, per-track coverage, WRIVA-relative pose discrepancies and source hashes. Reconstruction/held-out copies of one calibration are not treated as independent replicates.

Logs use `/scratch/qzf7nj/wriva/paper1_v2/logs/calibration_{pose}_{array}_{task}.{out,err,status.json}`. Each task records running/complete/failed status independently of calibration internals. The calibration directory records `calibration_started.json`, `calibration_complete.json` or `calibration_failed.json`, with traceback and scheduler identity on captured failures. Slurm accounting remains authoritative for external kills/time limits. No renderer training matrix was submitted by this calibration task.
