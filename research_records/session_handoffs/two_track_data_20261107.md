# B1 data, camera, exposure and split audit

Owner: `/root/data_audit`. Date: 7 November 2026. Status: **AUDIT COMPLETE;
DATA LOCK NOT READY**. Scope was read-only inspection of existing receipts plus
metadata/hash checks; no job submission, fit, GPU work, test rendering, root
edits, source edits or split freezing. Parent owns all release decisions.

## Evidence and checks completed

The source data root is
`/scratch/qzf7nj/wriva/fsgr_research/20261106_understanding_allocation_data_v1/`.
All six scene source directories exist, as do the two source archives. The U1
data manifest is `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/DATA_MANIFEST.json`.
Its eight referenced receipt files all exist and their recomputed SHA-256
digests match the manifest. This check covered the small receipts, not a new
full rehash of the 12 GB source archive or all image bytes.

Candidate split lists were loaded and checked against the candidate `N`:
their training, validation and test sets are pairwise disjoint and their union
has exactly `N` distinct filenames in all six scenes. Prior CPU receipts report
registered image availability, loader image-byte hashes and a deterministic
spatial FPS construction; I did not independently rerun those bulk checks.
Splits are marked `CANDIDATE_NOT_FROZEN`, not a released confirmatory protocol.

| Candidate scene | Train / validation / test | Source dimension audit | No-fit datamanager |
|---|---:|---|---|
| Mip-NeRF 360 bicycle | 166 / 9 / 19 | PASS | PASS_NO_FIT |
| Mip-NeRF 360 garden | 158 / 9 / 18 | PASS | PASS_NO_FIT |
| Mip-NeRF 360 room | 265 / 15 / 31 | PASS | PASS_NO_FIT |
| Tanks & Temples train | 256 / 15 / 30 | FAIL_DIMENSIONS | PASS_NO_FIT with candidate correction |
| Tanks & Temples truck | 214 / 12 / 25 | FAIL_DIMENSIONS | PASS_NO_FIT with candidate correction |
| Deep Blending playroom | 192 / 11 / 22 | PASS | PASS_NO_FIT |

The no-fit probe uses native source images, `downscale_factor=1` and camera
rescale 1.0. These values describe a provisional metadata probe, not a frozen
training resolution or evidence it fits the per-job GPU budget. It did not
fetch training RGB batches, train, extract teacher features, render, evaluate
or exercise actual CUDA behavior. The candidate mask slicing prototype passed
all six after an earlier failed mask audit; it is not integrated proof for the
new B1/B2 training harness.

## Unresolved gate 1: Tanks & Temples camera scaling

The train COLMAP camera metadata is 1959×1090 while its source images are
980×545. Truck is 1957×1091 versus 979×546. A separate, versioned no-fit probe
scales `fx,cx` by image-width/camera-width and `fy,cy` by image-height/camera-
height, sets camera dimensions to the image dimensions, and does not resample
images. It parses the scenes and points successfully. The uncorrected mismatch
and the derived camera hashes are preserved in `DIMENSIONS_AUDIT.json` and
`CAMERA_SCALE_PROBE.json`; the correction is marked
`PROSPECTIVE_PROBE_NOT_RELEASED`.

The upstream image resize origin/filter is not established. The alternative
half-pixel principal-point convention differs by roughly 0.25 pixels in x/y
for both scenes. A metadata parser PASS does not establish which convention
generated the images or prove geometric alignment. Do not silently approve or
apply a correction. Before fitting, pin a defensible convention and provenance,
audit camera/image coordinate transforms in the actual trainer, record the
remaining uncertainty, and use the identical frozen recipe for paired arms.
If source provenance cannot resolve the convention, a master must decide whether
the documented uncertainty meets B1's camera gate or constitutes a data gap;
this audit does not make that decision or select by quality.

## Unresolved gate 2: exposure and actual split enforcement

Supplied COLMAP registers the candidate held-out images. Their RGB is therefore
used in camera registration: this is **target-assisted calibration**, even
when renderer training excludes the image. Sparse SfM initialization comes
from the supplied reconstruction; its exact upstream point-cloud construction
and RGB exposure are not independently reproduced. Separate these exposures:

1. Renderer training: prospective train IDs only; real fitting-harness mask
   enforcement and image batch/camera identity remain unverified.
2. Teacher context: confirmation extraction has not been generated or audited;
   it must use train IDs only and exclude all validation/test RGB as specified.
3. Camera calibration: supplied all-image COLMAP, explicitly target-assisted.
4. Initial point cloud: supplied SfM points; upstream construction exposure
   remains unverified and must be disclosed rather than asserted train-only.

Existing original *discovery* attention caches have a separate provenance audit:
85 t02 and 255 t04 training RGB hashes matched, with four distinct fitting
images per teacher context and no overlap with the recorded validation or
reporting-test stems. This is not confirmation-scene teacher extraction and
does not settle calibration exposure. Original caches are saliency-only, not
feature-token caches; live matched-GT feature binding needs its own checks.

The derived paired-growth guide audit had **zero entries covered** because of
`/scratch` versus `/sfs/weka` path spelling. Its process-level PASS must not be
treated as proof that derived guides were verified. Resolve actual paths and
check required guide IDs, bytes and context membership explicitly in the new
versioned B1 workflow. Pin the final teacher model/config weights and transforms.

## Next concrete B1 actions

1. Freeze the candidate scene and view-ID files only after confirming exact
   registered filenames and deterministic FPS receipt against the source data.
   Hash split files, images actually used at the fixed resolution, camera files,
   sparse points and source archive references. Preserve all original receipts.
2. Resolve or explicitly bound the two camera scaling conventions, documenting
   source/derived intrinsics and coordinate conventions. Pin the actual image
   resolution, scaling, masks, camera policy and initialization for all arms.
3. Integrate split IDs into the actual data manager/trainer, then verify first
   fetched train/validation/test batches, camera IDs, image-to-camera mapping,
   masks and exclusion of held-out RGB from fitting. Use CPU bookkeeping on a
   verified Slurm partition for bulk operations, as required by root PLAN.
4. Specify and audit per-scene train-only teacher context and feature/cache
   provenance; resolve the derived-guide alias coverage gap. Freeze an exposure
   matrix separately for training, teacher context, calibration and initialization.
5. Construct a versioned B1 data lock referencing exact checked hashes and an
   explicit camera/exposure decision. Feed the result to the master; B2 GPU
   correctness probes need the complete B1 decision, and scientific fits require
   their own subsequent correctness release. No quality-guided substitution.

The old U1 original mask audit job 22555280 exited 0 but contained six scene
errors; its versioned recovery 22555359 passed. Preserve both and the fact that
the old U1 recovery was consumed. A new phase must not rewrite that history.

## Running jobs, limits and handoff

This worker submitted no jobs and did not check the live scheduler; parent owns
the current global scheduler inventory. Old status notes report no active study
jobs at their respective observation times and cannot establish current state.
The master must inspect `squeue` and `sacct -X` before any submission. The
data gate remains open; no B1 PASS, B2 release, scene replacement, source
modification or new scientific conclusion is authorized by this handoff.
