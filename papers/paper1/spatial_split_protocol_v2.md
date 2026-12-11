# Frozen spatial protocol and scene inventory, 19 October 2026

The old nested packs reduce their non-evaluation pool by lexicographic prefix. They are nested, but they are **not spatially distributed**. The new version below corrects that distinction without modifying historical packs.

## Available captures and restoration

The currently recoverable raw-pixel exports contain two captures:

| Capture | Original WRIVA tag | Input RGBs | Reference camera x/y/z span (m) | Center diameter (m) |
|---|---|---:|---|---:|
| t02 | `t02_v01_s00_r08_CameraModels_A01` | 100 | 33.30 / 43.27 / 1.16 | 52.42 |
| t04 | `t04_v01_s00_r06_VaryingAltitudes_A01` | 300 | 200.13 / 229.36 / 5.23 | 269.01 |

These are two captures of **one site, A01 (JHU/APL)**. Their different camera coverage provides capture diversity, not independent-site replication. In particular, the surviving input-only t04 camera centers have a vertical span of 5.23 m; its `VaryingAltitudes` category name alone does not establish that an altitude intervention has been performed on this input pool. Original reference images and metadata would be needed to recover the complete category design.

The full historical download is no longer present in the searched locations. `PROGRESS_STATUS.md:5–16` records raw camera-models, image-resolution, reconstructed-area and related archives under `/scratch/qzf7nj/wriva/tier1`; the directory currently contains only a download-link text file. Historical t04_v01_s02 source/export paths in `ssas/README.md` are absent. Bounded directory searches covered `/scratch/qzf7nj` to depth six, archive/metadata files to depth eight, home directories to depth six, all WRIVA symlink targets, the data symlink, and the empty literal `$ WRIVA_DIR` directory. `/scratch` and `/sfs/weka/scratch` resolve to the same storage. Referenced project/group roots contain no task-specific WRIVA path. This is evidence that the documented raw download is missing; it does not prove that no backup exists elsewhere.

The [official WRIVA landing page](https://ieee-dataport.org/open-access/wriva-public-data), fetched successfully on 19 October, lists the original theme archives. It states that open-access files require a logged-in free IEEE account, with no IEEE membership required. Anonymous archive HEAD requests returned HTTP 403. No authenticated browser session or credentials were accessed. Old dated signed links cannot restore the data.

The varying-altitudes archive is listed as 27.62 GB and is a useful restoration target. The official site mapping identifies A05/A06/A08 as MUTC and M07 as MATF1, independent of A01. [Daruna et al., Table I](https://arxiv.org/html/2608.29211v1#S4.T1) identifies t04_v05 and t04_v10 as flooded-village and trailer-park captures. These are candidates to inspect after restoration, **not captures that have been recovered or trained**. Camera-models and reconstructed-area archives are listed as 5.08 GB and 5.47 GB, respectively; their independent-site contents cannot be established from the anonymous catalog alone.

`scene_inventory_v2.json` records the sixteen surviving export packs, image availability, origins, and missing historical category directories. No signed URLs or credentials are included in the publication artifacts.

## Sampling rule

All methods use one source-independent master split per capture, derived solely from WRIVA reference camera geometry. Canonical source images and their camera matrices are prepared once before any split or calibration inference.

1. Sort frame identities lexicographically. Select `floor(0.10 N)` scoring views using farthest-point sampling (FPS) on all reference cameras.
2. Select `floor(0.05 N)` validation views using FPS on the remaining cameras.
3. Freeze the remaining 85% as the non-evaluation training pool. Compute a fresh FPS ordering on that pool alone, then take its first `ceil(0.75 M)`, `ceil(0.90 M)`, and `M` entries for the nested 75/90/100 subsets.

For two cameras, FPS distance is

`sqrt((||center_i - center_j|| / D)^2 + (SO(3)_angle(R_i, R_j) / pi)^2)`,

where `D` is the center diameter of the current selection pool. Position and full orientation, including roll, have equal normalized weights. Each FPS ordering starts at the camera whose center is farthest from the pool mean center. Exact ties use the lexicographically first filename. There is no sampling RNG. The known canonical similarity transform is inverted when reporting physical distances; the normalized camera matrices used by training remain unchanged.

FPS spreads selected cameras across position and viewing orientation, but it does not guarantee exact preservation of a convex hull or of every visibility condition. The manifests report realized coverage rather than asserting equal support by construction. Camera positions and orientations are sampling metadata; geometry-dependent sampling does not use rendered quality or any method's estimated poses.

## Two explicitly named renderer tracks

The **primary reconstruction track** includes every fixed scoring and validation image in renderer training at every budget, as intended by the study. Its metrics quantify fitted scene recreation at designated views. They cannot demonstrate performance on renderer-unseen views.

The **held-out supporting track** excludes those same fixed images from renderer training. Both tracks share **exactly the same calibration image union** for each capture/budget: selected non-evaluation pool plus all fixed validation/scoring views. Thus the held-out track is renderer holdout with target-assisted calibration. It is not strict training-only camera calibration.

| Capture | Budget | Selected non-evaluation pool | Validation | Fixed scoring views | Reconstruction train / calibration union | Held-out renderer train |
|---|---:|---:|---:|---:|---:|---:|
| t02 | 100 | 85 | 5 | 10 | 100 | 85 |
| t02 | 90 | 77 | 5 | 10 | 92 | 77 |
| t02 | 75 | 64 | 5 | 10 | 79 | 64 |
| t04 | 100 | 255 | 15 | 30 | 300 | 255 |
| t04 | 90 | 230 | 15 | 30 | 275 | 230 |
| t04 | 75 | 192 | 15 | 30 | 237 | 192 |

The percentages refer to the non-evaluation pool, not total reconstruction images. Validation views in reconstruction are also training views and must not be described as an independent generalization set. Fixed final iterations, rather than evaluation-based checkpoint tuning, should determine primary checkpoints.

All pose sources must receive identical canonical RGB images and calibration identities within a budget, and both renderer tracks reuse that calibration result. A missing registered target remains in the designated scoring denominator and must be counted as unavailable. Quality metrics conditioned on successful registration require their own explicit coverage denominator; changing the scored set silently is prohibited.

## Quantified support improvement

For a diagnostic prefix selection of the **same new master pool**, the maximum distance from a pool camera to its nearest selected camera is:

| Capture | Budget | Spatial selection, max nearest position (m) | Prefix control, max nearest position (m) |
|---|---:|---:|---:|
| t02 | 90 | 0.715 | 1.484 |
| t02 | 75 | 1.730 | 8.156 |
| t04 | 90 | 2.824 | 4.842 |
| t04 | 75 | 5.137 | 13.378 |

These are reference camera coverage measurements, not rendering results or comparisons against historical target sets. `figures/spatial_splits_v2.png` and `.pdf` show the master, spatial subset, and same-pool prefix diagnostic. The historical contiguous/interleaved results remain separate split-topology experiments. The v2 scored identities differ from the historical tail split, so pilot and v2 aggregate scores must not be subtracted as paired effects.

## Artifact interface and checks

Scratch packs are `/scratch/qzf7nj/wriva/paper1_v2/splits/{t02,t04}/{reconstruction,heldout}/{100,90,75}`. Each contains explicit `transforms.json` filename lists, per-split transforms, immutable source-image symlinks, and `split_manifest_paper1_v2.json`. The manifest has `calibration_filenames`, `training_filenames`, `validation_filenames`, `scoring_filenames`, counts, track identity, master/source hashes, and coverage. The capture directory has `master_split.json` and `pack_index.json`; publication copies are retained in `papers/paper1/splits_v2`.

The auditor independently reconstructs FPS membership, checks strict subset nesting and counts, verifies fixed targets, checks intended train/evaluation overlap for both tracks, compares every RGB hash with its source, and checks manifest/transforms provenance. Both capture audits passed. Three synthetic scientific contract tests also passed, covering geometry/orientation selection, deterministic full pack construction with both tracks, immutable output refusal, image-mutation detection, and inversion to physical geometry.

```bash
python -m unittest discover -s wriva_work/scripts -p 'test_paper1_v2_spatial_splits.py' -v
python wriva_work/scripts/paper1_v2_audit_spatial_splits.py /scratch/qzf7nj/wriva/paper1_v2/splits/t02
python wriva_work/scripts/paper1_v2_audit_spatial_splits.py /scratch/qzf7nj/wriva/paper1_v2/splits/t04
```

These artifacts establish the corrected data protocol. They do not establish completed calibration, renderer training, repeated-seed statistics, or human taxonomy ratings.
