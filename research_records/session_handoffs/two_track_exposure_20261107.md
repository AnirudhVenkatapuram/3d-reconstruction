# Track A t02/t04 exposure handoff — 7 November 2026

Owner: `/root/evidence`. Status: PARTIAL_EXPOSURE_NOT_SELECTION_AUDIT. Scope:
existing receipts, split/manifest provenance and historical metric filename
metadata only. No metric quality values, rendered outputs, or new outcomes were
inspected; no fit, render, score, Slurm job, root edit or prior artifact edit.

## Finding and what it means

Current t02 reporting images 000092, 000030 and 000090 are linked to historical
test-scoring metadata. Newly checked t04 images 000278, 000282 and 000291 are
linked by canonical manifest and resolved source path to the old t04 nested
test manifest, and one historical A1 metric file lists all three as test-image
stems. For each t04 match, both the original source JPEG and current canonical
PNG were rehashed and matched their own canonical-manifest hashes. The PNG is
derived/undistorted, so this is source-photograph identity, not identical
pixel bytes to historical `images_4` files.

The old `nested_100_train_incl` **training** manifests also contain the same
resolved source paths: all 10 current t02 reporting images match entries in the
100-image old t02 training manifest; all 30 current t04 reporting images match
entries in the 300-image old t04 training manifest. That is evidence of old
training-manifest inclusion, not a log proving each frame was actually sampled.
The old test-manifest intersection is 1 of 10 for t02 and 3 of 30 for t04.
Other old packs/recoding can produce more overlap.

**Historical training is a separate model/campaign from the current candidate.**
It does not show that current or future held-out FSGR fits trained on reporting
RGB. Old test scoring is prior exposure of those photographs to model evaluation,
not proof the candidate was selected using them. Personal/AI viewing, prior
decision influence, and exhaustive exposure history remain unknown. The old
`images_4` derivation has not been independently reproduced from the raw JPEGs.
Do not claim a never-before-exposed reporting set or a complete causal-selection
audit. Record historical target-included training separately from any new
renderer/teacher/calibration exposures.

## Existing t02 receipts

Base: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_exposure_overlap_v1/`.

- `SOURCE_LINKAGE_22608585.json`: t02 current `image_000092.png` maps via
  canonical manifest to old `image_000092.jpg`, independently byte-hashed
  `42b6528ac35ec097f70b0b0f7e01bd13ca53883d5b3932a0043e84f4d8fb1c04` in
  both old nested test manifests. A historical test metric filename lists the
  same stem. Canonical t02 manifest SHA-256:
  `2f7e186ef9f343cecf88443413b8655d0322fc8047f4578cf6c98d3cb7dc77fe`.
- `INTERLEAVED_METADATA_LINKAGE_20261107.json`: 000030 and 000090 historical
  `images_4` scored stems; old raw symlink resolves to same paths as current
  canonical source entries. Its metric SHA-256:
  `6a19fa98c518d412529c83acabb275a6850b3a89f0ce0c23fcfabada3f2e6a7b`.
  Path/stem linkage does not validate derivation of scored images from raw.
- The old nested held-out pack excludes 000092 from its train manifest, whereas
  old nested_train_incl includes it in both its train and test manifests. These
  are different old renderer protocols; do not collapse them.
- `FINAL_RECEIPT_22608585.json` and `ACCOUNTING_22608585.txt`: parent CPU audit
  job 22608585 COMPLETED in 9 seconds under ml_at_uva, no GPU. Its exact-byte/
  decoded-RGB comparison is partial; differing encodings make no-match
  inconclusive. This worker did not submit that job.

## New t04 source linkage and hashes

Machine-readable path/source mapping, precise file hashes and metric filename
metadata: `b1_exposure_overlap_v1/T02_T04_EXPOSURE_HANDOFF_20261107.json`.
For t04 current reporting PNG -> historical old test/train raw JPEG:

| Current image | Raw JPEG SHA-256 | Old A1 test filename |
|---|---|---|
| `image_000278.png` | `733c62302c94b7f2ffb2ed7d6b5c19334341809053af8a2153fd2037fcc2c4f5` | `images_4/image_000278.jpg` |
| `image_000282.png` | `107537d0ade67f5694deca391254fac56de6217a735938fd122dcd4934df4559` | `images_4/image_000282.jpg` |
| `image_000291.png` | `6b713e7808023f11a5c4f1ffa951d1b70bfe281b9ee78d6e57f5498d7a1bc8f5` | `images_4/image_000291.jpg` |

The current PNG hashes and corresponding canonical-manifest expectations match;
the receipt lists both sets. Each historical train/test entry resolves to
`/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input/images/<stem>.jpg`.
Metric metadata source (split=test, 30 images; quality fields ignored):
`/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/metrics_eval_locked_v2_explicit_split/fsgr_train_incl_A1_sal_l1_19829033_with_dreamsim_open_clip_vitb32.json`,
SHA-256 `169be0017a75d136dbf17119a899b141805d61009a2d9fb374b5f81e0f96de10`.
Its separate historical checkpoint is
`/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/fsgr_p2_t04_tit_A1_sal_l1/unnamed/fsgr/2026-09-13_152702/nerfstudio_models/step-000029999.ckpt`.

The following checked files identify the split provenance:

| File | SHA-256 |
|---|---|
| `/scratch/qzf7nj/wriva/paper1_v2/canonical/t04/canonical_manifest.json` | `c797f4d530b5a1bd2d8f4d427b854f5ea3c6735a5a6c949bfa00166a286596ee` |
| `/scratch/qzf7nj/wriva/paper1_v2/splits/t04/heldout/100/transforms_test.json` | `0ff2a246539866afc0b5ea9646e5c91980153d537c67bebd1f0f3f7653d78141` |
| `/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/transforms_train.json` | `d8cd82decdf8009f8b77c7590cb6d9be7715d004778580e84d39ed1a3b59f7ac` |
| `/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/transforms_test.json` | `ea71ecdd43c7133f3bf3ca183790df931334e4719b4f7afcc3fd3135b6f89981` |
| `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl/transforms_train.json` | `9b35cdbf178a3679fa1471c0bc80c0e591ceec3f069159c53cd19054680b9014` |
| `/scratch/qzf7nj/wriva/wriva_work_exports/t02_v01_s00_input_nested_100_train_incl/transforms_test.json` | `c16f4efd46db2e442e02bd6a1a18072c6048d081258cb96f9b5f64a87e6dab84` |

## Historical selection versus later validation

`github/jhapl-nerf/papers/paper2/ABLATION_COVERAGE_AUDIT_20261028.md` documents
old component runs and sweeps evaluated on old t02 test sets and notes repeated
test endpoint exposure. It says those old/new protocols differ in preprocessing,
poses, initialization, and matched-feature targets. Do not reinterpret them
as current validation, and do not infer that their test scores selected C10.
`local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r5/20261106_terminal_v1/PROTOCOL.md`
states a later specific R3 study did not optimize against reporting test. That
statement is not an exhaustive audit of every historical model or user exposure.

## Next and running jobs

Parent should use these findings to make a prospective confirmation/data-exposure
decision. C10 remains unselected/untested, and any planned new fitting/teacher
context must exclude its own reporting targets. A fresh independent confirmation
requires a defensible untouched target set and records of the selection path.
Do not claim leakage into a new candidate merely from old separate-model fits.

No job was submitted by this worker. Last read-only queue observation during
the prior audit showed unrelated interactive job 22605888; it was left untouched.
This handoff does not assert live scheduler state; parent must recheck.
