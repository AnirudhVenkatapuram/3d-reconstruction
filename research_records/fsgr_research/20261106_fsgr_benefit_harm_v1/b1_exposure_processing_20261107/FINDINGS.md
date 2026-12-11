# Historical t02/t04 processing and selection provenance

Owner `/root/data_teacher`. Date 7 November 2026. Scope: metadata, code and two
JPEG header samples only; no image pixels were displayed, no rendering or score
values were inspected, and no job was submitted. Status: PARTIAL, no evidence
that C10 was selected using reporting-view scores; exhaustive selection history
and reproducibility of old `images_4` are unresolved.

## Old `images_4` provenance

The old t04 A1 config at
`/scratch/qzf7nj/wriva/wriva_work_exports/t04_v01_s00_input_nested_100_train_incl/fsgr_p2_t04_tit_A1_sal_l1/unnamed/fsgr/2026-09-13_152702/config.yml`
(SHA-256 `7e0aa68e887e44870b68c05abc04f7a792321c1fb6499724d072072c961b875c`)
records NerfstudioDataParser with `downscale_factor: 4`. The saved `data` field
is null, so this config alone does not establish the runtime pack path. A current
installed Nerfstudio parser source at
`/home/qzf7nj/.conda/envs/ns2/lib/python3.11/site-packages/nerfstudio/data/dataparsers/nerfstudio_dataparser.py`
(SHA-256 `7d20ded1bdb91e7edf0a744245980d5370fbaf156a8370a7101ce8445bd9594f`)
resolves a factor of 4 to an existing `images_4/<basename>`; it does not create
that image in `_get_fname`. This is current source behavior, not independently
verified historical installed source.

The currently installed `process_data_utils.py` (SHA-256
`fe9f1dca790bb9947fd51ff21b3fb9a33692b953dec758db89df8b81d162ac0c`)
contains a deprecated FFmpeg downscale function using `-noautorotate -q:v 2`
and `scale=iw/4:ih/4`. It supplies one *possible* recipe. No inspected record
shows this function, its historical version, FFmpeg build, JPEG settings, or
any other exact command generated these two old `images_4` files. The later
`submit_fsgr_corrected.py` (SHA-256
`a0db423ed8f24943e25b40e0ea6eadaacf7f64fd443be831700ba52a224c4db6`)
explicitly requires an existing `images_4` directory; it is not proof of how
that directory was produced.

Header-only samples: old t02 interleaved `image_000030.jpg` is 4032×3024 in
`images` and 1008×756 in `images_4`; old t04 nested train-included
`image_000278.jpg` is 3024×4032 in `images` and 756×1008 in `images_4`. Both
have the same fourfold dimensional relationship, are JPEGs, and expose only
JFIF info keys in these samples; no software or orientation EXIF tag was found.
These header observations do not prove a specific filter, absence of other
spatial processing, exact pixel equality, or content identity. The derivation is
**not reproducible from the examined provenance** and was not reconstructed.

## Current canonical processing

The independent t02/t04 current canonical manifests describe OpenCV 4.10.0,
4x `INTER_AREA` resize, Brown undistortion, alpha=0 optimal intrinsics, full
output grid, and PNG output. They enumerate raw source paths/hashes and
canonical PNG hashes. This is recorded current-pipeline provenance, not proof
that the old JPEG followed those steps. Existing exposure handoff links same
source photographs via paths and manifest hashes, while explicitly retaining
the gap between source identity and verified old `images_4` pixel derivation.

## Selection evidence and limits

The prior exposure handoff establishes all 10/30 current t02/t04 reporting
source photographs occur in separate old target-included train manifests;
one/three also occur in old nested test manifests. Separate t02 interleaved
scoring metadata lists current reporting stems 000030 and 000090. Those records
establish prior protocol/source exposure, not sampling of every train image or
that any image entered the new candidate's fitting or teacher context.

`papers/paper2/ABLATION_COVERAGE_AUDIT_20261028.md` documents old t02
component tests and twelve earlier one-at-a-time sweep records with old test
scoring; it expressly warns that these historical endpoints were exposed. It
does not identify the new C10 intervention as selected by those test scores.
The subsequent A1 design names C10 prospectively and says it has no validated
historical fit. These records support a documented prior-exposure caveat and a
prospective choice; they do not settle who viewed which historical output or
whether earlier observations indirectly influenced research decisions.

For A1, report the local t02/t04 result with the old training and scoring
exposure disclosed. Do not call the reporting photos globally untouched, claim
verified old `images_4` pixel identity, or assert new-candidate leakage merely
from the old models. Broader independent claims still need the external-scene
protocol and its own preprocessing/exposure checks.

Evidence: prior `local_artifacts/session_handoffs/two_track_exposure_20261107.md`,
`b1_exposure_overlap_v1/T02_T04_EXPOSURE_HANDOFF_20261107.json`, the fixed old
config and current source paths above, canonical manifests, and
`TRACK_A1_DESIGN_20261107.md`. No exhaustive search of every historical result,
interactive session, conversation, or human viewing history was possible.
