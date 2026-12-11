# Improvement track: t02 and t04 — working draft

Status: IN_PROGRESS, not a frozen scientific specification or release.
The user's direct objective is better held-out rendering on the real t02/t04
campus captures. Understanding takes priority. A favorable t02/t04 finding is
a local result; the two captures are not independent sites.

## Candidate and hypothesis

C10 is the initial candidate for feasibility work: apply the VGGT feature loss
to Gaussian parameter updates while excluding its direct contribution to the
adaptive-density statistic. This may retain a helpful fitting signal while
avoiding a harmful allocation signal. That is an untested hypothesis. C10 has
no validated historical AUTH-94 outcome, and the present first candidate
turns off saliency-weighted RGB and dropout. It is an FSGR component ablation,
not a demonstrated improvement of historical full FSGR or a new SOTA method.

The B2 route study already contains C10, C11, C00, actual native and disabled
wrapper, paired across t02/t04, seeds and repeats on validation. If that phase
passes correctness and is released, reuse those same runs for discovery in both
tracks; do not count them twice or present them as independent confirmation.
Track A does not select the best seed, image, checkpoint, metric or rerun.

## Confirmation to specify before outcomes

After discovery, freeze exactly one method and its complete objective, schedule,
teacher inputs, gradient routing, code and data hashes. Freeze the comparison to
actual native Splatfacto and an appropriate full or component FSGR reference,
plus a mechanism-removing ablation. Check feasibility of the full reference;
if unavailable, disclose the missing baseline and narrow claims. Define one
held-out DreamSim contrast as primary with prospective direction, practical
margin, uncertainty method and per-capture results. Retain PSNR, SSIM, LPIPS,
view tails, cost, failures and all metric conflicts. Do not select the primary
contrast using reporting-test outcomes. Report t02 and t04 separately; scene
and correlated-view uncertainty cannot be estimated by treating their views as
independent sites.

Existing R3 records specify 5/15 validation views and 10/30 reporting-test views
for t02/t04, with 85/255 fitting views. They also state R3 did not use the
reporting-test targets for tuning. That is evidence about R3, not an exhaustive
audit of every previous FSGR experiment or user exposure. Before treating the
reporting-test set as fresh confirmation, trace the exact stems, scored outputs,
past experiment decisions and human/AI viewing history. If any target influenced
candidate selection, label the evaluation accordingly and design a prospectively
independent test; do not claim freshness without this check.

The historical `papers/paper2/ABLATION_COVERAGE_AUDIT_20261028.md` records
completed old-pack component runs and sweeps scored on test images, including
t02. It also records different old split conventions and says exact old/new
image identity overlap requires canonical pixel mapping, not filename equality.
Other later notes say their particular methods were not selected using reporting
tests. These concern different studies and do not settle whether the current
t02/t04 test IDs or outputs informed the present candidate. Trace old artifacts,
canonical image identities and decision/viewing history before declaring any
split fresh. Earlier historical test use is retained, not relabeled validation.

The first bounded identity check has now found a concrete overlap: current
t02 reporting frame `image_000092.png` is linked by the canonical manifest to
the same source JPEG whose byte hash was independently checked in both older
nested test lists. An inspected historical test-score file lists the
corresponding `images_4/image_000092.jpg` stem. The current PNG is undistorted
and resized, so this is a shared source photograph, not identical image bytes.
Other historical manifests and actual viewing/decision history remain open;
this does not establish that the overlap influenced C10 selection. Receipt:
`b1_exposure_overlap_v1/SOURCE_LINKAGE_22608585.json`.

An additional interleaved historical score record lists `image_000030` and
`image_000090`, which are also current t02 reporting stems. In both cases the
historical raw-image symlink resolves to the exact source path in the current
canonical manifest, and the current PNG hash matches that manifest. The old
scored files are `images_4` variants; their derivation from raw images has not
been independently reproduced. This is strong metadata linkage, not proof of
which outputs were viewed or used to select the current candidate. Receipt:
`b1_exposure_overlap_v1/INTERLEAVED_METADATA_LINKAGE_20261107.json`.

Additional audit: all 10 current t02 and all 30 current t04 reporting frames
map by canonical source path to entries in separate historical target-included
training manifests. The historical nested test manifests also include one of
those t02 source photographs and three t04 source photographs. The latter t04
source JPEGs and current PNGs were rehashed against the canonical manifest; a
historical A1 test metric lists the corresponding resized-image stems. This is
old-manifest inclusion and test scoring, not proof of per-frame sampling, new
candidate training on the images, viewing history or influence on selection.
The scored `images_4` derivation remains unverified. See
`local_artifacts/session_handoffs/two_track_exposure_20261107.md` and
`b1_exposure_overlap_v1/T02_T04_EXPOSURE_HANDOFF_20261107.json`.

Training and teacher context exclude evaluation RGB; calibration exposure is
recorded separately. Use fixed camera, masks, image resolution and input hashes
for every paired comparison. Do not use test-view latent/camera optimization.
If novel-view metrics improve but other metrics regress, report that trade-off.

## Current gates and resources

The route adapter is an unintegrated CPU-tested candidate, not an actual GPU
trainer control. Teacher/source/split locks and runtime feasibility remain open.
Historical 30k live-feature fits had process wall times of 11.7–12.7 hours,
excluding scoring. They are not billed-GPU-time receipts and do not establish
the cost of this candidate, but the one-hour-per-fit B cap needs a representative
timed correctness probe. No quality-based optimization or silent fit truncation.

The separate `TRACK_A1_DESIGN_20261107.md` now proposes reusing the B2 fits for
a single fixed candidate versus native, coupled guidance and sham on t02/t04.
Its at-most 4 GPU-hours of reporting scoring share the existing 6-hour B6
allowance; A1 plus B6 cannot exceed 6 and the total 324-hour cap does not
increase. B6 has first claim on this allowance. It is a draft: source/data,
correctness and validation-screen gates must pass, and understanding must have
reached B6, before release. A1 has zero new fits and
does not include historical three-component full FSGR. A further independent
full-method comparison needs a separate prospective design and budget decision.

## Evidence

- `local_artifacts/session_handoffs/two_track_evidence_20261107.md`
- `local_artifacts/fsgr_research/20261105_reliable_allocation_v1/r5/20261106_terminal_v1/PROTOCOL.md`
- `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/B1_ROUTE_AUDIT_20261107.md`
- `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b1_route_contract_v1/`

Next: finish source/data and reporting-test-exposure audit, freeze the code and
feasibility checks, then make the written B1 decision. No held-out result has
been generated by this draft.
