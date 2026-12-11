# Identifying the source of native-relative gains

User authorized missing component ablations, causal explanation, and comparison
against3DGS+VGGT on1 November2026. An observed lower validation mean is retained
as an observation; no component benefit or novelty is assumed in advance.

## Completed input evidence

The preceding78 declared final30k fits all completed successfully. Feature-only
beta1e-5 improves dense mean but wins only061 and worsens the other4 views.
On heldout100, both feature weights and both Full settings lose to native.
At43 training images, feature beta1e-6 gives0.302607 vs native0.303956 and
disabled0.303334 (one-seed small difference); at22 images it regresses.
No current default-Full or stable low-beta-Full native advantage is established.

Native-relative quota and static shifted-threshold wins remain worth explaining,
but uniform quota reproduces native candidate masks for a fixed state. Native,
wrapper and repeated-control differences must be separated from guide content.

## A. Shared-state growth mechanism:60 fits

t02 and t04, three seeds each, ten branches per capture. A true native
Splatfacto prefix trains0–1000. Every branch restores parameters, optimizers,
schedulers, scaler, native density state, camera tensors/queues and all RNG.
It must match both next native RGB and loss-dictionary digests before any
intervention, then restore the pre-probe state again.

Branches: actual native, identical native repeat, guidance-disabled FSGR,
identical disabled repeat, uniform quota, current-error quota, aligned-attention
quota, shifted-attention quota, attention×error threshold, and shifted
attention×error threshold. Dropout, weighted L1 and feature loss are off.
Density/quota strength.25. Quota masks preserve native current-state counts and
mandatory splits; this does not force independently evolved final fields to
have equal populations. Uniform must preserve exact native masks, not merely
their counts. Actual native arms use SplatfactoModel, not a relabeled wrapper.

All10 correctness forks must reach5000 (past the4000 screen-size phase) before
30 full forks per capture are released. Verify actual class, full-state/RGB/loss
parity, active allocation changes in nonuniform quota arms, uniform identity and
native candidate-count preservation. Preserve5M resource abort in every arm,
with no algorithmic point cap or quality stopping.

Why evidence: per-step camera/loss/count traces; first divergence versus native
and both repeats; growth selection/count audits; prefix-ancestor propagation;
periodically saved parent positions/scales. A uniform-control mean gap cannot
be assigned to learned image information. Retain all views and all seeds.

## B. Original-component interaction gaps and feature replication:32 fits

The stable beta1e-5 component matrix still lacks weighted-L1+feature and
saliency-density+feature. Run both on t02 seed42 in dense and heldout protocols,
with each zero-feature component and its exact repeat:12 fits,4 feature-active.
This fills those missing pairs while retaining earlier Full/beta0/feature-only
results as dated evidence. All source/pose/GT processing remains frozen.

Replicate locked feature-only beta1e-5 at seeds43/44, both dense and heldout,
with actual native/native-repeat/disabled/disabled-repeat controls:20 fits,
4 feature-active. Every branch starts at0, matching the discovery schedule;
no unannounced late feature warmup. Audit exact initial parameters, native
fields, camera order, RNG, fresh optimizers, schedulers and scaler per case.
Teacher setup restores native RNG, matched-GT target self-loss/gradient/freeze
checks remain required. Same601-step correctness gates and final30k steps.

Weighted-L1 strength1, activation-saliency density strength2, feature beta1e-5,
same single-image VGGT context as original-component studies. These are not
global-attention maps. No additional beta tuning, best-seed reruns or automatic
method promotion. Approximately8 expensive feature-active fits are required;
the other24 are cheap controls. Initial-seed42 discovery and fresh replications
are explicitly distinguished. A feature gain must survive native and wrapper
repeats before attributing it to learned features; ADC-gradient-routing/content
controls are subsequent falsifications if a reproducible benefit remains.

Two additional seed42 dense/heldout controls retain the live feature graph and
custom photometric path but multiply its feature loss by zero after the raw
matched-GT/gradient audits. Verify the actual RGB feature gradient is exactly
zero and record the zeroing count at every update. This separates feature
information from changing the loss code path, teacher compute or numerical
trajectory. Setting beta0 instead takes an early native-loss shortcut. Raw
pre-zero gradient norms are not the applied gradient in this negative control.

## C. VGGT+3DGS comparison:12 read-only evaluations

Interpret3DGS as the Paper1 renderer, Nerfstudio Splatfacto, with VGGT-estimated
cameras. Reuse all12 existing A6000 checkpoints: t02/t04 ×dense/heldout ×3seeds,
budget100. Render and score exactly Paper2's5/15 validation identities, not the
different10/30 Paper1 test targets. Verify GT pixel hashes and final step29999;
same DreamSim weights and other image metrics. No source checkpoint is updated.

This is a whole-pipeline comparison: WRIVA-pose FSGR versus VGGT-pose native
Splatfacto. Also show WRIVA-pose native so calibration is not credited to FSGR.
VGGT calibration uses budget-available support plus fixed validation/reporting
RGB for pose estimation in both renderer tracks (target-assisted calibration).
Renderer heldout fitting still excludes the validation/reporting RGB. FSGR
teacher RGB uses training views only. Disclose this exposure difference; do not
call the comparison an isolated effect of guidance or strictly training-only
pose estimation. Initialization is random50k, not VGGT point-cloud seeding.
All current model-selection comparisons remain validation-only.

## Execution and reporting

All GPU jobs: ml_at_uva, A6000; fixed source/input/spec hashes, separate new
directories, preserved old studies. Native statistical sensitivity, individual
view regressions and negative combinations remain visible. Three seeds within
one campus are not independent-scene replication. Human review of earlier
outputs is not copied onto newly trained models. Authors remain pending.
