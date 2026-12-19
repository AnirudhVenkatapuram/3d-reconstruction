# Track A1: prospective t02/t04 improvement evaluation

Status: DRAFT_NOT_FROZEN_NOT_RELEASED. Master design, 7 November 2026.
The user prioritizes understanding, and defines improvement on the real t02/t04
captures. This design uses the predeclared C10 candidate and B2 discovery fits;
it does not select a new candidate from observed quality.

## Decision and budget

Prospectively allow at most **4 GPU-hours for A1 scoring** from the existing
B6 synthesis allowance of 6 GPU-hours. A1 plus B6 GPU work must total at most
6 GPU-hours. B6 has first claim on the allowance because understanding is the
higher priority; A1 may use at most the unused remainder. The overall 324 GPU-hour
ceiling and the old 330-hour envelope do not increase. CPU bookkeeping is
separate. A1 has **zero new fits**. This is an explicit master design amendment
for the user's second track, not automatic use of the old unused six hours.
Actual availability depends on frozen specs, gates and cost accounting.

## Candidate and discovery

C10 is the only prospectively named candidate: live VGGT feature loss applied
to parameter gradients, while direct ADC statistics use photometric gradients.
This is an ablation of FSGR components, not historical full FSGR. C10 has not
yet been validated, and the actual trainer implementation remains unreleased.

Reuse B2's exact completed and audited N, C00, C10 and C11 fits, all map-off,
two t02/t04 captures x two seeds x two execution repeats. No new model selection
or rerun. B2's validation results are discovery. Before any t02/t04 reporting
score, freeze the exact B2 task IDs, final-checkpoint hashes, masks, metrics,
source/environment, evaluation scripts and exposure ledger. Verify no reporting
RGB reaches fitting or teacher context, and do not optimize test camera/latents.

Prospective screening rule after all declared B2 fits finish and are audited:
after within-seed repeat averaging, C10's mean
validation DreamSim must be at least 0.005 lower than actual native in **each**
capture, with all four paired seed-level values and the C00/C11 comparisons
reported. The 0.005 is an engineering margin, not a human perceptual threshold.
An unfavorable or incomplete screen closes A1; it is not permission to try a
new candidate, seed or metric. A validation success is a selection rule, not
proof of a statistically reliable effect.

## Protect the understanding track

A1 may open only after B2 correctness/scientific completion and the understanding
track has reached its B6 decision, including any B4/B5 work whose gates pass.
Do not expose A1 reporting results while understanding decisions remain open.
The actual A1 allowance is min(4 hours, 6 hours minus B6 GPU usage). If no
allowance remains, record a method evaluation gap; do not reduce B6 work to
force A1. If B2 cannot open, A1 remains closed. If B3 stops, B6 still synthesizes
the understanding result; A1 can proceed separately if the B2 screen and its own
gates pass. Write the A1 result and accounting after B6 without adding GPU work.

## Fixed local evaluation

For two captures x two seeds x two repeats x four arms N/C00/C10/C11, evaluate
32 final checkpoints on the existing t02/t04 reporting-view IDs (10/30 views
respectively): up to 640 rendered/scored images. N is the actual native model.
Primary descriptive contrast is C10 minus N mean DreamSim, lower better,
reported separately for each capture with seed and repeat results; C10 minus
C00/C11 supplies wrapper/route context. Report PSNR, SSIM, LPIPS, per-view
effects, worst-20% DreamSim, memory, render/training/teacher costs and failures.
No test metric changes candidate or recipe. The existing B2 first-state restore
is a late-onset intervention, so results do not represent from-scratch full FSGR.

Historical full FSGR is not among these shared B2 fits. A1 can compare this
component ablation with native and coupled feature guidance; it cannot establish
superiority over the historical three-component full FSGR. A future full-FSGR
comparison would need a separate prospective design and resource accounting.

The two captures share one campus; views and execution repeats are correlated,
and two seeds do not support a broad population-level significance claim.
Use per-run and per-view plots and honestly describe improvement on these
specific recorded views; any uncertainty intervals must state their sampling
assumptions and cannot turn two captures into independent sites. A separate
independent-scene study supports claims beyond this local objective.

These source photographs have prior historical exposure: all 10 t02 and 30 t04
reporting sources occur in old target-included training manifests, and a subset
also appears in older test-scoring metadata. Those are separate old models;
the evidence does not establish new-candidate fitting leakage or that prior
outcomes influenced its selection. Old images_4 derivation and all previous
viewing/selection history remain incompletely audited. Describe the set as
held-out for the **new** model, not globally untouched or independent of all
past development. Retain all views and disclose exposure rather than deleting
previously exposed images based on their scores.

## Correctness and release requirements

B1 must finish trainer/teacher/split/source locks; B2 correctness must pass on
actual A6000, including live-feature cost and restore parity. A1 CPU preparation
must validate all 32 output identities and source/checkpoint hashes, evaluation
image list/masks, disjoint fitting and teacher context, and no target-dependent
calibration or optimization at evaluation. A short evaluation-only GPU probe is
counted inside A1's 4-hour allowance. Verify that evaluation invokes no teacher
for target RGB, does not alter the checkpoint, and has the intended metric
environment. A CPU gate must pass before any fixed reporting array opens.

Use ml_at_uva, actual A6000 and one central%2 global scheduling limit. Account
for all runs, failures, target images and allocated GPU time. Version a single
infrastructure recovery within the shared allowance; no quality-based retries.
If scores are missing, the experiment exceeds the cap, candidate/data identity
is invalid, or uncertainty is too wide, write the explicit gap. Do not claim a
method win, independent proof or top-conference readiness from a favorable
subset. If screening fails or B2 cannot run, retain the recorded decision and all
results, and synthesize rather than automatically starting another method.
