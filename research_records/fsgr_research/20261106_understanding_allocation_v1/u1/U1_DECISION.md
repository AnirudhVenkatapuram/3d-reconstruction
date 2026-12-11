# U1 decision — terminal infrastructure/data gap, 6 November 2026

**Decision: INFRASTRUCTURE_OR_DATA_GAP. U1 is closed with a gap; U2–U5 remain
NOT_RELEASED. U6 completed the terminal gap synthesis. No scientific fit or GPU
correctness probe was submitted.** This
is not a scientific rejection and does not establish that the research question
is novel enough for a main conference.

## Completed

- U0 literature review and bounded plan are preserved. Prior AUTH/R1/R2/R3/R5
  evidence hashes are in `EVIDENCE_MANIFEST.json`.
- Novelty/source screening is consolidated in `NOVELTY_MATRIX.md`. It identifies
  material overlap and leaves comparator source pins and full overlap review
  unresolved.
- The six planned independent scene archives and candidate metadata splits are
  now present under `/scratch/qzf7nj/wriva/fsgr_research/20261106_understanding_allocation_data_v1/`.
  The original bounded-search inventory is stale and preserved. Candidate FPS
  splits and no-fit loader metadata checks exist. Tanks&Temples train/truck
  camera dimensions were derived from image metadata; upstream pixel-center
  convention remains uncertain. The supplied SfM registers held-out views, so
  camera calibration is target-assisted. Exact RGB exposure in point
  construction/calibration is not fully established. This is not a frozen
  confirmation data lock.
- Discovery t02/t04 manifests and input hashes exist. The explicit-random 50k
  initializations are not strong SfM initialization. Historical target-assisted
  calibration and unpinned historical token-cache provenance remain disclosed.
- U2 worker v5 has 59 passing CPU tests with mocked scheduler receipts. It is a
  candidate, not a verified Trainer/CUDA implementation. No actual A6000,
  restore parity, AMP/autograd, first RGB/loss, route parity or map manipulation
  has been verified.
- U3 replay and event-fork candidates have synthetic CPU checks only. They do
  not provide a complete authenticated donor tape, native event-state capture,
  legal parent/child-slot prune correspondence, complete restore, or real
  end-to-end worker. Full donor tape versus bounded correctness-run semantics
  are unresolved.
- The single permitted U1 infrastructure recovery was consumed by the mask
  loader audit. The failed original and passing versioned recovery are retained.

## Gate blockers

1. The candidate novelty question is not cleared: official comparator revisions,
   recursive dependencies and complete exposure/entrypoint audits are not
   pinned; the independent density-control implementation is not validated.
2. The U2 worker has not passed any real-GPU correctness probe. Its mock tests
   cannot establish the controls used by the experiment.
3. The U3 causal intervention is not yet implementable end to end. In particular,
   event-state/tape capture, typed-count legality and lineage correspondence are
   unverified.
4. Confirmation scene inputs are acquired but their camera scaling, calibration
   exposure and split/initialization receipts are not frozen to the standard
   needed for U4.

## Required next action

Per PLAN, U6 has synthesized this phase as an infrastructure/data gap (see
`../u6/20261106_u1_gap_v2/`). Do not submit U2 probes from the current draft
receipts. A new master decision can
resume U1 source audit and implementation work using versioned artifacts; it
must first pin comparator code, complete the U3 event/correspondence design and
resolve the data exposure/camera questions. Any later U2 correctness probes
must remain within the existing 8-probe/4-GPU-hour ceiling and require a new
written U1 PASS. No scientific fits are released by this decision.
