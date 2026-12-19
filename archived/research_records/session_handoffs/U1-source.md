# U1 source audit handoff

Owner: U1 source worker. Date: 2026-11-06. Status: source audit complete; implementation/correctness not established.

Completed: inspected feature, historical live-zero, map, quota, replay and paired-state routes; recorded source identities and required implementation and correctness checks in `local_artifacts/fsgr_research/20261106_understanding_allocation_v1/u1/source_worker/SOURCE_AUDIT.md`. No edits to shared board or existing source. No scientific jobs or probes submitted.

Key limits: default beta=0 skips teacher graph; prior zero-graph prototype exists but needs U2 extra-backward parity. Current quota counts are current-state growth only, not exogenous typed growth/removal. Shift code uses historical cache offsets before subsequent resizing; new final-image half-shift needs implementation and checks. Replay is joint-history oracle and feature cross is unverified. No row/phase is released by this audit.

Next: master incorporate source findings into frozen U2/U3 specs and U1 feasibility decision; implement/test missing controls within permitted scope, or record gap. Running jobs/dependencies: none from this worker. Decisions: none; master retains phase decision.

## Follow-up: isolated controls reference

Built `u1/source_worker/count_control_v1/typed_counts.py`, `test_typed_counts.py` and `CONTROL_DESIGN.md`; four CPU unittest cases passed under ns2 Python. Reference checks exogenous typed event arithmetic/continuity, deterministic lineage ties, forced parents, disjoint eligible universes and fail-closed illegal quotas. It is not trainer-integrated and does not solve independent-field common eligibility, correspondence of pruning child slots, donor schedule provenance, GPU feasibility, operation propagation or feature-routing correctness. Source and tests are versioned artifacts only; no shared implementation changed and no jobs submitted. Master must adjudicate feasibility and remaining gates; no phase is released by the tests.

## Follow-up: final-image shift reference

Implemented `u1/source_worker/shift_control_v1/final_image_shift.py`: rolls the final H×W attention map toroidally by floor(H/2), floor(W/2), rejects nonfinite/out-of-range/mismatched inputs, and preserves values. Four CPU tests passed, including synthetic use of actual rank-product priority with unchanged error location. `shift_control_v1/DESIGN.md` records initial wrong-directory test invocation, limitations and remaining GPU/integration/efficacy checks. No scientific jobs or shared-source changes.

## Follow-up: routed gradient and native absgrad

Actual trainer/gsplat callback investigation and isolated CPU reference: `u1/source_worker/gradient_route_v1/{DESIGN.md,route_reference.py,test_route_reference.py}`. Six CPU tests passed. Installed/frozen campaigns use `absgrad=True`: gsplat rasterizer backward sets `means2d.absgrad`, so using projected `.grad` as a substitute would invalidate the route. Synthetic custom-autograd mock demonstrates side-effect capture/restore and selective R replacement, not the actual GPU path. Mandatory GPU correctness/state/scaler/renderer parity probes and implementation remain; no GPU job was submitted and U2 is not released by this work.

## Follow-up: isolated trainer integration candidate

Created `u1/source_worker/trainer_integration_v1/{adapter.py,route_reference.py,test_adapter.py,DESIGN.md}`. Four fake-model/callback/scaler/autograd CPU tests passed. Candidate directly wraps a uniquely matched ADC callback and live loss path, with F/R/S extra-backward parity in synthetic tests and fail-closed capture/scaler guards. It is not wired to an actual trainer, not validated on CUDA, and must not be used for quality runs. A changed scaler is detected after optimizer action and cannot roll it back. See design for frozen-worker, actual callback, RNG/state, teacher and GPU correctness gaps. No jobs submitted.

## Follow-up: paused paired worker skeleton

Created `u1/source_worker/paired_worker_skeleton_v1/` with post-setup adapter binding, explicit (mock-contract only) restore verification, four passing CPU mock/static tests and an unconditional `train_iteration` hard stop. No runnable U2 worker is provided. `DESIGN.md` lists concrete remaining work: real hash/state/first-loss verification; all eight arms, true teacher/gradient/map semantics and manifest/accounting; actual frozen-trainer and GPU gsplat/scaler correctness probes. The reference checks receipt shape and cannot prove receipts trustworthy. No guard weakened or job submitted.

## Follow-up: paired restore verifier

Created `u1/source_worker/paired_restore_v1/{restore.py,test_restore.py,DESIGN.md}`. The parameterized CPU candidate implements hash-checked checkpoint/sidecar identities, rebind/restore and complete component checks, first RGB/camera/stem/photo-loss comparison, restore and recheck. Fifteen mock tests pass, eight distinct behaviors including file and metadata tampering and integration into the paused skeleton. No real trainer, checkpoint or GPU is invoked. Existing prefix metadata may not contain the newly required photo-loss digest; its creation and validation require a real frozen runner. Hard stop remains; no U2 runnable worker or jobs.

Existing R3 t02/t04 seed42/43 prefix metadata and checkpoint/sidecar paths were checked for existence; all four have step1000, nine digest categories and first-forward RGB/camera/stem plus a `losses` digest, but no separate `photo_loss`. Recorded hashes and next action are in `paired_restore_v1/DESIGN.md`; files were not independently rehashed in this metadata-only inspection. Frozen producer semantics for `losses` and actual compatibility remain to audit, then a gated first-forward check may create a separate immutable photo-loss receipt. Hard stop remains.

## Follow-up: historical first-forward loss digest

Read-only audit in `u1/source_worker/paired_restore_v1/FROZEN_LOSS_DIGEST_AUDIT.md`: original frozen prefix runner uses actual native Splatfacto and hashes the entire native loss dictionary before intervention. Its `main_loss` includes native L1/SSIM photometric loss; digest also covers scale regularization and any configured additional entries. Exact same whole-dictionary digest under identical source/serialization/input semantics supports equality of that included main loss, but cannot be relabeled as an independent main-loss-only hash or yield its value. Original source/environment identities are recorded. Existing artifacts unchanged; no GPU jobs.

## Follow-up: paused eight-arm U2 candidate

Created `u1/source_worker/eight_arm_worker_v1/` with eight declared arm configurations, F/R/S paused callback adapter, fail-closed native/map arm setup, unconditional training stop, map alignment/shift candidate and teacher/cache hash/context manifest checks. Five arm/mock tests and three map/cache CPU tests pass. Map uses source-pinned rank-product priority after final-image shift. It is not a runnable worker: real teacher/cache and provenance, crop/resize, paired restore, native/wrapper/map/interaction callback/strategy wiring and GPU correctness remain open. Teacher-context metadata is self-asserted until independently audited. No shared code edits or jobs.

## Follow-up: discovery teacher and attention provenance

Read-only audit is in `u1/source_worker/teacher_provenance_v1/FINDINGS.md`. CPU Slurm 22555615 completed 0:0; original attention cache entries (86 t02, 256 t04), train RGB (85/255) and two teacher blobs independently hash-match, and all recorded four-view contexts are fitting-only. Original aligned maps are candidate U2 inputs after actual map/camera preprocessing checks; they are saliency-only and contain no feature tokens. Derived paired-growth guide coverage was zero due to unresolved path aliases in the submitted script; no retry was submitted and this omission is not a PASS. GPU correctness and true feature-teacher binding remain open. No GPU jobs.

## Follow-up: discovery token caches and bounded candidate wiring

CPU job 22555695 COMPLETED 0:0; all 86/256 token-cache files hash-match their provenance and 85/255 NPZ headers contain (1369,2048) float16 tokens. Cache split/input records match fitting-only audited attention plans. `token_cache_audit_v1/FINDINGS.md` records declared single-image context and missing historical teacher weight hash / independently verified extractor. The candidate now pins separately audited current live teacher, per-capture token cache, matched_gt, last layer and 518 size only after both audit receipts validate. Cached tokens merely enable the branch; real feature target is recomputed live. Eleven CPU tests passed; actual worker/map/teacher/gradient GPU checks remain open; training hard stop preserved. No scientific jobs.

## Follow-up: paused A/T/FA integration

`eight_arm_worker_v1/map_strategy_adapter.py` and `bind_map_candidate` add an isolated post-restoration map/strategy wrapper for A/T/FA, with original-map provenance and per-NPZ first-load SHA, fitting-only camera stem, lambda .25, and FA matched_gt/teacher/cache configuration checks. Five mock tests passed. The unconditional train-iteration stop persists. Real trainer/camera transform, teacher graph, loss/callback, GS topology/state, AMP/absgrad and GPU probes remain unverified. No GPU jobs.

## Follow-up: N/Z and historical native-prefix integration candidate

`eight_arm_worker_v1/real_prefix_restore.py` adapts the frozen actual prefix metadata/first-forward sequence, requires a pinned metadata SHA and compares complete historical loss dictionary, storing a distinct new main-loss digest while preserving historical evidence. `bind_nz_candidate` checks exact native/wrapper classes and Z disabled guidance. Five synthetic CPU tests pass including wrong metadata, bytes, loss and type. These functions have not loaded an actual checkpoint or Trainer; injected restoration/callback/autocast functions, model mode/caches, real camera mapping and source identities need real correctness verification. Training hard stop unchanged; no GPU jobs.

## Follow-up: source-pinned build-only driver

`eight_arm_worker_v1/pinned_driver.py` validates a pinned historical source plan and its file hashes, validates installed native/trainer/strategy/train-entrypoint/base-config identities, assembles all eight paused arm candidates, and binds the subclass to copied config `_target` following the inspected Nerfstudio setup source. Five CPU mock/static tests pass. Both `launch()` and `train_iteration` hard-stop. No actual trainer/GPU/entrypoint ran. Missing: complete campaign lock/transitive native and CUDA identities, actual worker/CLI/Slurm/reconciliation and outputs, data/teacher/gradient correctness, real config target preservation, and possible multiprocessing picklability. No GPU jobs.

Source-pinned driver CPU test command and concrete CPU-only preflight steps are appended to `eight_arm_worker_v1/DESIGN.md`. The candidate remains build-only and hard-stopped; no submission is planned or performed.

## Follow-up: real configs imported and constructed on CPU only

CPU Slurm 22555779 COMPLETED 0:0; `config_preflight_v1/FINDINGS.md`, `t02_RESULTS.json` and `t04_RESULTS.json` record 16/16 seed×arm configs per capture constructed after source-pin checks with CUDA hidden, real N/FSGR config targets, matched-GT feature config and paused target/launch guards. No Trainer instance/setup, checkpoint load, GPU or rendering was performed. Tinycudann reported no compute capability, as expected with CUDA hidden; this is not a backend correctness result. Real state/teacher/map/callback/GPU gates remain open; no scientific job.

## Final source-worker handoff

Detailed remaining code/location checklist, separated into CPU-only U1 preparation versus actual U2/U3 correctness, is `u1/source_worker/REMAINING_IMPLEMENTATION_CHECKLIST.md`. It identifies the missing real eight-arm campaign worker, manifest/accounting, trusted restore, live teacher, map/strategy, F/R/S absgrad and FA integration, frozen source/environment, U3 replay/forks and U4/U5 exogenous count control. CPU config preflight and isolated mocks do not establish GPU correctness. All candidate training/launch paths remain hard-stopped; no GPU/scientific jobs submitted. CPU config preflight 22555779 and prior audits completed and have receipts; no running jobs from this worker. Master owns U1 decision.

## Follow-up: paused 64-row campaign and native RNG/step candidate

`eight_arm_worker_v1/campaign_worker.py` assembles all 64 fixed identities with unique unreleased paths, historical plan/prefix pins, source-derived camera/data/ADC settings and checkpoint/step arithmetic; t04 alias pack identity is resolved and transforms SHA/stems compared. `pinned_initialization.py` provides scoped historical local `fork_rng` initialization plus comparison to hashed initial ledger, with class method restored on failure. Six CUDA-hidden CPU tests passed; earlier unhidden run emitted an NVML warning but no GPU work. The initializer context is not wired into a real trainer, and no actual state/checkpoint setup, output writer, Slurm lifecycle or GPU correctness exists. Both launch/training stops persist; 22555779 predated these new config mappings. No GPU or scheduler jobs submitted in this follow-up.

## Follow-up: task ownership and receipt contract

`eight_arm_worker_v1/task_receipts.py` has isolated no-overwrite output claims, externally pinned source/input/owner checks, exclusive hash-linked lifecycle events, Slurm ID and `ml_at_uva`/GPU account requirements, A6000 and COMPLETED requirement for valid completion. Seven CPU tests pass. This is not connected to real scheduler/worker; it does not verify caller-reported accounting/GPU, enforce global concurrency, phase caps, recoveries or cost aggregation. Those remain open; training and launch are hard-stopped. No jobs submitted.

## Follow-up: offline phase accounting and cooperative lock

`eight_arm_worker_v1/phase_contract.py` provides a fail-closed offline U2 gate and central-array/accounting contract; five CPU mock tests pass, including 64-row completeness, pending states, correctness probes, allocated GPU seconds and caps. `gpu_lease.py` provides an atomic shared-directory cooperative lock, append-only job-registry revisions and live `squeue`/`sacct` checks; seven CPU mock tests pass. `DESIGN.md` explains that supplied receipts/accounting still need provenance, scientific audits are missing, and no lock can enforce global concurrency against sessions that do not cooperate/register. Actual shared-filesystem, scheduler formats, submission/register race and stale-lock recovery are untested. No real lock, submission or GPU work; hard stops preserved.

## Follow-up: U3 replay/fork candidate and guided shadow

`u1/source_worker/u3_candidate_v1/` has 32 replay and 40 event-fork row generators, donor tape hash/mask/RNG/typed-count validation, synthetic same-state typed growth selection, and source-hash-checked guided shadow for the existing TopologyTape. Eight CUDA-hidden CPU tests pass, including actual frozen tape with fake operation, feature-on/off toy gradients, guided thresholds and rejection of a tampered donor mask. Critical A-donor issue: historical recorder's native shadow rejects genuine guided masks; candidate guided shadow preserves all mask mismatch assertions and only changes the shadow provider in a scoped versioned module. It is unvalidated against real gsplat/GPU. `DESIGN.md` has exact source hashes, test command and outstanding U2 tape/U3 real replay, pruning correspondence, 500-step freeze, camera/RNG/teacher and phase-gate requirements. No jobs or GPU work; U3 remains NOT_RELEASED.

## Follow-up: typed operation slots and exogenous QA/QT reference

`u3_candidate_v1/CORRESPONDENCE.md` records `typed_lineage.py` (actual gsplat duplicate/split/remove ordering, common prune operation-slot correspondence, true persistent parent IDs) and `exogenous_controller.py` (pinned donor schedule, common exact lineage/eligibility intersection, branch-specific ranking, forced split union, fixed typed counts and fail-closed prune mapping). Ten synthetic tests pass; two further CUDA-hidden CPU tests ran installed gsplat operations, checked ancestry/optimizer shapes and same-seed split RNG. Operation slots may correspond to different parents, not equal physical capacity. Real donor schedules and GPU/strategy integration do not yet exist; shrinking lineage/eligible intersections or incompatible mandatory removals can make quotas infeasible. No masks padded or position transferred, no jobs or GPU work. More CPU schema/source tests are possible but cannot establish real feasibility or release.

## Follow-up: real CPU constructor/callback and guarded task wiring

`eight_arm_worker_v1/test_real_entrypoint.py` passed 2/2 with CUDA hidden using actual pinned FSGR/Nerfstudio source: N/F configs construct real paused Trainer subclasses via `TrainerConfig.setup` (constructor only, no Trainer.setup/pipeline/renderer); actual `TrainingCallback` replacement fails closed when capture is missing. Tinycudann reported no compute capability in this CUDA-hidden environment; GPU backend remains untested. Corrected native-only initial prefix probe (6 CPU mocks), installed candidate fitting-data/live matched-GT/frozen-teacher guard (3 mocks), fixed real defaultdict(default=1) accumulation handling (5 mocks), and wired draft lock → frozen-lock verification → exclusive claim → READY_NOT_RELEASED (10 lock/receipt plus 11 campaign/adapter tests in their runs). See `DESIGN.md` for command and exact remaining real entrypoint/initialization, locked sources/inputs, scheduler/lease/accounting, A tape, camera/teacher/gradient/AMP/GPU correctness blockers. No job or GPU ran in this follow-up; hard stops preserved. Candidate source is not frozen.

## Follow-up: isolated 5M safeguard and marker candidate

`u1/source_worker/u2_resource_guard_v1/` contains a versioned population-before-growth guard and exclusive task-owner-pinned RESOURCE_ABORT marker contract. Five CUDA-hidden CPU tests pass, including installed gsplat duplicate/default aliases on CPU. `DESIGN.md` records source hashes and limitations: AFTER_TRAIN optimizer update has already occurred at an abort; intermediate allocations can fail below 5M; custom operations and composition with guided topology tape are not integrated; marker alone is not sacct evidence. No existing source was altered by this follow-up, no trainer hookup, GPU or scheduler job, and both launch/training stops remain.

## Follow-up: record-mode 5M guard and Z/A topology composition

`u1/source_worker/u2_tape_resource_composition_v1/` contains an isolated record-only composition: strict native/guided shadow → topology tape → outer 5M operation guard, restoring aliases and strategy methods. Five CUDA-hidden CPU tests pass, including actual installed gsplat native and frozen FSGR guided strategy on synthetic CPU fields, deliberate guided-mask tampering, over-cap pre-op abort and incomplete-tape rejection. `DESIGN.md` records exact source hashes and limitations. Crucially historical tape replay calls locally captured wrappers and may bypass module-level guard; this composition explicitly does not cover U3 replay. No worker integration, GPU, jobs or release.

## Follow-up: isolated source-pinned U2 data/route + 5M/tape scope

`u1/source_worker/u2_integrated_guard_v1/` is a separate 42-file candidate source snapshot (`SOURCE_PIN.json` SHA `9249d4aff107e19f122e74ce39e171b3e44b95d67fac513b8a324b043256d8c9`), not a frozen child spec. `integrated_driver.prepare` builds paused, source-pinned real configs; `guarded_recording` requires setup/owner receipts and scopes 5M guard on all arms plus strict record-only tape for Z/A repeat0. Four CUDA-hidden CPU tests pass: actual A/F config builds without Trainer.setup, and actual Z/A gsplat/FSGR strategy/tape on tiny synthetic fields plus guard/source checks. No job/GPU/science. Critically the per-step 5M check is merely yielded to the caller, not automatically invoked, and U3 replay bypasses this module-level composition; no real Trainer setup, teacher/map/AMP/RNG correctness, scheduler/accounting or metric handling is demonstrated. See DESIGN.md. Master reviews/freezes source after prerequisites; correctness release remains separate, with no repeated user permission for routine passing transitions. Hard stops remain.

## Follow-up: scoped per-iteration precheck v2

`u1/source_worker/u2_integrated_guard_v2/` is a separate candidate snapshot (SOURCE_PIN.json SHA `d33e246a781c4c8f9076c2af6b950a4c1e2a2cdafa263196914fab5c371efb29`). Its scope performs the initial 5M check and appends the actual source-pinned Nerfstudio BEFORE callback after all existing callbacks, validating model step/order and removing itself on exit. Four CUDA-hidden CPU tests with real TrainingCallback and synthetic fixtures pass. `DESIGN.md` records command, source hashes and limits: caller must enter/retain the scope, no actual Trainer/GPU/probe or scheduler reconciliation was run, AFTER refinement abort follows optimizer action, memory can fail below 5M, and U3 replay remains uncovered. No jobs; launch/training remain hard-stopped. Master reviews source and U1/child-spec prerequisites before separately releasing correctness.

## Follow-up: U3 replay internal operation guard

`u1/source_worker/u3_guarded_replay_v1/` contains a source-pinned versioned TopologyTape derivative that invokes an exact typed 5M guard inside `operation` after donor mask substitution, so the historical replay loop's direct local wrapper calls cannot bypass that guard. The scope pins prescribed repeat0 donor receipt/tape, source and aliases and restores aliases/strategy; launch remains blocked. Four CUDA-hidden CPU tests passed, including actual gsplat DefaultStrategy replay on synthetic fields and direct recorded over-cap mask abort before captured function. The first run's fixture lacked `.device` and was corrected; it is preserved in DESIGN.md. No real donor, GPU, scheduler or scientific work. `U2_CORRECTNESS_MINIMAL.md` proposes a separate bounded correctness-only worker with explicit missing code and gates; no such worker or GPU validation currently exists.
