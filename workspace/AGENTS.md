## User concurrency override — 16 November 2026

The user removes the internal16-GPU project-wide maximum and requests no
per-array throttles for future submissions. Use available scheduler/account/QoS
capacity without an internal concurrency cap. This supersedes all earlier
internal two-/sixteen-GPU and array-throttle rules. Existing scientific gates,
per-job resource/time budgets, frozen paired hardware requirements and account
preferences remain in force. Do not bypass scheduler limits or alter frozen
scientific comparisons. Running arrays are unchanged unless explicitly updated.

## Authoritative current state — 15 November 2026

This section supersedes inconsistent historical status, phase-size and budget
statements below. Preserve all historical evidence. Main-conference publication
through a new causal understanding result remains primary and is NOT achieved.
Work in this session; subagents only for explicitly authorized bounded parallel
work. Global maximum16 project GPUs; prefer ml_at_uva. Current paired work stays
on frozen RTX A6000. No fresh B4 outcome fits are released.

- AUTH-94: all94 endpoints audited. Growth blocks use t02/t04 seeds42/43/44;
  feature/control blocks use t02, with heldout and target-included reconstruction
  kept separate. Three-seed descriptive consistency is not independent confirmation.
- Core44: all44 endpoints validated with one preserved infrastructure recovery.
- Attention16: ALL_16_VALIDATED in publication_revision_20261113_v1/
  RECOVERED_ATTENTION_AUDIT.json. Recovery22956570 and collector22956640 completed.
  Aligned C11-C00 mean DreamSim is +.042349,+.017870 at seeds42/43 (harm),
  contradicting core44 aligned benefits -.04645,-.02935. This contradiction is
  also present in PSNR/SSIM/LPIPS; reconcile sources/execution before mechanism claims.
- Within attention16 C11, permuted-aligned improves all four metrics at both seeds:
  DreamSim -.030918,-.014145; PSNR +.3071,+.6470 dB; SSIM +.0062,+.0064;
  LPIPS -.0207,-.0174. Scoped promising finding, not proof of general attention
  uselessness, native superiority, or fresh-scene reproducibility.
- Permuted C11-C00 DreamSim: seed42 -.023373; seed43 +.006083. PSNR/SSIM/LPIPS
  improve at both seeds, so preserve the metric conflict.
- DreamSim-only ten-pass scoring:23006703 failed before scoring (wrong environment).
  Recovery23010789 completed: all ten passes exactly match original per-image
  scores, zero scoring variation. Use /scratch/qzf7nj/conda/envs/
  fsgr_dreamsim_recovery/bin/python for DreamSim0.2.1 open_clip_vitb32. This is
  scoring repeatability, not training replication or human preference evidence.
- User-requested execution repeat23010867: tasks9(C00) and13(C11), t04 seed43
  permuted, both RUNNING at this update (~6h elapsed). Same frozen prefix/settings,
  new outputs; retain originals regardless of quality. Spec/launch sources:
  permuted_seed43_repeat_20261115_v1/. At most2 GPUs;24h/task ceiling,48 allocated
  GPU-hour maximum. This explicit repeat authorization grants no extra repeats.
- Diagnostics: CPU replay22956641 and GPU replay22958899 pass identical-input
  optimizer checks; actual hook probes22958901 pass nonmutation checks. These
  narrow checks do not waive the original sparse-scale independent-run parity
  failure or prove all-step equivalence. Full-history summary audit passed1845
  events; exact permutation histograms rely on runtime assertions, not saved arrays.
- External12 prefixes exist with matching hashes. Independent restoration
  array22967151 FAILED all12 rows; root cause not yet diagnosed. Initial22967148
  was cancelled for generated cwd error and preserved. B4 restore/teacher gates
  remain open. Prefix metadata alone is not fresh-process restore evidence.
- All heldout campaigns use85% renderer training: t02 85/100, validation5,test10;
  t04 255/300,validation15,test30. Attention16 uses t04 only; core44 uses both.
  AUTH-94 reconstruction fits use100% t02 including evaluation RGB. Supplied
  all-view SfM is target-assisted calibration; distinguish this from renderer
  and teacher RGB exposure. The100 directory label is an image budget, not a
  heldout training percentage. No independent external-scene quality confirmation.

Next work and release gates are owned by the current PLAN.md section.

---

## Preserved historical instructions and execution record

# Working instructions

Read GOALS.md and PLAN.md at session start, then the linked evidence for the
active phase. GOALS is the current state; PLAN owns ordered work, budgets,
release gates and stopping rules. Preserve historical evidence and dirty files.

## Current master focus — 6 November 2026

The user selected an understanding-centered Paper 2 on:
**Under what conditions does feature guidance change from helping to harming
unseen-view quality, and which interaction in training causes that change?**

Main-conference publication is the primary objective. A winning new method is
optional; novel, controlled, useful and independently confirmed knowledge is
required. FSGR/AUTH-94 is the discovery case, not a publication-ready result.

B0 redesign/novelty review is COMPLETE with CONDITIONAL_GO_TO_FEASIBILITY.
Read `github/jhapl-nerf/papers/paper2/FSGR_BENEFIT_HARM_NOVELTY_20261106.md`.
B1 is READY_CPU on execution instruction; B2–B6 are NOT_RELEASED. The current
request was planning and literature review. No new scientific or GPU job was
submitted. The 324 GPU-hour cap is a planning ceiling, within the former 330-hour
envelope. It releases no work and guarantees no statistical power or acceptance.

The former U1–U6 allocation/alignment plan is SUPERSEDED. Old child specs and
release receipts do not authorize this matrix. Prior roots are archived at the
path recorded in the new base's `b0/ROOT_ARCHIVE.json`. R0–R5/JRTG remains terminal
NO_GO; no method-cycle reopening is implied. Paper1 stays separate and paused.
Camera-error recovery, structure preservation, sparse-view methods, new remedies
and parameter/teacher searches remain inactive.

## Authorization and collaboration

- On a later instruction to execute, proceed sequentially through PLAN gates
  within caps; passing routine transitions do not need repeated permission.
- Freeze child specs before outcomes. Stop at failed scientific gates/caps and
  synthesize at B6. Preserve negatives and unresolved precision. No quality-based
  reruns, extra seeds, threshold sweeps or automatic alternative activation.
- Work in this single session. No subagents unless explicitly requested later.
  If workers are later requested, give phase, bounded scope, owned files,
  deliverables and done criteria; use separate output directories/worktrees.
- The master owns priorities, root state, phase decisions and manuscript framing.
  Preserve the dirty Git tree and other sessions' work. No external messages,
  pushes, publication or submission without authorization. Authors remain pending.
- Handoff: `local_artifacts/session_handoffs/<task-id>.md`, with owner/date/status,
  changes/checks, evidence, running jobs/dependencies, limits and next decision.

## Workspace and execution

- Workspace: `/sfs/gpfs/tardis/home/qzf7nj/nerf` (alias `/home/qzf7nj/nerf`).
  Git root: `github/jhapl-nerf/`; implementation: `fsgr/`; papers: `papers/paper2/`.
- Active base: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/`.
  Artifacts can link into `/scratch/qzf7nj/wriva/fsgr_research/`.
- Native Python: `/home/qzf7nj/.conda/envs/ns2/bin/python`. Frozen scripts define
  CUDA/modules/metrics; do not assume the login environment matches jobs.
- GPU requests: `--account=ml_at_uva --partition=gpu --constraint=a6000 --gres=gpu:1`.
  Verify actual NVIDIA RTX A6000. Never use torrey_group. CPU work uses ml_at_uva.
- Inspect PLAN/specs/receipts, squeue and sacct -X before submission. Do not
  duplicate tasks or treat pending dependencies as failures. Never cancel an
  unrelated job because this session changes focus.
- At most TWO concurrent project GPUs across probes, teacher work, fitting,
  scoring and rendering. Use one central array%2 or two serialized lanes.
  Multiple arrays each%2 are invalid. Verify the CPU partition for bulk work;
  no sustained GPU/trace work on login nodes.
- Each row records phase/scene/seed/repeat/arm/context/objective/engine, source/
  input hashes, Slurm ID and accounting state. Planning rows with null hashes
  are not release authority. Use CPU prepare -> GPU correctness -> CPU release
  -> GPU array/metrics -> CPU audit -> written decision. Never prequeue unopened
  scientific phases. Count preparation/failures/recovery against phase caps.

## Scientific integrity and interpretation

- Existing sources, frozen specs/checkpoints, images, metrics and ratings are
  immutable. New work uses dated directories and hashes. Infrastructure repairs
  are versioned with reasons; preserve the original failure and recovery counts.
- Preserve every seed, negative and resource failure. Common 5M population abort
  is a resource guard, not an algorithmic count cap. No quality-based stopping.
- Distinguish execution-repeat, seed, scene/component and metric/protocol
  differences. AUTH-94 is not 94 independent replications. The two campus captures
  are not independent sites, and correlated views are not independent runs.
- Forks restore parameters, optimizer bindings/state, schedulers, scaler,
  strategy, RNG, cameras/queues and first RGB/photometric loss. Actual native
  means SplatfactoModel; disabled FSGR remains a separate wrapper control.
- Four route arms independently assign feature gradients to parameter updates
  and direct ADC statistics. All execute the same extra computation. Preserve
  the correct vector/absolute-gradient aggregation order and scaling semantics.
  Verify parity at the same restored state; later histories may diverge.
- C00 is a live-graph sham, not just beta=0. C01 is an ADC-only diagnostic.
  CS is a global gradient-magnitude control, not a matched-count policy.
  A diagram or source route is not evidence that a held-out effect occurred.
- Removing direct feature-to-ADC influence does not remove indirect influence
  through changed parameters/RGB gradients. Report controlled policy effects;
  do not claim a unique mediated percentage or pure continuous effect.
- Growth-map off/on is the primary condition. Shifted maps are discovery nulls;
  preserve transforms/histogram and demonstrate actual manipulation. Never
  promote a favorable null setting into the primary final condition.
- Counts/costs are outcomes. Equal final counts do not equalize capacity or
  rendering cost. Any future beyond-count claim needs prescribed exogenous
  typed events and audited populations; no silent mask padding/cross-lineage
  transfer. Old replay is a diagnostic oracle, not a deployed method.
- Record renderer-training, teacher-context and calibration RGB exposure
  separately. Held-out targets are excluded from fitting and teacher context.
  Disclose target-assisted official SfM. Dense target-included reconstruction
  is not held-out generalization. No test-view latent/camera/appearance fitting.
- Existing outcomes guide discovery only. Freeze claim/analysis before fresh
  confirmation; no test-scene tuning or favorable subgroups/checkpoint selection.
- DreamSim is lower better. Primary confirmation is the frozen held-out mean
  condition interaction and its prespecified contrast family, per PLAN. Retain
  tails, PSNR/SSIM/LPIPS/counts/costs and every conflict. Margins 0.005 mean and
  0.010 tail are engineering tolerances, not human perceptual thresholds.
- Sign reversal requires benefit and harm supported separately. An interaction
  alone is not reversal. Nonsignificance is not equivalence; report uncertain
  intervals explicitly. Six confirmation scenes do not guarantee precision.
- Native repeats reveal sensitivity without proving all gains are noise.
  Align trace counts with AFTER_TRAIN_ITERATION callback order. First exclude
  harness-specific artifacts; historical repeat gaps are not treatment effects.
- Keep observations, hypotheses and causal intervention evidence distinct.
  Geometry requires suitable geometry measurements; AI observations are not
  human ratings; old ratings do not transfer to new images. Feature-training
  LPIPS transfer needs its aligned secondary metric disclosed.
- Paper1's camera/factorial benchmark is separate. The two-component study with
  saliency-weighted RGB/dropout off is not historical full FSGR. General claims
  require the prescribed fresh-scene, implementation and objective checks.

## Stopping and continuity

Each phase ends in PASS, FAIL or explicit data/infrastructure gap, with all
tasks accounted for. End at B6 after the last eligible phase. No replacement
scene/seed/remedy to rescue an unfavorable scientific result.

Terminal outcomes: SUPPORTED_EXPLANATION, SCOPED_FINDING, NO_NEW_EXPLANATION,
INCONCLUSIVE_PRECISION, INFRASTRUCTURE_OR_DATA_GAP. Only supported new knowledge
meeting the publication checklist is an intended manuscript candidate. State
explicitly when the main-conference goal is unmet. Acceptance is never guaranteed.

Root Markdown files live outside the nested Git repo and must be archived
separately. Old archive locations remain preserved; current redesign provenance
is in `b0/ROOT_ARCHIVE.json`. Record the next eligible action and running jobs.

> **User update, 6 November 2026:** Both the FSGR improvement track and the
> benefit/harm understanding track are authorized to begin. See
> `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/TWO_TRACK_START_20261106.md`.
> Work in one session. B1 preparation is open; scientific phases remain gated.
> The method track requires its own frozen specification and budget before jobs.

> **User direction, 7 November 2026:** Understanding has substantially higher
> priority. Improvement means held-out performance on the real t02/t04 campus
> captures. Retain independent external scenes for broader claims, and audit
> prior reporting-test exposure before calling any t02/t04 evaluation fresh.
> Both tracks are authorized to proceed through their existing gates; no extra
> budget or scientific phase is released by this note. Causal estimands and
> limits: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/CAUSAL_INTERPRETATION_20261107.md`.

> **User concurrency and matrix override, 7 November 2026:** The user explicitly
> replaces the former project-wide two-GPU limit with a global maximum of 16
> concurrent project GPUs across all phases and arrays. Use one %16 array or
> another coordinated global limit; do not run multiple %16 arrays independently.
> The user authorizes `ml_at_uva`, `spinquest_standard` and `torrey-group`, but
> prefer ml_at_uva and do not use another account without verifying association
> and a real scheduling advantage. Core discovery is 44 fits per PLAN; smoke,
> parity, actual checkpoint/score integration and scientific/data gates still
> apply. Do not equate task completion with parity within tolerance or science
> release. User authorizes submission of the 44-fit array once specified numerical
> parity and integrated checkpoint/evaluation tests pass, subject to these gates.
