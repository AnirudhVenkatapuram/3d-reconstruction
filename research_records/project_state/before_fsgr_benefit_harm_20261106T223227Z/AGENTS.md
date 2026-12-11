# Working instructions

Read GOALS.md and PLAN.md at session start. GOALS records objectives/current
state; PLAN records ordered work, budgets, gates and stopping rules. Read the
linked evidence for the assigned phase rather than the entire conversation.

## Current master focus — 6 November 2026

The user selected an understanding-centered Paper 2 and requested a bounded
execution/management plan. U0 literature and the master plan design are complete.
The user reopened U1; its novelty check is complete but did not clear the broad
claim. U1 data, control and implementation checks remain. U2–U5 are NOT_RELEASED.
U6 has a previous terminal gap synthesis, now historical. Read GOALS.md,
PLAN.md and papers/paper2/UNDERSTANDING_LITERATURE_REVIEW_20261106.md in the nested
repo. Six confirmation datasets are now acquired, but camera/exposure locks,
complete comparator-overlap assessment and U3 event/tape feasibility remain incomplete. No
scientific fit or GPU correctness probe was submitted. The staged330 GPU-hour
ceiling is a planning envelope, not released work. Child specs, correctness gates
and phase decisions precede scientific jobs.
Structure preservation and sparse-view efficiency remain parked alternatives.

## Closed method cycle status — 6 November 2026

The bounded reliable-allocation cycle has ended in terminal NO_GO. R3's frozen
remedy failed its scientific gates; R4 was not run; R5 is complete. Read GOALS.md
and the final PLAN execution decision. No further experiment in this cycle or
parked alternative is active. A new master/design decision is required before
another method, sweep or cap expansion. Existing negative/positive evidence stays
preserved. Read-only interpretation and reporting can continue.

## Active authorization

On 6 November 2026 the user selected explanation of guidance, allocation and
held-out failure risk, then requested this new plan. Main-conference publication
is the target, not a readiness claim. A new winning method is OPTIONAL; novel,
controlled, independently replicated knowledge is required. Do not reuse JRTG's
method-win gate as the acceptance criterion for this understanding study.

On an instruction to execute the new plan, proceed sequentially within its phase
caps/gates; routine passing transitions need no repeated permission question.
Freeze child specs before outcomes, preserve every negative and uncertainty,
and distinguish directional support, bounded equivalence and inconclusive precision.
Stop at failed evidence gates/caps and synthesize at U6. No quality-based reruns,
extra seeds, threshold sweeps, new remedies or automatic parked alternatives.
Later explicit user instructions take precedence.

## Sessions and files

- The original conversation is master/designator and owns priorities, GOALS/PLAN,
  phase decisions and manuscript framing.
- Workers get a phase ID, bounded scope, owned files, deliverables and done criteria.
  Use separate output directories; coordinate shared edits. Preserve the dirty
  Git tree and other sessions' work. Use isolated worktrees when useful while
  respecting frozen absolute experiment paths.
- Handoff: local_artifacts/session_handoffs/<task-id>.md, with owner/date/status,
  completed changes/checks, evidence paths, running jobs/dependencies, limits,
  next action and decisions. Workers edit the shared board only if assigned.
- No subagents unless explicitly requested or required by applicable instructions.
  No external messages, pushes, publication or submission without authorization.
  Author identities remain pending.

## Workspace and execution

- Root: /sfs/gpfs/tardis/home/qzf7nj/nerf (alias /home/qzf7nj/nerf).
- Git root: github/jhapl-nerf/. Implementation: fsgr/ below it. Manuscripts:
  papers/paper1/ and papers/paper2/. Run Git commands in the repository.
- Artifacts: local_artifacts/fsgr_research/, frequently linked to
  /scratch/qzf7nj/wriva/fsgr_research/. Active outputs are in GOALS/PLAN.
- Native Python: /home/qzf7nj/.conda/envs/ns2/bin/python. Frozen campaign scripts
  define CUDA/modules and metric environments; do not assume login-shell packages.
- GPU jobs: --account=ml_at_uva --partition=gpu --constraint=a6000 --gres=gpu:1.
  Require actual NVIDIA RTX A6000; never torrey_group. At most 2 concurrent GPU
  jobs in the active plan. CPU bookkeeping also uses ml_at_uva.
- Inspect PLAN/spec/execution receipts, squeue and sacct -X before submission.
  Pending dependencies are not automatically failures. Avoid duplicate tasks.
- Enforce the two-GPU limit globally across probes, teacher extraction, fitting,
  scoring and rendering. Two arrays each throttled%2 permit four jobs and are
  invalid here. Use a central phase array%2 or two serialized lanes. Verify the
  CPU partition for bulk bookkeeping; no sustained GPU/trace work on login nodes.
- Every task needs phase/scene/seed/repeat/arm, source/input hashes, Slurm ID and
  accounting state. Use CPU prepare -> GPU correctness -> CPU release -> GPU
  array/metrics -> CPU audit -> written phase decision. Do not prequeue unopened
  scientific phases. Native donor dependencies do not select by quality.

## Integrity and interpretation

- Existing sources, specs, checkpoints, scored images, metrics and raw ratings are
  immutable. New work uses dated directories and source/input hashes. Infrastructure
  corrections use versioned recovery with a reason; retain the original failure.
- Preserve every seed, negative result and resource failure. No quality-based
  reruns/stopping. Respect phase caps and the common 5M population resource abort;
  a resource abort is not an algorithmic point cap.
- Forks must restore parameters, optimizers, schedulers, scaler, strategy, RNG,
  cameras/queues and match first RGB/loss. Native means actual SplatfactoModel;
  guidance-disabled FSGR is a separate control.
- Topology replay is a causal intervention, not a deployable method. Current-state
  native quotas do not imply equal final populations across independent runs.
- A matched-count claim requires prescribed exogenous typed event counts and
  audited population trajectories. Count equality does not equalize primitive
  footprints, effective capacity or rendering cost. Label quota/replay arms as
  diagnostics; never silently pad invalid masks or transfer them across lineages.
- Separate feature-to-parameter and feature-to-ADC routes. Gradient-routing
  controls must preserve continuous gradients and extra-computation paths before
  the intended intervention. Genuine-map/null controls must preserve normalization
  and input transforms. An architecture diagram or a map overlay is not a test.
- Record renderer-training, teacher-context and calibration RGB exposure separately.
  Held-out renderer targets are excluded from fitting and teacher context. Dense
  recreation includes targets deliberately; target-assisted calibration is disclosed.
- Existing validation guides discovery. Lock new methods/endpoints before fresh
  confirmation; no reporting-test tuning or hidden test-view latent optimization.
- DreamSim is lower-better. Retain PSNR/SSIM/LPIPS, counts, total cost and new
  prospective tail endpoints. Historical unfavorable results are not redefined away.
- Primary confirmation uses one frozen held-out mean-DreamSim contrast; retain
  tail/risk endpoints and metric conflicts. Practical margins are0.005 mean and
  0.010 tail DreamSim, not human perceptual thresholds. Nonsignificance is not
  equivalence; uncertain intervals are an explicit unresolved result. Choose the
  claim after discovery but before fresh confirmation; no test-scene tuning.
- Separate per-view/seed/capture effects and aggregate means. Average gains need
  not win every run, but do not prove significance, geometry or causality. The two
  campus captures are not independent sites; correlated views are not independent runs.
- Native repeats reveal sensitivity; do not assign all differences to guidance or
  dismiss all gains as noise. Trace counts precede AFTER_TRAIN_ITERATION callbacks;
  align growth events accordingly. Rule out harness-specific artifacts first.
- Keep observational correlations, mechanism-test evidence and hypotheses distinct.
  AI visual observations are not human ratings. Old ratings do not transfer to
  new outputs. Geometry claims require evidence beyond attractive fly-throughs.
- Paper 1's factorial benchmark stays separate. Camera-source effects are not
  learned-guidance effects. The architecture diagram is a hypothesis, not proof.

## Stopping and continuity

A phase ends in PASS, FAIL or an explicit infrastructure/data gap, with all tasks
accounted for. Stop the current cycle at a failed scientific gate, exhausted cap
or completed final decision. Do not activate parked alternatives automatically.
Record the next eligible action and running jobs; do not cancel them because a
session changes focus. Root Markdown files live outside the nested Git repo and
must be preserved separately. Previous versions, including the SSAS blueprint,
are archived at local_artifacts/project_state/20261105_before_reliable_allocation_v1/.

The complete previous root plan/goals are also archived at local_artifacts/
project_state/20261106_before_understanding_plan_v1/. New study base:
local_artifacts/fsgr_research/20261106_understanding_allocation_v1/.
PLAN defines U1–U6 run matrices,330h maximum, enough-evidence checklist and terminal
SUPPORTED_EXPLANATION / SCOPED_FINDING / NO_NEW_EXPLANATION /
INCONCLUSIVE_PRECISION / INFRASTRUCTURE_OR_DATA_GAP states. These are research
outcomes, not conference acceptance guarantees. End with all tasks accounted for.
