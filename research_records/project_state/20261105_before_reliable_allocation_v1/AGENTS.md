# Workspace instructions

Applies to this workspace and its descendants. Start every session by reading
this file and `GOALS.md`. Read only the linked evidence needed for the assigned
task; the full conversation and chronological logs are not required context.

## Workspace map

- Workspace: `/sfs/gpfs/tardis/home/qzf7nj/nerf`
  (`/home/qzf7nj/nerf` is an alias).
- Git repository: `github/jhapl-nerf/`. Run Git commands there.
- Implementation: `github/jhapl-nerf/fsgr/`.
- Manuscripts: `github/jhapl-nerf/papers/paper1/` and `papers/paper2/`.
- Experiment artifacts: `local_artifacts/fsgr_research/`; many dated directories
  link to `/scratch/qzf7nj/wriva/fsgr_research/`.
- Paper 1 artifacts: `local_artifacts/paper1_publication/` and
  `/scratch/qzf7nj/wriva/paper1_v2/`.
- Historical research index: `local_artifacts/fsgr_research/CURRENT.json`.
  The latest dated evidence and actual scheduler receipts take precedence over
  stale status text. `GOALS.md` is the cross-session navigation and task board.

These two root Markdown files are outside the nested Git repository. Preserve
them when moving the workspace; a repository clone alone will not contain them.

## Master and worker sessions

- The original conversation is the master/designator session. It maintains
  priorities, assigns tasks, reconciles evidence and decides manuscript framing
  with the user. Another session is not automatically the master.
- Worker sessions carry out a bounded user/master assignment. Read its goal ID,
  scope, permitted actions, owned files and acceptance criteria before editing.
  An explicit new user assignment can resume that scope while other work pauses.
- Respect authorization already recorded by the user. Do not ask again for
  routine actions within the assigned scope, and do not expand the scope into
  unrelated experiments or publication.
- Coordinate overlapping edits. Prefer separate output directories; use an
  isolated worktree when useful, accounting for pinned absolute experiment paths.
  Inspect the existing dirty tree and preserve other sessions' changes.
- Master owns the objectives, priorities and shared task-board edits in GOALS.md.
  Workers write their handoff to `local_artifacts/session_handoffs/<task-id>.md`
  and report its path. Create the directory when needed. This avoids concurrent
  rewrites of the shared board. A user can explicitly assign a worker to update it.
- No worker should launch additional subagents unless explicitly requested or
  required by applicable instructions. Separate user-opened sessions are fine.

## Experiment execution and preservation

- GPU jobs must use Slurm account **`ml_at_uva`**, partition `gpu`, with
  **NVIDIA RTX A6000** (`--constraint=a6000 --gres=gpu:1`). Do not use
  `torrey_group`. Record actual hardware, account, seeds and job IDs.
- Training environment: `/home/qzf7nj/.conda/envs/ns2/bin/python`. Use each
  campaign's frozen shell scripts for modules, CUDA and metric environments.
  Do not assume the login-shell Python has the required dependencies.
- Before submitting anything, inspect existing `execution.json`, PLAN/spec
  files, `squeue` and `sacct`. Pending dependency jobs are not necessarily stuck.
  Avoid duplicate runs. Use `sacct -X -j <ids>` for array-task state when needed.
- Existing campaigns are frozen. Never edit their copied source, specifications,
  checkpoints, scored images, raw ratings or metrics in place. New interventions
  get a new dated directory with pinned code/input hashes and declared controls.
- Keep failed runs, negative results and resource failures in the record.
  Correct infrastructure/collector errors in a versioned recovery with a reason;
  do not rerun a seed because its quality was poor.
- Use applicable correctness gates before full training. Preserve a campaign's
  declared budgets and resource limits; current FSGR campaigns share a 5M
  Gaussian abort, not an algorithmic population cap.
- Do not cancel existing jobs or change scheduler dependencies merely because a
  conversation changes focus. Record whether a pause includes cancellation.
- Do not publish, push, submit manuscripts, or contact others without explicit
  authorization. Author identities remain pending until supplied.

## Scientific interpretation

- Paper 1 is the WRIVA/COLMAP/VGGT × Nerfacto/Splatfacto diagnostic benchmark.
  Paper 2 is FSGR compared with native Splatfacto, primarily using identical
  WRIVA poses. Do not mix their tables or credit a pose-source gain to FSGR.
- Record three exposures separately: renderer training RGB, teacher context RGB,
  and calibration RGB. Dense recreation deliberately includes evaluation images
  in renderer fitting. Held-out renderer evaluation excludes them from fitting.
  Existing target-assisted calibration can still see them for pose estimation.
- Validation images guide exploration. Reserved reporting/test images are not
  another tuning set. Compare the same target identities, GT pixels, metric
  weights, training budget, exposure protocol, hardware and seeds; disclose any
  remaining differences. Historical test and current validation means cannot be
  substituted for one another.
- DreamSim is primary and lower is better. Also report PSNR/SSIM/LPIPS when
  available. A lower mean does not imply every view improves, statistical
  significance, geometric accuracy, image efficiency, or a causal mechanism.
- Distinguish actual native Splatfacto, guidance-disabled FSGR, individual
  components, modified variants and Full FSGR. Do not call every variant a win
  for the Full architecture. VGGT-pose Splatfacto is not automatically a
  VGGT-point-cloud-initialized or original-3DGS-code baseline.
- Current t02/t04 captures are trajectories of one campus, not independent sites.
  Identical seeds can still produce different CUDA optimization trajectories;
  native and disabled repeats are important controls.
- Keep AI visual observations separate from human ratings. Preserve missing
  ratings and prior-exposure flags; never transfer old ratings to new images.
- The FSGR architecture diagram is a hypothesis, not proof that a mechanism is
  implemented or effective. Verify the implementation and supporting evidence.

## Handoff requirements

Use this compact structure in the assigned handoff file:

1. **Task / owner / date / status:** include the goal ID and bounded assignment.
2. **Work completed:** concrete changes, file paths, commands and checks.
3. **Evidence:** exact artifact paths, experiment IDs and supported conclusions.
4. **Still running:** Slurm IDs, dependencies, output paths and collection steps.
5. **Limits / failures:** confounders, regressions, unresolved checks and blockers.
6. **Next action:** the smallest useful next step and what needs a master decision.

Keep GOALS.md concise and current. Put detailed results in dated reports and
link them. Do not make a reader reconstruct the project from chat history.
