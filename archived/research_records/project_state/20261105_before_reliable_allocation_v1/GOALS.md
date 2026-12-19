# Project goals and cross-session handoff

Last updated: 2026-11-05 21:11 UTC (5 November afternoon, America/New_York).
Master/designator: the original project conversation.
Read `AGENTS.md` first. This file records project objectives and assignments;
it does not itself request creation of an automated agent goal.

## Current direction and pause

The user requested a pause to organize work across sessions. **Do not start new
scientific experiments from this document alone.** The existing authorized
94-fit attribution campaign and all five collectors are now complete. No
additional scientific experiments have been launched. A new explicit worker assignment can authorize
monitoring, analysis, documentation or further experiments within its scope.

Paper 2 is the immediate research priority. Paper 1 is maintained separately.
The user's publication target is a **main-conference-level paper**; a workshop
is not the default target. The research question and eventual method can change
based on the completed FSGR evidence. Proposed directions and prior-art boundaries:
`github/jhapl-nerf/papers/paper2/MAIN_CONFERENCE_DIRECTION_20261105.md`.
Use C94-02/03/04 to select a substantive mechanism/method or structural-quality
contribution before a new experiment campaign. Proposed hypotheses in that note
are not established findings or approval to launch new training.
Publication is an objective, not an established readiness claim. Authors,
affiliations and corresponding email remain pending. Nothing is authorized for
external submission/publication by this file.

## P2 — FSGR: determine whether it helps, then explain why

Objective: isolate repeatable improvements over native Splatfacto and identify
their cause, generalization boundary and cost. Evaluate original components,
their interactions, attention/content controls and fewer-image hypotheses.
Do not assume the original Full architecture or aligned attention is effective.

Primary comparator: native Splatfacto with identical WRIVA poses and matched
training/evaluation protocol. Secondary comparator: Splatfacto with VGGT poses.
Dense recreation and held-out view synthesis are separate tasks. Current
exploration uses validation views, not reserved reporting/test scores.

### Evidence to read first

- Final AUTH-94 results (all 94 fits complete; independently audited 5 November):
  `local_artifacts/fsgr_research/20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.md`
  and `.json`. Completion audit:
  `local_artifacts/fsgr_research/20261105_94fit_completion_audit_v1/COMPLETION.md`.
  These supersede the partial 90-fit status in the 2 November explorer/ZIP;
  the existing HTML and download remain preserved dated snapshots.

- Complete experiment explorer (2 November):
  `local_artifacts/fsgr_research/20261102_all_experiments_explorer_v1/index.html`.
  `REVIEW.md` gives current follow-up priorities; `COVERAGE.json` discloses scope.
  It includes 799 recorded evaluations plus 348 unscored canary/training/failure/plan
  rows, exact settings/source links, seed matrices, CSV/JSON and available images.
  Portable download: `local_artifacts/downloads/fsgr_experiment_explorer_20261102.zip`
  (3.81 GB), or the adjacent same-named folder. All dependencies are real copied
  files with relative links; full-resolution images are deduplicated by exact
  bytes. Open index.html after extraction. Offline file-mode browser QA passed.

- Latest matched-image viewer and summary:
  `local_artifacts/fsgr_research/20261101_component_attribution_v1/index.html`
  and `FINDINGS.md` in the same directory.
- Current frozen attribution design:
  `github/jhapl-nerf/fsgr/docs/component_attribution_protocol_20261101.md`.
- Completed preceding 78-fit campaign:
  `local_artifacts/fsgr_research/20261029_remaining_tests_campaign_v1/RESULTS.md`
  and `RESULTS.json`.
- Native-relative win inventory (dated snapshot, includes controls):
  `local_artifacts/fsgr_research/20261030_native_win_inventory_v1/FINDINGS.md`.
- Working manuscript and project notes:
  `github/jhapl-nerf/papers/paper2/working_draft.md` and `README.md`.
- Architecture illustration: `github/jhapl-nerf/fsgr/FSGR_architecture.png`.
  Inspect the actual file and implementation; earlier chat used different case
  and hyphenation for this path.

### What is established so far

All preceding 78 final 30k fits completed. Some variants have lower validation
means than reused native references, but native-equivalent controls also improve
and repeats diverge. Attention-specific causality is not established. Shifted
attention does not reliably beat the simpler controls in the shared-state study.
The newer t04 dropout combinations did not transfer a benefit.

Completed feature/budget results below are **seed42 only**, DreamSim ↓:

| Protocol / renderer training count | Native | Disabled | Feature beta1e-6 | Feature beta1e-5 | Full beta1e-6 |
|---|---:|---:|---:|---:|---:|
| Dense /100 | .148918 | .159878 | .186851 | .131483 | .204712 |
| Held-out /85 | .267265 | .310038 | .345402 | .310540 | .300049 |
| Held-out /43 | .303956 | .303334 | .302607 | not run | .344671 |
| Held-out /22 | .356147 | .351704 | .362899 | not run | .366969 |

Dense feature beta1e-5 repairs view061 but worsens the other four views. The
43-image feature gain is tiny and single-seed. Full loses native in every
completed setting in that feature/budget block. Neither result establishes
image efficiency or broad improvement. Original beta0.1 feature/Full runs hit
the shared resource limit; those are failures, not scored endpoints.

Twelve saved VGGT-pose native checkpoints were evaluated read-only on the exact
Paper 2 validation identities. Representative matched comparisons:

| Setting | WRIVA native | WRIVA FSGR variant | VGGT-pose native | Seeds |
|---|---:|---:|---:|---:|
| t02 held-out, error quota | .306935 | .277644 | .324725 | 3 |
| t02 held-out, shifted quota | .306935 | .271641 | .324725 | 3 |
| t04 held-out, shifted attention×error, no dropout | .406395 | .396632 | .639799 | 3 |
| t02 dense, feature beta1e-5 discovery | .148918 | .131483 | .120985 | 1 |

These are pipeline comparisons: camera sources differ and WRIVA native already
beats VGGT native in the held-out rows. VGGT calibration saw target RGB for pose
estimation; held-out renderer fitting did not. Initialization was random50k,
not a VGGT point cloud. Do not pool native baselines across different campaigns.

### AUTH-94 — already authorized attribution campaign

**COMPLETE: 94/94 final endpoints verified; 0 running or queued; 0 failed fits
or endpoint-audit failures. All four block collectors and combined collector
22260827 completed successfully.** Independently verified 5 November.

Purpose: explain the previously observed native-relative gains by separating
growth policy, guide content, photometric weighting, feature gradients and
ordinary numerical variability. A positive outcome is not a completion condition.

#### Completed work

- [x] Declare all 94 fits and freeze sources, input identities, settings and plans.
  `20261101_component_attribution_v1/NEW_CAMPAIGN_DECLARATION.json` pins all four
  plans; `PROTOCOL.md` gives the design. Paths here are under
  `local_artifacts/fsgr_research/` unless stated otherwise.
- [x] Prepare six true-native growth prefixes, complete-state restoration and
  first-RGB/loss parity checks. Run the focused17 quota/state checks.
- [x] Pass all 54 correctness canaries: 10 t02 growth, 10 t04 growth, 32 interaction/
  replication and 2 zero-feature-graph controls. All four gates released full fits.
- [x] Submit all 94 full fits and dependent collectors, using `ml_at_uva` / A6000.
  **Do not submit these tasks again.**
- [x] Verify all 94 final endpoints: step 29999, validation-only metrics,
  A6000/account metadata, applicable native-state/initialization checks, identical
  DreamSim identity/weights and matched target/GT identities; all 1540 scored
  PNG hashes verified. Every final-report row matches original metric/audit JSON.
  Both zero-feature controls verified 30000 zeroed
  steps and exactly zero applied feature gradient.
- [x] Complete all four block collections and the combined final report: 30 t02
  growth + 30 t04 growth + 32 feature interaction/replication + 2 zero controls.
  Detailed scientific attribution remains a separate task.

Current audit evidence: `20261105_94fit_completion_audit_v1/STATUS.json`,
`sacct.txt`, `FINAL_REPORT_PARITY.json` and `COMPLETION.md`. Previous 68-fit and
90-fit snapshots remain preserved. No training, rendering or metric scoring was
needed for this completion audit; existing validation outputs were checked.

#### Completed execution receipts

Directory names below are under `local_artifacts/fsgr_research/`.

| Block directory | Verified / planned | Running | Queued | Full array | Collector / state |
|---|---:|---:|---:|---|---|
| `20261101_t02_paired_growth_attribution_v1` | 30/30 | 0 | 0 | 22260102 | 22260103 / complete |
| `20261101_t04_paired_growth_attribution_v1` | 30/30 | 0 | 0 | 22260479 | 22260480 / complete |
| `20261101_feature_interactions_replication_v1` | 32/32 | 0 | 0 | 22260747 | 22260748 / complete |
| `20261101_feature_graph_zero_control_v1` | 2/2 | 0 | 0 | 22260391 | 22260392 / complete |

The last four held-out feature fits (array22260747 indices20/21/26/31) all
completed. There is no remaining execution or collection work in AUTH-94.
Do not submit replacement fits or rerun completed collectors.

Combined collector: **22260827, COMPLETED (exit0:0)**. Final output:
`local_artifacts/fsgr_research/20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json`
and `.md`. **Both exist and contain all94 complete endpoints.**
`ATTRIBUTION_REPORT_SUBMISSION.json` in that directory records dependencies.
The completed 78-fit campaign and 12 VGGT-pose checkpoint evaluations are separate
evidence; they are not part of this 94-fit count.

#### What each block tests

- Growth: actual native/repeat, disabled/repeat, uniform/error/aligned/shifted
  quotas, aligned/shifted attention×error thresholds; shared native prefix,
  complete-state restoration, identical first RGB/loss checks, dropout off.
- Components: missing L1+feature and density+feature combinations with component
  repeats; feature-only beta1e-5 replication at seeds43/44 with native/repeat
  and disabled/repeat controls, dense and held-out.
- Zero-feature graph: keep live teacher computation and the custom photometric
  path but apply zero feature gradient. Beta0 alone takes a different shortcut.
- The final collector retains all 94 declared fits, failures, per-view metrics
  and training-divergence diagnostics. It does not automatically promote a method.

#### Current exploratory leads — no new training authorized

- t04 shifted quota is the strongest current growth lead: mean DreamSim
  0.391381→0.371511;3/3 seed means beat native AND native-repeat,2/3 beat all
  four native/disabled controls,22/45 individual seed/view pairs improve.
  Native/repeat variability is substantial. This is a shifted-map control,
  not evidence of useful aligned semantic attention.
- The same t02 branch wins only1/3 seed means and worsens the mean
  0.282032→0.292141. No consistent cross-capture winner is established.
- Dense seed42 L1+feature scores0.041332 versus L1-only0.047607 and its
  identical-recipe repeat0.163861; the reused discovery native is0.148918.
  Its held-out result is0.312437, worse than reused native0.267265 and both
  L1-only runs0.255839/0.288000. The dense gain did not transfer.
- Fresh dense feature-only seed43 beats both native runs but loses to one
  disabled run; seed44 loses to both native runs. Feature-only has no reliable
  dense replication advantage. Existing Full results remain weaker.
- Newly completed held-out feature-only runs beat native AND native-repeat in
  both fresh seeds: seed43 scores0.263361 vs0.298380/0.269547, and seed44
  scores0.271407 vs0.291684/0.307920. Seed43 beats both disabled controls;
  seed44 loses to disabled-repeat0.255806. Discovery seed42 feature0.310540
  lost to native0.267265, so a3/3 initial-seed advantage is not established.
- Held-out density+feature scores0.325791, improving density-only0.350260 and
  its repeat0.378860 while remaining worse than native0.267265.

The master completed the broad inventory and descriptive comparisons. The
trajectory/selection mechanism audit, new human review and final campaign
synthesis remain open. See the explorer's `REVIEW.md` for exact limits.

#### Worker-ready backlog — master assigns owners

These tasks describe remaining work; they do not independently authorize new
experiments. No worker owns them yet. Use separate output directories and the
handoff convention in AGENTS.md.

1. **C94-01: COMPLETE — execution/integrity audit.** Master verified all94
   final endpoints, all1540 scored PNG hashes, pinned plan identities, applicable
   native-state/initialization checks, metric weight parity, both zero-gradient
   counters and all five successful collectors. Final-report metrics/audits match
   original files exactly. No failures or collector recovery is needed.
   Handoff: `local_artifacts/session_handoffs/C94-01.md`.
   Evidence: `20261105_94fit_completion_audit_v1/` under the research artifacts.

2. **C94-02: attribute growth effects.** Both blocks are complete; descriptive
   comparisons are in the explorer. Complete the mechanism audit. Compare native/repeat,
   disabled/repeat and uniform quota first. Then compare error versus uniform,
   aligned versus error/uniform, shifted versus aligned, and the matched
   aligned/shifted threshold branches against controls. Report seed means,
   per-view deltas, all other metrics, Gaussian counts and compute. Inspect first
   camera/loss/population divergences and growth/ancestor logs. Uniform quota's
   current-state selection is mathematically native-equivalent; a mean gap alone
   cannot demonstrate useful guide information. Distinguish quota and threshold
   interventions. Output: a new analysis directory plus `C94-02.md` handoff.
   Done when: every proposed growth benefit has an explicit control comparison
   and supported, contradicted or unresolved mechanism assessment.

3. **C94-03: attribute feature/loss interactions.** All fits are complete. Now
   compare L1+feature to L1/repeat, density+feature to density/repeat, and feature-
   only to native/native-repeat/disabled/disabled-repeat. Use the pinned seed 42
   discovery results and existing Full/beta0 combinations as declared references;
   keep them distinct from fresh seeds 43/44 and disclose source differences.
   Compare seed 42 feature-only to its live-graph zero-gradient control. Report
   dense and held-out separately, every seed/view, uncertainty and costs. Raw
   pre-zero gradient audits are not applied gradients in the zero control.
   Output: a new analysis directory plus `C94-03.md` handoff.
   Done when: repeatability, component interaction and loss-path explanations
   are assessed without selecting only favorable seeds or images.

4. **C94-04: review the new rendered images.** Build panels from exact scored
   PNGs after the relevant fits finish, with provenance and representative gains
   AND regressions. Inspect building detail, blur, veils/floaters and view
   consistency. Keep AI observations separate from human evidence; previous
   human ratings belong to different model outputs. No claim about important
   regions without independently defined regions and appropriate new review.
   Output: a new visual-review directory plus `C94-04.md` handoff.
   Done when: numerical findings have traceable visual examples and limitations.

5. **C94-05: master synthesis and manuscript decision.** Depends on 01–04.
   Update this board, CURRENT.json and the Paper 2 working materials using the
   final audited evidence. Decide whether a repeatable component benefit, a
   controlled failure/sensitivity finding, or unresolved attribution is supported.
   Identify the smallest justified follow-up rather than launching a sweep.
   Done when: the campaign has one coherent conclusion with supporting tables,
   all negatives retained, and explicit remaining publication requirements.

**Beyond AUTH-94, still needed for publication:** freeze any retained method;
confirm on independent scenes and evaluation data not used for selection;
compare appropriate strong prior methods; report uncertainty and total resource
cost; obtain new blinded human evidence if retaining a perceptual-importance
claim; rewrite the manuscript around the supported finding. Those activities
are not included in the 94 fits and require scoped assignments. The current study
does not yet establish general FSGR superiority, image efficiency or publication
readiness. The pause on new experimental designs remains in effect.

### Human review

`local_artifacts/fsgr_research/20261029_paper2_human_review_v1/index.html`
contains the existing review task. One previously exposed reviewer supplied
60 whole-image and134/144 region ratings on earlier model outputs. Analysis:
`local_artifacts/fsgr_research/20261030_remaining_tests_review_v1/HUMAN_REVIEW_ANALYSIS.json`.
Those ratings are exploratory and cannot be transferred to AUTH-94 outputs.

## P1 — Calibration and rendering benchmark

Objective: a controlled 3×2 diagnostic study of pose source (WRIVA/COLMAP/VGGT)
and renderer (Nerfacto/Splatfacto), with DreamSim primary, other image metrics,
capture-geometry interactions and a method-specific failure taxonomy. FSGR is
outside its factorial table. A CVPR2027 workshop is a possible direction; no
specific workshop or submission deadline is confirmed here.

Current canonical cohort:216/216 A6000 renderer fits, seeds42/43/44. Fixed
spatially distributed evaluation views and nested training-only subsets replace
the original misleading100%/90% split-topology comparison. Dense reconstruction
and held-out protocols remain separate; held-out-assisted calibration is
disclosed. t02/t04 are from the same campus, and COLMAP has partial target
support; preserve common-support and full-target distinctions.

Start with `github/jhapl-nerf/papers/paper1/README.md` and `RESEARCH_STATUS.md`.
Canonical manuscript source: `github/jhapl-nerf/papers/paper1/manuscript.tex`.
Current package:
`local_artifacts/paper1_publication/manuscript_harmonized_20261028/`
(`readiness.json` records remaining limits).
Canonical review:
`local_artifacts/paper1_publication/human_review_harmonized_20261028/index.html`.
AI review exists separately and does not replace human verification.
Next assignment, when requested: manuscript/readiness audit and human-review
integration, keeping the all-A6000 cohort authoritative. Do not rebuild using
the historical mixed-hardware pilot by accident.

## OPS — How to split work between sessions

Master owns goal/prioritization changes and assigns nonoverlapping tasks. Worker
sessions can read the same artifacts but should own separate output directories
or explicitly assigned code/manuscript files. Do not use this shared board as a
simultaneous scratchpad. No worker tasks are assigned by this document alone.

Copy this into a new session, filling the brackets:

> Work in `/sfs/gpfs/tardis/home/qzf7nj/nerf`. Read AGENTS.md and GOALS.md.
> You are a worker for the master/designator conversation.
> Task ID: [P2-results-audit-001]. Objective: [bounded outcome].
> Allowed actions: [read-only analysis / edit named files / specific training].
> Owned outputs: [unique paths]. Do not edit: [other active files].
> Done when: [concrete evidence and checks].
> Leave a handoff in local_artifacts/session_handoffs/[task-id].md and return
> its path, findings, changed files and remaining decisions. No extra experiments
> or external publication beyond this assignment.

Useful separate assignments: campaign/status audit; FSGR component mechanism
analysis; exact-image visual review; literature/novelty audit; Paper1 manuscript
audit. Assign implementation changes and experiment launches explicitly so
workers do not independently change a shared design.

At completion the master reviews the worker handoff, records accepted findings
and updates this board. Chat memory is supplementary; paths, manifests, pinned
sources, raw results and concise handoffs are the durable project record.
