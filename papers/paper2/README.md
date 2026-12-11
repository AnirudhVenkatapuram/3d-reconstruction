# Current status: 6 November 2026

The bounded understanding-study master plan is now prepared in root PLAN.md and
GOALS.md; U1 novelty/source/data audit is next. It defines component/routing,
allocation replay, matched-count/null, independent-scene and implementation-transfer
tests, with evidence gates and terminal stopping rules. The planning maximum is
300 full fits plus40 local forks,330 GPU-hours, released only through the phase
gates on execution. No new job was launched when preparing this plan. History
and the failed JRTG method decision are preserved.

The user has selected an understanding-centered Paper 2 as the current literature/
design focus. The [primary-source review and comparison of directions](UNDERSTANDING_LITERATURE_REVIEW_20261106.md)
identifies close prior work, candidate questions and evidence gaps. A winning
new method is optional for this direction; novel, generalizable evidence is
required. No new experiment or budget is active. The completed method cycle
below remains a preserved negative result.

The bounded reliable-allocation cycle is complete with **NO_GO** for the frozen
JRTG method. All 30 final fits were valid, but perceptual quality and ablation
gates failed; independent-scene confirmation was not run. R2's positive joint-
history replay diagnostic remains supported within its limits. Main-conference
publication readiness is not established. See the [current outcome and evidence](RELIABLE_ALLOCATION_OUTCOME_20261106.md)
and root GOALS.md/PLAN.md. The dated historical materials below are retained.

# Paper2 working materials

**1 November update: the preceding 78/78 final fits are complete.** Full FSGR
loses to native in every completed feature/budget setting. Feature-only beta1e-6
at43 heldout training images gives0.302607 versus native0.303956 and disabled
0.303334: a small single-seed difference. The dense beta1e-5 gain remains a
one-view repair with regressions on the other four views.

Twelve saved VGGT-pose Splatfacto checkpoints have now been evaluated read-only
on the exact Paper2 validation views. Three-seed heldout means are t02 error
quota0.277644 versus WRIVA-native0.306935 and VGGT-native0.324725; t04 static
shifted attention×error without dropout0.396632 versus0.406395 and0.639799.
The dense feature1e-5 discovery loses to matched-seed VGGT-native0.131483 versus
0.120985, despite beating its WRIVA-native0.148918. Pose source and calibration
exposure differ: VGGT calibration uses target RGB for camera estimation, while
heldout renderer fitting excludes those targets. These are pipeline comparisons,
not pure guidance effects or VGGT point-cloud initialization.

A new94-fit attribution campaign is running behind correctness gates:60 shared
native-state growth forks across both captures;32 missing component interactions
and locked feature-seed replications;2 live-feature-graph controls with zero
applied feature gradient. Actual native/repeat and disabled/repeat arms distinguish
guide information from optimization variability. All GPU work uses ml_at_uva/A6000.
[Protocol](../../fsgr/docs/component_attribution_protocol_20261101.md).
[Matched-image viewer and complete findings](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261101_component_attribution_v1/index.html).
The dated30 October snapshots below are preserved; their pending-fit counts
are superseded by this update. Authors remain pending.


[Native-win inventory,30 October](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261030_native_win_inventory_v1/FINDINGS.md)
lists64 canonical cohort/variant comparisons with their fixed native reference,
including all negative means and controls in the linked CSV/JSON. Twenty-five
have lower mean DreamSim, including guidance-disabled controls; this count is
not a method-success rate or causal attribution. The most seed-consistent t02
quota comparisons include uniform10/15 and error11/15 improved view pairs.
Shifted quota improves all three seed means but only5/15 view pairs. Native
reference reuse and the lack of a completed positive Full-architecture result
remain explicit.

**30 October snapshot:66/78 final fits complete.** All33 shared-state forks,
21 t04 diagnostic fits and4 zero-feature combination controls are complete;
8/20 feature/budget fits have finished. Paired DreamSim means: disabled0.271870,
dropout-only0.271126, aligned0.288915, shifted0.282985. Shift beats the first
aligned branch in only1/3 seeds and loses to simpler control means. t04 means
aligned0.432346/shifted0.419139 versus zero0.406502/repeat0.370207 also fail to
establish transfer benefit. Dense feature beta1e-5 lowers the one-seed mean
0.148918→0.131483, but fixes061 while worsening every other view; it is not a
broad or heldout improvement. Four heldout feature fits are running and eight
reduced-budget cases remain queued.

One human submission is validated:60 whole-image ratings and134/144 local
ratings, with no blank-value imputation. On regions rated for all four methods,
view-equal clarity means are native1.994, disabled2.161, aligned1.872 and
shifted2.106 (0–3,higher better). These rate the EARLIER independent-start images,
not the new paired/t04 models. One previously exposed reviewer supplies
exploratory evidence, not significance or an independent human study.
[Results, exact-image viewer and human analysis](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261030_remaining_tests_review_v1/index.html).
The canonical final report remains pending; no new training was launched for
this snapshot and no reporting-test scores were used.

**New remaining-tests campaign,29 October2026:** the user authorized paired
attention-placement/content controls, t04 diagnostic replication, and completion
of low-weight feature and nested-image-budget comparisons. The declared blocks
contain33 paired forks,21 t04 fits and24 feature/budget/control fits, with
correctness checks before full training. The feature block is a seed42 discovery
study, while paired and t04 blocks use42/43/44. These are new experiments with no
new quality conclusion yet; the completed negative/mixed evidence below remains.
See the [frozen design](../../fsgr/docs/remaining_tests_protocol_20261029.md).
The [latest human-review page](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_paper2_human_review_v1/index.html)
contains five validation references for region proposals and60 anonymous
prediction slots. Export JSON into that folder's responses/ directory. All
human ratings start empty; previous result exposure is recorded as exploratory.

**Shift mechanism diagnosis:** all85 training-map overlays,15 validation-pair
spatial/frequency diagnostics and six read-only final-model replays are complete.
The shifted advantage concentrates at055, where broad obstruction is reduced.
Transferring shifted fine detail alone does not reproduce the gain: all-pair
DreamSim0.308074 versus aligned0.296338; transferring shifted broad appearance
with aligned detail gives0.279089, near shifted0.276301 (Gaussian sigma4).
The shift increases edge overlap on43/85 images and changes sampled priorities
even with the model and current error fixed. Historical growth events remain
unobserved; this is posthoc diagnosis, not a causal training or semantic-importance
claim. [Interactive maps, predictions, swaps and replay](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_shift_mechanism_v1/review/index.html)
and [findings and limits](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_shift_mechanism_v1/review/FINDINGS.md).

**Completed dropout and consistency update:** all36 new final30k fits and
180 fixed structural-crop pairs are complete:15 dropout interaction,6 error/shift
controls and15 consistency fallback. The first-seed positive does not establish
a reliable FSGR advantage. Dropout+attention averages whole DreamSim0.296338,
better than its zero controls0.310686/0.313488 but worse than attention alone
0.283284 and shifted attention+dropout0.276301. Shifted beats aligned in all
three seeds. Combined crop DreamSim0.254315 is worse than both zero controls
0.230213/0.249520 and attention alone0.243341.

Consistency alone averages whole DreamSim0.286732 vs controls0.308437/0.285109;
its result is mixed across controls. Consistency+attention averages0.308862 and
fails to improve on either component or the repeated zero control. These are
not significance/equivalence tests. Current evidence does not establish clearer
important regions or a reliable positive reconstruction method.

[Complete36-fit viewer, all seed/view scores and standalone plots](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_dropout_completed_review_v1/index.html)
and [results interpretation](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_dropout_completed_review_v1/FINDINGS.md).
The [conditional protocol](../../fsgr/docs/conditional_dropout_next_steps_20261029.md)
selected consistency after the original screen failed; that fallback is now
complete. t04 dropout confirmation remains prepared and unsubmitted. No further
training is queued by this batch. [Primary-source novelty assessment](NOVELTY_UPDATE_20261029.md).

The earlier completed studies below remain preserved as dated evidence.

**Complete attention update, 29 October 2026:** all72 held-out fits are
complete: original and placement/strength controls36, quota allocation18,
and locked t04 transport18. All270 fixed structural crop pairs are also scored.
[Complete results, plots and exact-image viewer](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_attention_complete_review_v1/index.html)
and [interpretation](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_attention_complete_review_v1/FINDINGS.md).

The early positive result is mixed on replication. t02 static attention averages
DreamSim0.286327 vs native0.306935 and disabled0.280632. Quota attention0.293287
fails to improve over uniform0.280036; shifted quota attention0.271641 is better
than aligned attention in all three seeds. t04 static attention0.434901 worsens
against native0.406395 in all three seeds, and shifted product0.396632 beats
aligned product0.411316 in all three. These are two captures of one campus.

There is limited exploratory local/global tradeoff evidence: t02 attention×error
crop DreamSim0.200496 vs disabled0.205654, with two of three seeds improving;
whole-image DreamSim worsens0.280632→0.289431. The crop rectangles are fixed
AI-defined validation regions, not independent human importance annotations.
No significance, semantic-importance or 3D accuracy claim is established.

The [new dropout interaction protocol](../../fsgr/docs/dropout_attention_protocol_20261029.md)
fixes opacity dropout0.1, compares each component and their combination, and
includes repeated zero-rate controls. All five2201-step correctness canaries
passed and all15 final30k fits are released. A versioned gate recovery corrects
two inherited601-step comparisons to the declared2201; original sources and
failed-gate logs remain preserved. Training and automatic collection use ml_at_uva/A6000.
Dropout study quality results remain pending; reporting views remain unscored.

The following paragraphs retain the earlier, dated research progression.

Latest attention work, 28 October 2026: the 30 observed-view recreation runs are
complete; the separate 18-run held-out study is still in progress. The first
complete held-out seed gives DreamSim 0.335888 native, 0.288301 disabled,
0.262696 attention ADC, 0.334202 error-only ADC, 0.268022 attention×error ADC,
and 0.302397 spatially shifted attention×error. These are exploratory results
from five validation views, not an established cross-seed or important-region
benefit. See the [updated actual-image/crop viewer](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261028_attention_visual_assessment_v2/index.html)
and its [findings and later status](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261028_attention_visual_assessment_v2/FINDINGS.md).

The [new six-arm follow-up](../../fsgr/docs/attention_followup_protocol_20261028.md)
adds shifted/magnitude/uniform/template controls and attention strengths 0.125/0.5,
three seeds each. All six correctness canaries pass; full training is released by
the recorded all-pass controller. The
[possible later regularization branch](../../fsgr/docs/attention_next_mechanism_note_20261028.md)
is a literature-grounded proposal, not an implemented or completed experiment.

[Working manuscript](working_draft.md) keeps authors pending and distinguishes exploratory validation gains, failed robustness checks, and pending experiments. [Results supplement](results.md) is generated from the recorded metric artifacts. It is not a submission-ready manuscript.

For a non-specialist introduction and a newer dated snapshot, open the [illustrated HTML walkthrough](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/paper2_visual_explainer_20261028/index.html). It includes actual renderings, interactive comparisons, baseline repeats, component ablations, image budgets and resource failures. [Explainer source and rebuild instructions](visual_explainer/README.md).

Experiment authority: [current state](../../../../local_artifacts/fsgr_research/CURRENT.json), [depth discovery](../../../../local_artifacts/fsgr_research/WRIVA_DEPTH_DISCOVERY.md), [locked depth replication](../../../../local_artifacts/fsgr_research/WRIVA_DEPTH_CONFIRMATION.md), [rank replication](../../../../local_artifacts/fsgr_research/WRIVA_RANK_CONFIRMATION.md).

Completed newer evidence: [routing replication](../../../../local_artifacts/fsgr_research/WRIVA_DEPTH_ROUTING_CONFIRMATION.md), [frozen camera-clearance checks](../../../../local_artifacts/fsgr_research/20261027_camera_clearance_screen_v1/RESULTS.md), [empty-space visual comparisons](../../../../local_artifacts/fsgr_research/20261028_free_space_visual_review/index.html). These retain mixed outcomes and failed gates; no reliable FSGR improvement is established.

Next controlled study: [frozen paired-fork declaration](../../../../local_artifacts/fsgr_research/20261028_paired_free_space_v1/DECLARATION.json), [submission receipt](../../../../local_artifacts/fsgr_research/20261028_paired_free_space_v1/submission.json), [all-case results](../../../../local_artifacts/fsgr_research/20261028_paired_free_space_v1/RESULTS.md). The full array depends on the repeat canary; pending quality results are not reported as completed gains.

The [component coverage audit](ABLATION_COVERAGE_AUDIT_20261028.md) distinguishes historical test-scored experiments from the missing canonical full-training cells and lists the remaining compute and control requirements.

[Canonical component canaries and execution gate](../../../../local_artifacts/fsgr_research/20261028_wriva_original_components_v2/execution.json) completed all twelve correctness canaries and released the eight native/disabled/L1/ADC full-training cases; all eight now completed. Feature-only/Full 30k jobs remain deferred. The shared-state empty-space study also completed all sixteen branches; its gains and regressions are in the generated tables. [Locked cleanup confirmation](../../../../local_artifacts/fsgr_research/20261028_camera_clearance_confirmation_v1/RESULTS.md) is complete and fails every per-view gate.

The proposed framing is now a question about [image efficiency](sample_efficiency_protocol.md). This is an untested direction, distinct from completed full-pool quality comparisons. A per-view gate failure, a worse mean, and statistical evidence of inferiority are different outcomes; report them separately.


New architecture-grounding experiment: [research audit](../../fsgr/docs/architecture_research_audit_20261028.md), [revised figure](../../fsgr/docs/fsgr_attention_architecture_20261028.svg), [all100 observed-view attention/error protocol](../../fsgr/docs/global_attention_t02_protocol_20261028.md), and [actual attention maps](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261028_attention_map_audit/index.html). This is a separately frozen first-phase attention/allocation test; it does not relabel the old activation proxy or establish a positive reconstruction result.
