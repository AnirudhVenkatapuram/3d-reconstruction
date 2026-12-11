# FSGR component coverage audit —28 October2026

**Update after overnight execution:** canonical native, disabled FSGR, saliency-L1-only and saliency-ADC-only now completed30k on t02 seed42 in both protocols. See [the completed eight-run record](../../../../local_artifacts/fsgr_research/20261028_wriva_original_components_v2/CHEAP_FULL_RESULTS.json). All twelve601-step correctness canaries passed, including feature-only and Full. Their30k endpoints remain incomplete. The audit below records the pre-execution coverage and resource rationale; its missing cheap-arm cells are now superseded by this update. Reduced-image-budget FSGR comparisons have not yet been established.

This audit separates completed experiments from the requested canonical, validation-only study. It does not launch experiments or reinterpret historical test scores as current validation results. The five required full-from-scratch arms are plain native Splatfacto, saliency-L1-only, saliency-ADC-only, VGGT-feature-only, and Full FSGR. The additional requested sweeps vary feature β, density λ, and saliency-L1 λ.

**The five-arm matrix and three parameter sweeps are not complete on the current canonical WRIVA reconstruction/heldout packs.** Native references are available; current saliency experiments are continuations. Historical component runs and sweeps genuinely completed, but use earlier packs, test-scored endpoints and older implementations. A large number of subsequent negative geometric experiments does not fill the missing original-component cells.

## Current canonical WRIVA coverage

Current primary inputs are the frozen Paper1 v2 WRIVA packs, e.g. `/scratch/qzf7nj/wriva/paper1_v2/splits/t02/{reconstruction,heldout}/100`. They preserve the same designated validation/reporting identities, camera parameters and canonical pixels across renderer-exposure tracks. Reconstruction trains100 images; heldout trains85 and excludes all five validation and ten reporting images. These counts describe exposure protocols, not different capture budgets. For t04 the corresponding counts are300/255. All are captures of one site.

| Required arm | Current-pack full-from-scratch evidence | Closest completed current evidence |
|---|---|---|
| Plain native Splatfacto | Available; native30k WRIVA references exist for both exposure protocols | Native references used by saliency/rank and geometric studies; Paper1 also completes the native pose/budget/seed matrix |
| Saliency L1 only | Not established in the inspected artifacts | t02 seed42, both protocols, λ=.5/1 after3000 updates from native step29999; fixed topology and0.1 LR factor |
| Saliency ADC only | Not established | No current canonical WRIVA from-scratch isolation of the original activation-derived ADC branch |
| VGGT feature objective only | Not established | Revised feature-guidance diagnostics/continuations; the current canonical from-scratch geometric branches test a different objective |
| Full original FSGR | Not established | No current canonical from-scratch combination of the original three components |

The [WRIVA saliency screen](../../../../local_artifacts/fsgr_research/WRIVA_SALIENCY_SCREEN.md) has completed native, disabled-FSGR, saliency λ=.5 and1 arms for both t02 protocols. Its specifications explicitly record3000 continuation steps, fixed topology, WRIVA base checkpoints and validation-only selection. Both feature β and explicit density guidance are zero. This tests a limited weighting intervention after native training; it cannot establish its effect during initialization or native ADC.

Guide-placement studies subsequently test magnitude ranks, normalized feature contrast and RGB patch contrast with the same continuation design. [Locked rank confirmation](../../../../local_artifacts/fsgr_research/WRIVA_RANK_CONFIRMATION.md) covers six cases: t02 seeds42/43 and t04 seed42, each reconstruction/heldout. The lone discovery reconstruction gain does not survive the locked confirmations. A fresh initial seed for a native base does not turn its later3000-step intervention into a full-from-scratch FSGR run.

The current λ=.5/1 saliency screen is the only direct original-weight parameter sweep established here. No current canonical full-from-scratch β sweep, density-λ sweep, or original Full-FSGR saliency-λ sweep was found. Later depth/free-space weights are separate objectives, not substitutes for these three sweeps.

## Completed experiments outside that scope

The following auxiliary records must not be counted as the missing primary cells:

| Record | Actual scope |
|---|---|
| `20261027_evidence_revision_v2` | VGGT-pose t02 base;300-update fixed-topology continuation of revised normalized/budgeted residual feature guidance, native continuation and WD-R; validation only |
| `20261027_evidence_combination_v1` | Same VGGT-pose base;300-update WD-R plus revised residual feature guidance; not the original Full FSGR |
| `20261027_density_allocation_v1` | Same VGGT-pose base;3000-update continuation with one controlled allocation event and1.2M budget; no active perceptual gradient; not original saliency-ADC-only training |
| `20261019_*` appearance/attribute/footprint/bounded studies | Old WRIVA `train_incl` base; adapter training, selective-attribute continuation or frozen interventions; earlier reporting/test artifacts also exist |
| Current depth, routing, initialization and free-space cohorts | Current WRIVA from-scratch geometric controls; original feature objectives disabled; retain as separate geometric evidence |

“VGGT-pose” above identifies the student camera source. It must not be confused with using VGGT as a frozen feature or depth teacher while keeping WRIVA cameras fixed.

## Historical component runs and sweeps

The historical CSVs [train_incl](../../results/paper2_fsgr_train_incl.csv), [interleaved](../../results/paper2_fsgr_interleaved.csv) and [nested_100](../../results/paper2_fsgr_nested_100.csv) each contain all five original variants. Their15 referenced metric files exist and identify final step29999, split=`test`, ten images. They establish historical execution coverage, not completion of the present validation-only design.

An October implementation-corrected cohort also completed all five components plus disabled FSGR on the old WRIVA `t02_v01_s00_input_nested_100_train_incl` pack, seed42,30k updates. Four arms were preserved from `20261017_corrected_cuda128`; A3/A4 restarted from zero and finished under `20261018_recovery_a100`. The [completion audit](../../../../local_artifacts/fsgr_reruns/20261018_recovery_a100/completion_audit.json) and [comparison CSV](../../../../local_artifacts/fsgr_reruns/20261018_recovery_a100/comparison.csv) record:

| Historical corrected variant | Test DreamSim |
|---|---:|
| Native Splatfacto |.0538605|
| Disabled FSGR |.0998078|
| Saliency L1 only |.0724475|
| Saliency ADC only |.1715472|
| VGGT perceptual only |.8056214|
| Full FSGR |.7788940|

The last two are completed degraded models, not failed scoring jobs. Their training logs also degrade, and their large primitive counts survive checkpoint evaluation. A0/A1/A2 versus A3/A4 also cross A6000/A100 hardware. The large native/disabled discrepancy prevents a clean single-run component attribution. These are retained negative pilot results, not current canonical validation results.

Twelve historical one-at-a-time sweep records were recovered directly from `/scratch/qzf7nj/wriva/wriva_work_exports/<pack>/metrics_eval_locked_v2_explicit_split/`: six on old `t02_v01_s00_input_nested_100_train_incl`, six on old `t02_v01_s00_input_nested_100`. All12 identify step29999, seed42 in their saved configurations, and test scoring. Their configurations confirm β∈{.05,.2}, density λ∈{1,4}, and saliency-L1 λ∈{.5,2}, varying one setting around Full defaults β=.1, density λ=2, saliency λ=1. No matching interleaved sweep artifacts were found. File families are `fsgr_train_incl_sweep_*_with_dreamsim_open_clip_vitb32.json` and `fsgr_nested_100_sweep_*_with_dreamsim_open_clip_vitb32.json`.

Historical limitations are concrete:

- Old `train_incl`/`nested_100` use validation images86–90 and test images91–100. Old interleaved uses validation9,19,…49 and test10,20,…100. Their dense/interleaved aggregates therefore score different targets.
- The October corrected saved parsers still use automatic orientation/centering/scaling, downscale4 and `load_3D_points=True`. Current canonical recipes use frozen normalization, full canonical resolution and explicit random initialization. Old culling/densification settings also differ.
- Historical sweeps and comparisons repeatedly expose test endpoints. They cannot be described as validation-only hyperparameter selection with an untouched test set. This observation concerns endpoint usage; it does not assert that old heldout target pixels entered renderer training. Exact old/new identity overlap would require canonical pixel mapping, not equality of an image stem alone.
- “Corrected” October runs fixed earlier gradient/registration/runtime bugs; they still precede later matched-GT preprocessing and bounded-gradient revisions. Original cached targets were not equivalent to features of the downsampled training GT.

The [matched-target audit](../../../../local_artifacts/fsgr_research/20261019_bounded_matched/audit/audit.json) measures training-GT-to-old-cache token losses .080–.210 while a freshly matched GT branch has zero self-feature loss. Do not merge old cached-target objectives and corrected matched-target objectives into one parameter sweep.

## Measured runtime, memory and the raw-β hazard

No completed current canonical activation/matched-GT full-from-scratch timing benchmark was found. The best corrected matched-GT timing proxy is revised residual guidance on a fixed891,975-Gaussian VGGT-pose scene, not the original activation objective:

| Measurement | Measured updates/time | Peak allocated CUDA memory | Linear30k time proxy |
|---|---:|---:|---:|
| `20261027_evidence_revision_v2/stock/training.json` |300 /9.826s|1.62GiB|.273 GPU-hours|
| `20261027_evidence_revision_v2/residual/training.json` |300 /398.469s|10.55GiB|11.07 GPU-hours|
| `20261027_evidence_combination_v1/wd_r_residual/training.json` |300 /469.421s|16.38GiB|13.04 GPU-hours|

The revision-v2 submission receipt constrains its pilot to A6000. Its `seconds` covers update loop plus checkpoint saving, excluding final validation and guide-cache preparation. The combination is included only to show additional-objective cost; WD-R is not part of the requested five arms. Corrected matched-GT residual guidance performs a no-grad GT forward and a differentiable rendered-image forward, with checkpointing. Activation guidance also needs matched GT/render processing, but uses a different feature loss/layer selection and omits residual gradient budgeting; it can cost differently. Extrapolations are planning arithmetic, not measured training runtimes or speed claims.

For context, actual current WRIVA native30k training takes674s with1.55GiB recorded peak allocation in reconstruction and800s with2.37GiB in heldout for the fresh geometry-initialization controls. Those two runs use different GPU models, so they are separate observed costs, not a protocol efficiency comparison.

The [matched-target gradient audit](../../../../local_artifacts/fsgr_research/20261019_bounded_matched/audit/audit.json) applies β=.1 and still measures feature/photo RGB-gradient ratios28.4–88.6 across six training views. The revised normalized residual branch measures raw ratios11.9–1655.6 before its0.1 cap. These are different objectives and should not share a numerical β interpretation. A small scalar feature loss does not imply a small parameter update.

Historical active-feature A3/A4 reached temporary pre-prune counts29.6M/35.7M and final counts10.6M/13.5M; A6000 attempts ran out of memory before the A100 restarts. Feature-only still affects the projected gradients driving native ADC even when explicit density λ=0. Finite gradients and a successful short canary do not guarantee bounded population, memory or quality over30k. The corrected residual proxy's10.55GiB peak is therefore not a memory guarantee for original default β=.1 from-scratch training.

## A feasible canonical protocol to specify next —not launched

First fix a versioned five-arm default study; do not infer a method winner or select β from historical tests. For a first canonical discovery block, use t02 seed42, current budget100 WRIVA reconstruction and heldout packs, and these settings:

| Arm | Saliency L1 | Saliency-L1 λ | Density λ | Feature β |
|---|---|---:|---:|---:|
| Native |off|0|0|0|
| Saliency L1 only |on, unit-mean weights|1|0|0|
| Saliency ADC only |off|0|2|0|
| VGGT feature only |off|0|0|.1|
| Full |on, unit-mean weights|1|2|.1|

Use `guidance_mode='activation'`, `perceptual_target_source='matched_gt'`, final token layer,518-square render/GT resize, feature every step and gradient checkpointing for the feature arms. Disable residual/depth/free-space/WD-R branches. The proposed default study uses the current normalized saliency definition, rather than pretending to reproduce legacy unnormalized loss scaling.

Retain the canonical native30k optimizer schedules, black background, fixed supplied poses/intrinsics,50k explicit random Gaussians, cube scale3, and native ADC settings for every arm. No continuation LR reduction, inherited trained checkpoint, geometry initialization, silent point cap, resampling of initial tensors, or per-arm quality rescue. Native λ=0 arms retain the native strategy lifecycle. Preserve original feature-to-ADC coupling in the feature-only/default Full interpretation; a separated-gradient or capped branch is an additional clearly named method change, not the same ablation.

Prepare one immutable teacher cache per protocol from exactly its training images, preserving source/transform/model/source-code hashes and actual VGGT block indices. Keep teacher context single-image for the original feature branch. Never feed heldout validation/reporting images to teacher preparation. Reconstruction's intentional training overlap remains explicit. Cache saliency and any necessary token metadata, but do not use legacy original-image/Lanczos tokens as the matched photometric target. Current `matched_gt` recomputes detached GT tokens through the same actual training resize/mask/background path as rendered RGB; any future caching must key that complete path, including resolution stage, rather than frame stem alone. Missing guide coverage must fail instead of silently disabling the feature loss.

Before the first training update, audit byte-identical Gaussian tensors, identical fresh optimizer/scheduler/scaler states, training-image order and sampler queue/state, and Python/NumPy/Torch CPU/CUDA RNG states after all setup/teacher construction. Fix the actual GPU model/backend across arms, e.g. A6000 and the pinned native `8.0;8.6` build. This controls setup variance; it does not make atomic CUDA backward or subsequent ADC deterministic. A shared step1000 branch would be a different post-warmup experiment, not a substitute for this from-scratch study.

Use a no-update training-image check for GT self-feature floor, correct token shape/layers, nonzero finite rendered-RGB/parameter gradients, and frozen teacher parameters. Compare native with guidance-disabled FSGR as a numerical canary. Then exercise actual native refinement through at least2200 updates, logging feature/photo RGB-gradient norms, relevant parameter gradients and absolute projected-mean statistics without introducing a second ADC accumulation. Keep a completed wrapper control if long-run wrapper variance needs attribution. Monitor point counts, pruning, memory and per-view validation; preserve OOM/nonfinite failures. An infeasible default is a result to report, not permission to quietly lower β, skip feature steps, cap only Full, or move only failing arms to another GPU. If another hardware class is necessary, keep the comparison matched and label it separately.

The measured proxy gives a rough base-case budget of **about45 GPU-hours for one seed's ten runs across both protocols**: four feature-active arms at about11 hours each, plus six cheaper arms. A prudent allocation is a provisional35–65 GPU-hours plus cache preparation/validation, contingent on the refinement canary; this is not a bounded estimate if populations explode. In the same arithmetic, the six original one-at-a-time Full sweeps on both protocols add12 feature-active runs, about133 GPU-hours. Confirming the five-arm default across t02 seeds42/43 and t04 seed42, both protocols, is30 runs with12 feature-active arms, roughly135 GPU-hours before sweeps. Parallel GPUs shorten elapsed time, not GPU-hours. Benchmark the actual activation/matched-GT canary and late refinement before committing those estimates.

Select settings on canonical validation only, preserving every negative arm and original per-view gates. Keep reporting views unused for current selection; explicitly distinguish that procedural boundary from historical test exposure. Lock any retained combination before additional seeds/capture confirmation, and reserve reporting evaluation for the final frozen choice. Human ratings and an independent-site claim remain separate evidence requirements.

## Manuscript consequence

The current evidence supports a documented series of component diagnostics and failed confirmations, plus separate geometric controls. It does not support a causal statement that the original Full FSGR outperforms native Splatfacto under the canonical protocol. Missing canonical from-scratch component isolation, hardware/ADC variability, historical endpoint/preprocessing changes, and failed locked confirmations prevent that attribution. This gap should be stated directly; old completed failures should remain visible without being relabeled as new validation results. Completing a five-arm diagnostic matrix would clarify the original architecture, but would not by itself establish an improvement, novelty or generalization across independent sites.
