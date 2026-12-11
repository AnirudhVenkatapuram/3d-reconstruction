# Failure mechanisms in VGGT, 3DGS and FSGR: prior-work audit

Review date: 15 November 2026 America/New_York; retrieval continued on 16 November UTC.
Owner: master, single session. Status: literature triage complete; exact novelty
and experimental feasibility remain conditional. No new scientific GPU jobs.

## Decision

Proceed with failure-mechanism research, beginning with measurement and existing
source reconciliation. Do not present a catalogue of familiar artifacts as the
new contribution. Most broad causes and several interventions suggested in the
conversation already have close precedents. No exact match was found in this
bounded review for a confirmed, localized failure mechanism linking selective
feature-gradient routes to an extracted VGGT growth policy. This is a candidate
gap, not proof of novelty or that a publishable effect exists.

The proposed contribution is a validated distinction between causes that produce
similar visible symptoms, with an intervention that predictably suppresses the
specified failure and independent evidence of its limits. It is not a promise
to explain or remove every reconstruction failure.

## Evidence and review limits

Primary-source archive:
`local_artifacts/fsgr_research/20261115_failure_mechanism_literature_v1/`.
`SOURCE_MANIFEST.json` records URLs, retrieval provenance, hashes and access
status. Earlier 6 November sources are copied with original retrieval dates;
they are not represented as newly retrieved versions. `SEARCH_LOG.md` records
search scope. `READING_DEPTH.json` distinguishes targeted method/analysis
inspection from auxiliary sources. This is a focused review, not a systematic
census or an exhaustive citation-graph/code reproduction audit. A paper's
mechanistic account, analytical result under assumptions, component ablation,
and independently established universal cause are different evidence levels.

The eight primary tags in `docs/failure-taxonomy.md` mix appearance, scene
conditions and image locations. Preserve that historical document and its
annotations. Do not silently revise its protocol descriptions: historical
100%/nested/interleaved labels require an image-exposure audit. Current heldout
campaigns use 85% renderer training. All-view SfM is target-assisted calibration.

The actual sample TSV has 40 curated rows: 16 primary `floaters`, 14 `blur`,
and 10 `dynamic_ghost`; 21 rows are labeled `nested_100` and 19
`topology_interleaved`. Thus the eight-category vocabulary is not an eight-way
balanced failure dataset. Secondary tags do not supply independent coverage.
These counts describe the saved sample only, not prevalence or representative
sampling. See `LEGACY_ANNOTATION_INVENTORY.json` for the input hash and counts.

## What is already analyzed, by historical tag

| Historical tag | Published causal account or important competing explanation | Existing intervention/remedy and its limits | Research disposition |
|---|---|---|---|
| `floaters` | Sparse constraints allow incorrect primitives to fit training views; stochastic densification changes reconstructions [CoR-GS]. Sparse-view growth can preserve off-surface primitives whose colors adapt to the observed views [AD-GS]. Geometry/appearance ambiguity is broader than splats [Mip-NeRF 360]. | Co-regularization/co-pruning, altered growth schedules, and distortion regularization have supporting experiments in their respective regimes. None establishes the origin of every floater in our captures. | Do not rediscover sparse-view overfitting or stochastic growth as the headline. Investigate a precise additional guidance interaction only after excluding these. |
| `opacity_artifacts` | Cloning without compensating opacity increases composited opacity [Revising Densification]. Conversely, RGB fitting can explain an opaque surface by blending front and deeper primitives [Noise Guided Splatting]. These are distinct mechanisms with potentially opposite opacity errors. | Correct clone opacity; NGS uses interior noise infill and opacity-related optimization to reduce false transparency in object-centric reconstruction. Raising all opacities is not a general remedy. | Separate haze/excess opacity from false transparency. Keep both as known-mechanism controls; a new claim needs evidence beyond them. |
| `blur` | Positional gradient cancellation prevents large Gaussians from splitting [AbsGS]. Sampling/filter mismatch changes apparent detail [Mip-Splatting]. Blurry training inputs introduce camera-motion/defocus effects [Deblurring 3DGS]. Loss design itself trades texture fidelity against smoothing [Drop-In]. Pose errors are another competing cause [VGGT-X]. | Absolute-gradient accumulation, frequency-aware filtering, exposure/blur modeling, suitable loss objectives, or validated calibration address different causes. Sharper output alone does not distinguish them. | Split blur by cause before proposing a remedy; generic detail recovery is crowded. |
| `dynamic_ghost` | Static reconstruction treats inconsistent transient observations as scene evidence [NeRF-W, RobustNeRF]. Growth can fit transient disturbances before masks become reliable [RobustSplat]. Semantic cues can misclassify transient/static content under rendered appearance changes [3DGS-HPC]. | Robust estimation, per-image distractor decomposition [DeSplat], delayed growth/mask bootstrapping, and hybrid patch classification. Removing a pedestrian serves static-background recovery; it is a failure if faithful dynamic reconstruction is the target. | The broad suggested question “does densification amplify moving-object artifacts?” is already answered in a closely matching setting. Do not make it our novelty claim. |
| `specular_glass` | Low-order angular appearance and missing light-surface structure limit reflection modeling [Ref-NeRF, GaussianShader]. Real glass mixes transmitted and reflected radiance at different locations [GLINT]. A false-transparent opaque object is a different phenomenon [NGS]. | Structured shading, reflected appearance models, and explicit interface/transmission/reflection decomposition. GLINT focuses on optically thin transparency; strong refraction is a different regime. | Do not claim to discover that reflections become fake geometry or that glass violates a single-surface model. Separate reflection, physical transmission/refraction and false transparency. |
| `foreground_hard` | This is a location/content label, not a mechanism. High-frequency underfitting [AbsGS], perceptual texture shortcuts [Drop-In], and ambiguous correspondence/learned priors [Geometric Understanding] can all affect facades. | Densification changes, mixed objectives, and better geometric evidence can help different cases. Repetitive-texture ambiguity is not newly discovered. | Retain as localization. A new question must specify which failure and which causal path, rather than “why facades are hard.” |
| `sky_ground` | Unbounded background representation needs special treatment [Mip-NeRF 360, Street Gaussians]. Transient/static separation can absorb sky into distractor components [DeSplat]. Sparse-view near/far allocation imbalance is studied [D2GS]. Sky and ground are not one mechanism. | Sky cubemaps/sky losses, background completion [DomeGS], and depth/density-guided allocation. Generative completion does not recover missing factual observations. | Split sky, horizon, near ground and distant ground. Generic sky modeling and near/far allocation are prior art. |
| `edge_depth` | Wide-FOV lens-model mismatch, perspective resampling and peripheral misalignment are analyzed [Self-Calibrating GS]. Admitting/rendering the calibrated ray domain, angular filtering and camera appearance are analyzed [GOFish]. Vignetting is not itself depth error. | Calibration-aware projection/filtering, lens optimization and camera appearance modeling. These do not recover information lost to weak peripheral signal. Chromatic fringing in our data has not been diagnosed. | Separate geometric misregistration from vignetting, color-channel displacement and cropping. Do not start a new generic fisheye/calibration remedy. |

References below link directly to primary sources; bracket names in the table
refer to those entries. Existing remedies are candidates for controlled
comparisons, not guarantees of complete removal or validated fixes for FSGR.

## Important mechanisms missing from the old tag vocabulary

- **Popping and temporal view inconsistency:** [StopThePop](https://arxiv.org/abs/2402.00525)
  analyzes approximate depth sorting and proposes hierarchical sorting. A
  changing opacity pattern is not automatically a sorting problem. Fixed images
  cannot characterize camera-path stability.
- **Scale-dependent aliasing/dilation:** [Mip-Splatting](https://arxiv.org/abs/2311.16493)
  identifies missing 3D frequency constraints and screen-space dilation as causes
  of artifacts when sampling rate changes. Do not relabel this as a new blur cause.
- **Perceptual texture shortcuts:** [Drop-In Perceptual Optimization](https://arxiv.org/abs/2603.23297),
  §4 representation analysis/Fig. 7, already describes elongated web-like
  Gaussians matching feature statistics under a small primitive budget; mixing
  pixel fidelity suppresses them in its experiments. Its warm-up rationale is
  partly hypothesized, not a complete intervention study of every route.
- **Wrong geometry with good RGB:** [When 3DGS Recovers Real Surfaces](https://arxiv.org/abs/2608.30054)
  analyzes angular capacity and geometry identifiability using a first-hit
  abstraction. Its opaque-surface assumptions do not establish a theorem for
  arbitrary alpha-composited glass/dynamics or every real-scene training path.
- **Integration failure:** [Frame-Consistent Feed-Forward 3DGS](https://arxiv.org/abs/2610.23039)
  diagnoses coordinate-frame and translation-scale mismatch in frozen VGGT–TokenGS
  composition. That is a feed-forward pipeline, so its result does not directly
  explain our per-scene training. It makes convention/scale checks mandatory
  alternatives to “VGGT predicted bad poses.” Its target-pose protocol includes
  target RGB in VGGT inference; this is not our train-only teacher condition.

The [2026 3DGS quality-assessment survey](https://arxiv.org/abs/2609.23027)
already organizes representation-specific distortions and discusses view/trajectory
sampling and metric limitations. A taxonomy or “PSNR misses local problems” is
therefore supporting motivation, not an adequate novelty claim.

## Audit of the four questions proposed in the conversation

| Earlier question | Closest published answer | Verdict and remaining distinction |
|---|---|---|
| Do VGGT camera errors cause floaters, or does initialization? | [VGGT-X](https://arxiv.org/abs/2509.25191), module ablations and bad-case analysis, studies initialization, pose refinement and downstream quality. [Initialization and Densification](https://arxiv.org/abs/2603.20714) crosses initial geometry sources with growth methods. Frame-Consistent studies frame/scale integration. | **Broad question substantially covered.** A calibrated, failure-specific distinction under feature guidance might add knowledge, but a camera/point-cloud swap alone is insufficient. Geometry sources must share gauge, calibration, exposure and point-population semantics. COLMAP is a reference, not guaranteed ground truth. |
| Does feature guidance amplify incorrect geometry through densification? | [FreGS](https://arxiv.org/abs/2403.06908), [Perceptual-GS](https://arxiv.org/abs/2506.12400), and Drop-In connect objectives and allocation; [Effective Gaussian Management](https://arxiv.org/abs/2509.12742) addresses conflicting supervision with separate operations. | **Coupling and generic conflict are known.** A localized, conditional failure caused by selective feature routing beyond scalar loss magnitude remains a candidate, not an established gap or explanation. Direct and indirect growth influence must be distinguished. |
| Does attention identify useful growth locations? | [AttentionGS](https://arxiv.org/abs/2506.23611) uses geometric/appearance attention and opacity-weighted growth. [OracleGS](https://arxiv.org/abs/2509.23258) repurposes VGGT attention as uncertainty for generated-view supervision. [Geometric Understanding](https://arxiv.org/abs/2512.11508) intervenes on internal attention for geometry. | **Attention utility in general is covered.** A downstream extracted-map policy tested against histogram-preserving spatial nulls, with a reproducible conditional failure mechanism, is narrower. Internal VGGT attention knockout is a different intervention. Permuting a downstream map cannot show that the VGGT architecture does not need attention. |
| Does guidance increase ghosting around moving objects? | [RobustSplat](https://arxiv.org/abs/2506.02751), §3.3 and its ablations, directly links early growth to transient fitting. [3DGS-HPC](https://arxiv.org/abs/2603.07587) analyzes semantic/static-transient mismatch. | **Close prior answer; deprioritize as a standalone question.** Only a specific additional feature-route interaction beyond those mechanisms could warrant study. Do not infer dynamics from moving-looking artifacts alone. |

## What not to spend the next experimental budget rediscovering

Do not claim the first demonstration that inaccurate calibration harms NVS,
limited coverage creates ambiguous geometry, static models struggle with
transients, low-capacity shading struggles with reflection, density thresholds
depend on gradient magnitude, cancellation suppresses splitting, or perceptual
losses can trade fidelity for texture. Do not claim the first attention-guided
allocation, false-transparency analysis, sky model, or artifact taxonomy.

These are exclusions from **novelty claims**, not from controls. Excluding the
known causes from diagnosis would make a new causal claim weaker. A paper may
need to demonstrate that a published mechanism explains some observed cases.

## Candidate study and prospective stopping rules

**Candidate A, first priority:** Does an extracted guidance policy prioritize
large but inconsistent image evidence, and does allowing feature gradients
into growth amplify a specific visible failure instead of improving fidelity?

This is only useful if the relevant inconsistency is measured independently
of the final treatment outcome and the effect survives controls for scalar
magnitude, gradient aggregation semantics, initialization, actual camera/input
identity, execution variation and ordinary growth randomness. Map permutation
preserves the current population's threshold distribution, not later population
identity or capacity. The primary policy-by-route interaction remains necessary.
Count differences are outcomes, not an automatic explanation or fairness control.

**Candidate B, conditional extension:** Can a common-state diagnostic distinguish
geometric underfitting from a feature-statistics shortcut that looks similarly
sharp or blurry? The Drop-In web-artifact account is the explicit comparator.
Measure geometry/transmittance when making geometry/opacity claims; image score
correlation and large anisotropy alone are insufficient. This candidate is not
a new objective search and does not reopen the closed remedy cycle.

**Candidate C, reserve:** Can a specific upstream geometry error selectively
trigger Candidate A? This is eligible only after a stable downstream mechanism,
a fresh exact novelty check, and a frozen perturbation/exposure/gauge design.
It does not justify broad VGGT-versus-COLMAP matrix expansion now.

Proceed in order: reconcile existing core44/attention16 execution; freeze a
multi-axis measurement contract; inventory saved arrays and assess whether each
candidate is identifiable; then write exact bounded common-state diagnostic
specifications if supported. Existing final quality outcomes must not be used
to choose annotation masks or a favorable subgroup. Missing logs are gaps.

For a removal claim, predefine artifact severity, recovery of correct scene
content, heldout quality, collateral degradation and cost. Masking, blur,
pruning, generative inpainting or erasing a target object may conceal a symptom
without recovering its geometry. Compare a cause-targeted intervention with a
matched-compute/sham control and the closest existing remedy where applicable.
No universal “removes all failures” claim is planned.

No full fits or new remedy matrix is released by this report. Diagnostic GPU
work still requires exact source/input/state locks, bounded runtime/accounting,
correctness and the current PLAN gates. No extra seed or quality-selected rerun.
Independent confirmation and transfer are required before broad causal claims.
If only established mechanisms or an execution defect remain, write the scoped
result/gap rather than manufacture a main-conference story. The publication
objective remains unmet.

## Primary reference and inspected-section register

| Source | Inspected scope supporting this report |
|---|---|
| [CoR-GS](https://arxiv.org/abs/2405.12110) | Disagreement/densification analysis and regularization design; prior archive. |
| [AD-GS](https://arxiv.org/abs/2509.11003) | Sparse-input densification analysis, §3.2; prior archive. |
| [Revising Densification](https://arxiv.org/abs/2404.06109) | ADC limitations and clone-opacity bias; prior archive. |
| [AbsGS](https://arxiv.org/abs/2404.10484) | Over-reconstruction and gradient-collision explanation; prior archive. |
| [Mip-Splatting](https://arxiv.org/abs/2311.16493) | Frequency/dilation analysis and filter remedy. |
| [StopThePop](https://arxiv.org/abs/2402.00525) | Sorting-induced view inconsistency and sorting design. |
| [Noise Guided Splatting](https://arxiv.org/abs/2510.15736) | §3.1 opacity ambiguity, noise intervention and ablation discussion. |
| [Deblurring 3DGS](https://arxiv.org/abs/2401.00834) | Input blur distinction and motion/defocus modeling. |
| [RobustNeRF](https://arxiv.org/abs/2302.00833) | Transient observations as robust-estimation outliers. |
| [NeRF-W](https://arxiv.org/abs/2008.02268) | Appearance/transient decomposition as foundational overlap. |
| [RobustSplat](https://arxiv.org/abs/2506.02751) | §3.3 growth/mask interaction, experiments and Appendix A. |
| [DeSplat](https://arxiv.org/abs/2411.19756) | Static/distractor decomposition and sky/boundary limitations. |
| [3DGS-HPC](https://arxiv.org/abs/2603.07587) | Semantic/static-transient mismatch and rendered perturbations; prior archive. |
| [GaussianShader](https://arxiv.org/abs/2311.17977) | §3.1 reflection appearance/shading motivation. |
| [Ref-NeRF](https://arxiv.org/abs/2112.03907) | Structured reflection appearance as foundational overlap. |
| [GLINT](https://arxiv.org/abs/2603.26181) | Intro/related work and optically thin transparency assumptions. |
| [VGGT-X](https://arxiv.org/abs/2509.25191) | Ablations, bad-case analysis/Fig. 5 and appendix. |
| [Frame-Consistent Feed-Forward 3DGS](https://arxiv.org/abs/2610.23039) | Frame/scale diagnosis, §4 design and target-inference protocol. |
| [Geometric Understanding](https://arxiv.org/abs/2512.11508) | Attention interventions, occlusion and repetition analysis. |
| [AttentionGS](https://arxiv.org/abs/2506.23611) | Attention/growth design and component ablations. |
| [OracleGS](https://arxiv.org/abs/2509.23258) | Attention-derived uncertainty, supervision and limitations. |
| [Drop-In](https://arxiv.org/abs/2603.23297) | Loss scale, Fig. 7 web artifacts and warm-up appendix; prior archive. |
| [Initialization and Densification](https://arxiv.org/abs/2603.20714) | Initialization-by-density-control benchmark design; prior archive. |
| [Effective Gaussian Management](https://arxiv.org/abs/2509.12742) | Shared-attribute gradient conflict and management design; prior archive. |
| [When 3DGS Recovers Real Surfaces](https://arxiv.org/abs/2608.30054) | First-hit scope and geometry/angular-capacity explanation. |
| [D2GS](https://arxiv.org/abs/2510.08566) | Near/far density imbalance diagnosis. |
| [Street Gaussians](https://arxiv.org/abs/2401.01339) | Sky representation and supplementary sky loss. |
| [DomeGS](https://arxiv.org/abs/2610.37172) | Background-completion design and generative scope. |
| [Self-Calibrating GS](https://arxiv.org/abs/2502.09563) | Peripheral lens-model and projection mismatch. |
| [GOFish](https://arxiv.org/abs/2610.37818) | Calibrated domain/filter/growth, appearance and limitations. |
| [Mip-NeRF 360](https://arxiv.org/abs/2111.12077) | Unbounded-scene and distortion-regularization overlap. |
| [BARF](https://arxiv.org/abs/2104.06405) | Pose/representation joint optimization as foundational overlap. |
| [3DGS QA survey](https://arxiv.org/abs/2609.23027) | Distortion taxonomy and protocol-dependent assessment. |

Auxiliary leads archived but not used to establish a new mechanism here:
VGGT original, FreGS/Perceptual-GS beyond the prior review, Exploration Matters,
Unified Loss-Aware Density Control, GaussFusion, GlassGS project, and Luminance
Dominates Geometry Formation. The author-hosted supplement for *Failing to
Reflect Reality* describes fake geometry and appearance limitations; full-paper
mechanism assessment remains an access-depth gap, not evidence of absence.
