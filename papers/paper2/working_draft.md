# Can foundation-model guidance reduce image requirements for Gaussian reconstruction?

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


**Working manuscript; incomplete validation study. Authors and affiliations pending. This document is not an arXiv-ready submission.**

**30 October partial completion:**66/78 endpoints are complete. All33 matched
forks show disabled/dropout-only means0.271870/0.271126 versus aligned0.288915
and shifted0.282985; shift improves against first aligned in only1/3 seeds.
The21 t04 diagnostic fits give aligned0.432346/shifted0.419139 versus
zero0.406502/repeat0.370207. Neither result establishes aligned attention or
shift-specific benefit over simpler controls. Completed dense feature beta1e-5
gives0.131483 versus native0.148918, but061 improves0.48907→0.03788 while055
worsens0.09656→0.42716 and every other view also worsens. This is one-seed
observed-target sensitivity evidence. Heldout feature and reduced-budget results
remain incomplete.

A single previously exposed human reviewer rated the earlier independent-start
images:60 whole-image and134/144 region ratings. The common-cell,view-equal
clarity means are native1.994,disabled2.161,aligned1.872,shifted2.106 on0–3.
Shifted versus disabled has1better/12ties/2worse panels. These exploratory
ordinal summaries cannot be transferred to the new model outputs, interpreted
as significance, or used as independent-site evidence. Raw submission and
missing cells remain preserved. [Dated report and images](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261030_remaining_tests_review_v1/index.html).

**Active campaign,29 October2026:** new complete-state attention-placement
forks (33), t04 diagnostic replication (21), and small-weight feature/budget
experiments with combination controls (24) are being run after correctness
checks. Feature/budget results will initially be seed42 discovery evidence;
the other blocks use three seeds. No new completed quality result is asserted
here. [Protocol](../../fsgr/docs/remaining_tests_protocol_20261029.md).
Human important-region proposals and anonymous validation-image ratings are
requested through the [latest review page](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_paper2_human_review_v1/index.html).

**Proposed framing:** image efficiency is a hypothesis to test. Current corrected FSGR experiments do not establish equal or better quality with fewer training images. The completed evidence below remains reported under its original protocols.

**Latest attention update, 29 October 2026:** all72 held-out attention/control
fits completed on A6000 GPUs. t02 original/placement controls36 give DreamSim
0.286327 attention, 0.306935 native and0.280632 disabled. Quota allocation18
fails to establish a benefit: aligned attention0.293287 vs uniform0.280036 and
shifted attention0.271641. The locked t04 transport18 gives native0.406395,
disabled0.415200, attention0.434901, error0.409522, attention×error0.411316,
shifted product0.396632. Both captures are from one campus. Static attention
worsens against t04 native in all three seeds, and both t02 quota/t04 product
shift controls outperform aligned maps in all three seeds. This weakens an
interpretation that aligned attention identifies reconstruction-important content.

Fixed AI-defined t02 crops supply limited exploratory tradeoff evidence:
attention×error crop DreamSim0.200496 vs disabled0.205654 (two of three seeds
improve), while whole-image0.289431 worsens against0.280632. Crop LPIPS also
improves0.342182→0.334196. Rectangles were chosen from reference images after
reading earlier whole-image scores; they are not independent human importance
annotations. No significant or general benefit follows from these small means.
[Full results and every seed/view](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_attention_complete_review_v1/index.html).

**Completed dropout/consistency update:** all36 new fits completed:15 dropout
interaction,6 attribution controls and15 full/dropout consistency fallback.
All180 fixed structural-crop pairs are scored. The dropout+attention mean
DreamSim0.296338 improves over zero0.310686/repeat0.313488, but worsens against
attention alone0.283284 and shifted attention+dropout0.276301. Shifted beats
aligned in every seed; the aligned combined crop mean0.254315 is worse than
zero0.230213/repeat0.249520 and attention alone0.243341. This does not support
the selected important-region fidelity hypothesis.

Consistency alone gives whole DreamSim0.286732 versus controls0.308437/0.285109;
consistency+attention0.308862 fails to improve on either component. Repeat
variation is material; no equivalence or significance claim is made. The
[complete36-fit review](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_dropout_completed_review_v1/index.html)
retains every seed/view and other metrics. The original validation screen failed,
so t04 dropout confirmation was not launched. The declared consistency fallback
ran and is now complete. No training is currently queued by this batch. These
results do not establish a reliable positive FSGR method; they can support an
honest sensitivity and failure analysis. Feature loss and weighted L1 were off
in these particular attention/regularization experiments. The10 reporting views
remain unscored. [Novelty assessment](NOVELTY_UPDATE_20261029.md).

**Posthoc shifted-map mechanism diagnosis:** exact overlays on85 training images
do not show systematic new edge emphasis (43/85 increase the luminance-gradient
overlap proxy). Among15 validation seed/view pairs, shifted output has mean
DreamSim0.276301 versus aligned0.296338. A sigma4 frequency composite retaining
aligned high-frequency residuals but shifted low frequencies scores0.279089;
the converse scores0.308074. Most of the original mean gain comes from055
(0.483722→0.336112), where visual inspection shows reduced broad veil obstruction;
the other four views average a0.011857 regression. These artificial composites
are diagnostic pixel arrays, not rendered reconstructions, and clipping, boundaries
and nonlinear scoring prevent additive attribution. Six read-only final-model
replays demonstrate changed priority when geometry and current error are fixed,
but do not recover historical growth states. The evidence favors broad artifact
reduction over fine-detail transfer as an account of the score change; the training
mechanism remains unresolved. No reporting views were scored or used by the teacher.
[Full diagnostic report](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261029_shift_mechanism_v1/review/index.html).

## Abstract

Foundation-model guidance can influence Gaussian reconstruction through image weighting, primitive allocation, feature matching, or geometric supervision. We study these interventions while fixing supplied WRIVA camera poses and separating dense scene recreation from missing-view synthesis. Both protocols score the same images, but only dense recreation includes those images in training. Our experiments retain ordinary Splatfacto continuation, guidance-disabled controls, and a native expected-depth rendering control. Initial feature-weighting gains do not survive capture and initial-seed checks. A low-weight VGGT depth prior improves discovery-set mean DreamSim in both protocols, while individual views regress and alternative weights or confidence masks can cause severe appearance collapse. Fixed-setting geometric-prior and gradient-routing replications fail to establish a reliable gain over their controls. Training-derived initialization and empty-space interventions also give mixed results. Hardware imbalance and pre-guidance optimization divergence require further controlled runs. The completed evidence currently supports exploratory sensitivity and failure analysis; it does not establish that the original FSGR architecture reliably improves reconstruction.

## 1. Introduction

An additional visual prior can improve an image metric without reliably improving a reconstructed scene. Its apparent benefit may depend on supplied calibration, the views available during optimization, the native optimizer trajectory, and which Gaussian parameters receive guidance. A useful comparison must therefore identify which intervention produced the gain and which views paid for it.

We investigate Feature-Steered Gaussian Refinement (FSGR) against Splatfacto using identical WRIVA poses. The original implementation combines activation-derived image weights, feature-steered adaptive density control, and a frozen VGGT feature objective. These components should be assessed separately before attributing an aggregate gain to their combination. We additionally investigate geometric guidance after appearance and allocation controls leave foreground streaks and floaters unresolved.

The intended contributions are a controlled evaluation protocol, reproducible component and gradient-routing interventions, and a method-specific failure analysis. Their final scope depends on the outstanding experiments. We do not claim a new foundation model, a full reproduction of a prior depth-regularized method, or a uniformly superior FSGR configuration.

## 2. Related work and attribution

[VGGT](https://github.com/facebookresearch/vggt) supplies frozen visual features and multi-view geometric predictions. Feature magnitudes are heuristic activation proxies; they are not extracted attention probabilities or validated human saliency.

[DNGaussian](https://arxiv.org/abs/2403.06912) motivates depth supervision, global/local depth discrepancies, and separating depth gradients from Gaussian shape optimization. Our controls use expected camera-z depth and robust normalized discrepancies. They do not implement its complete hard/soft depth formulation or neural color renderer.

[VGGS](https://ojs.aaai.org/index.php/AAAI/article/view/38074) is close prior work: it uses VGGT multi-view geometry, anchor-calibrated depth, and relative-depth supervision for sparse-view surface reconstruction. We do not claim novelty for using VGGT depth to supervise Gaussians. Our camera-baseline scale estimation is not its surface-anchor refinement algorithm. A defensible distinction must come from the controlled interaction and failure evidence, beyond changing the dataset.

[Perceptual-GS](https://arxiv.org/abs/2506.12400) already studies perceptually guided primitive allocation using image-structure sensitivity. [Revising Densification](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/8041_ECCV_2024_paper.php) introduces error-driven allocation, count control and opacity corrections. Generic perceptual densification is therefore not an FSGR novelty claim. Our learned-guide comparisons need to isolate value beyond RGB structure and native allocation.

## 3. Methods

### 3.1 Native reference and original FSGR components

The reference is native Splatfacto photometry and adaptive density control. Cameras and intrinsics remain fixed. The original FSGR branches modify:

1. Photometric weighting: a cached activation-derived map spatially reweights L1. The controlled weighting screen normalizes weights to retain the mean loss scale.
2. Density allocation: saliency changes the threshold at which visible primitives are split or duplicated.
3. Feature matching: frozen VGGT render/reference tokens provide an auxiliary perceptual objective. Preprocessing and the reference target must match the rendered branch.

Corrected continuation studies isolate image weighting with perceptual and explicit feature-density coefficients zero. Matched magnitude ranks, normalized feature contrast, and RGB patch contrast test whether placement matters beyond map scale and spread. These continuation studies are not substitutes for full-from-scratch three-component ablations. Historical experiments with different split identities or unmatched controls are not used as current quantitative evidence.

### 3.2 Training-only geometric prior

The geometric control retains native photometry and density control and disables the original three feature-guidance branches. A frozen VGGT teacher processes three spatially separated training-camera anchors and at most five additional training images per context. Positive camera-baseline scale ratios align depth units with the supplied camera frame. The student still uses the supplied WRIVA cameras.

Square padding is inverted with pixel-center sampling onto a 192×256 target grid. Targets must be finite, positive, and inside a declared capture-relative range. The quantile mask retains confidence at or above its per-image 30th percentile, including ties. A separate floor-filtered experiment also removes the head's exact minimum confidence value of1. These scores are not calibrated probabilities. Every target manifest must match the exact training identities and camera/split JSON hash.

The additional objective averages masked global and local normalized Smooth L1 discrepancies. Local tiles are32×32; detached variance floors preserve finite gradients in flat regions. The prior starts after1,000 updates and ramps for another1,000. Discovery weights are0.001 and 0.01. This normalization is an inspired control, not an exact implementation of DNGaussian's losses.

### 3.3 Gradient routing

The coupled control shares the native RGB+expected-depth render. Direct depth gradients can influence all geometric parameters and the projected-mean gradients used by native density control.

A separate-all depth branch retains gradients on positions, opacity, scale and rotation but does not contribute directly to the native projected-mean density statistics. A shape-frozen branch uses that same separate render while detaching scale and rotation only for depth supervision. All parameters retain ordinary RGB gradients. Comparing separate-all with coupled isolates branch/density-statistic effects; comparing shape-frozen with separate-all isolates shape-gradient routing. A depth-only backward canary checks these routes and forward-depth agreement.

### 3.4 Initialization controls

A separate baseline study asks whether training-derived geometry is more useful before optimization than as an additional loss. We sample trusted training-depth points and retain samples supported within 10% relative depth by at least two of four neighboring training cameras. Lack of support includes lack of visibility and must not be interpreted as a depth-error rate. We select 50,000 points without replacement and retain native initialization capacity.

Geometry-only initialization replaces native random positions and their nearest-neighbor scale initialization. Native colors, rotations, opacity and remaining SH coefficients are preserved exactly. Geometry-plus-color initialization additionally replaces initial DC colors using corresponding training-image pixels. A fresh random native RGB control repeats the original recipe. All three arms use native RGB photometry and density control without feature or depth objectives. These are conventional baseline controls, not a novel FSGR method.

### 3.5 Empty-space diagnostics

Frozen-field inspection identifies high-opacity primitives near the renderer's camera near plane in a severely blurred view. Coarse alpha compositing estimates their image contribution; masking a few contributors does not reliably reveal a clean scene. A separate diagnostic masks opacity inside training-camera exclusion spheres, using 10% or 25% of each camera's fifth-percentile trusted teacher depth. An optional support-cloud guard protects primitives near training-derived consistent points. The fields are restored exactly after rendering. These exclusion volumes are heuristic, not certified free space.

An in-training control instead samples 16 positions along trusted training rays between the native near plane and one quarter of teacher camera-z depth. It penalizes summed Gaussian opacity density at those points, detaching Gaussian scale and rotation only in this auxiliary objective. All arms retain native RGB photometry and adaptive density control. A zero-weight arm computes the same sampling and density graph; active weights are 0.0001 and 0.001 with the same warmup and ramp. The density surrogate differs from native alpha compositing. Near-camera occlusion regularization is motivated by [FreeNeRF](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_FreeNeRF_Improving_Few-Shot_Neural_Rendering_With_Free_Frequency_Regularization_CVPR_2023_paper.html); this is not a reproduction of that method or a novelty claim for empty-space regularization.

## 4. Experimental design

### 4.1 Captures and coverage

| Capture | Protocol | Training images | Validation images | Reporting images | Evaluation overlap with training |
|---|---|---:|---:|---:|---|
| t02 | Dense recreation |100|5|10|Intentional, including teacher input|
| t02 | Held-out synthesis |85|5|10|None, including teacher input|
| t04 | Dense recreation |300|15|30|Intentional, including teacher input|
| t04 | Held-out synthesis |255|15|30|None, including teacher input|

The validation/reporting identities and camera parameters match across protocols within a capture. These are coverage experiments, not100% versus90% capture-budget comparisons. t02 and t04 are two captures of the same campus, not independent sites.

### 4.2 Controls and selection

Discovery uses t02 initial training seed 42. Locked diagnostic replication uses t04 seed 42 and genuinely retrained t02 seed 43, each under both protocols. Changing only a continuation camera-order seed does not count as a new scene-training seed. Initial Gaussian tensors must match the native reference for the corresponding seed.

Full depth controls use the native30,000-update recipe,50,000 initial Gaussians, fixed cameras, and native adaptive density control. We retain both the original native 30k checkpoint and a stronger ordinary 33k continuation. A fresh native 30k control with expected-depth output enabled matches the rendering path used by geometric guidance. Gaussian counts vary and are reported; no fixed-capacity or efficiency advantage is claimed.

DreamSim `open_clip_vitb32` is primary; PSNR, SSIM and LPIPS are also reported. Selection uses validation only. The reporting-test evaluator has not selected the current methods. The discovery gate requires a lower mean, at least 80% of views no worse, and no increase larger than max(0.001,5% of that view's reference DreamSim). Mean changes and gate failures are both retained. Because the low-weight depth candidate failed this gate, its subsequent replication is explicitly diagnostic rather than promotion to a robust method.

The recorded GPU assignments are not uniformly matched. For example, the older t02 seed42 native RGB reference ran on an A100 while the fresh native RGB control ran on an A6000; the original seed43 dense RGB and fresh dense depth-output controls also use different GPU models. Those differences cannot isolate stochastic variability or the effect of enabling depth output. Historical loaded CUDA binary hashes were not recorded. Within the empty-space training screen, all reconstruction arms use A6000 and all held-out arms use A40, matching hardware within each protocol but confounding any cross-protocol interaction. Same-GPU canaries already differ before the first nonzero guidance update. Further causal claims therefore require a shared post-warmup state, complete optimizer/density/sampler/RNG restoration, and same-hardware repetitions.

The paired empty-space follow-up freezes weights zero, a second identical zero-weight fork, 0.0001, and 0.001 for both protocols and initial seeds42/43. Each case branches after native update1000 and completes updates1001–29999 on A6000. Restoration covers the native checkpoint, optimizer and scheduler state, gradient scaler, density-control state, training-camera queue and sampler, camera tensors, and Python/NumPy/Torch CPU/CUDA RNG. Canaries check component hashes and exact first RGB, camera and prior sample agreement. Later CUDA trajectories can still diverge; the second zero-weight fork measures this residual sensitivity. Reporting tests remain unused, and no protocol-specific winner is substituted. All sixteen branches are complete; the results do not establish a setting that passes all paired per-view gates.

### 4.3 Visual evidence

Blinded panels contain the original reference pixels and checksum-verified predictions. No human ratings have yet been received. Agent visual inspection is recorded separately from human verification.

Matched96-frame camera tours interpolate observed training-camera anchors, showing RGB, depth and opacity with a common display range. These paths have no ground-truth geometry or reference novel-view RGB. They diagnose artifacts but cannot establish geometric accuracy. Paths match across methods within a protocol; they differ across protocols.

## 5. Results

Current tables are regenerated from immutable metric artifacts in [the results supplement](results.md).

The corrected magnitude-rank candidate improved discovery dense DreamSim by about 0.85% versus ordinary continuation, but failed locked capture and initial-seed confirmation. A learned feature-contrast guide did not establish an advantage over matched RGB patch contrast.

The geometric discovery screen found mean gains in both protocols only for the quantile-mask weight 0.001 setting. Relative to the stronger ordinary native continuation, dense DreamSim changed0.050574→0.045039 and held-out DreamSim0.297978→0.275323. All original per-view gates still failed. Three alternative dense settings scored approximately0.159–0.166. Inspection shows a severely blurred parking-area view; several other views remain recognizable. Missing people and foreground artifacts persist.

On t04 dense recreation, the locked depth candidate improved over the older native reference but lost to its fresh native expected-depth control. This prevents attributing that aggregate improvement to the geometric prior. The t04 held-out mean improved slightly over the stronger ordinary baseline but still failed per-view preservation. Both fresh-seed depth candidates lose to their matched native depth-output controls (dense 0.077487 versus 0.048525; held-out 0.281891 versus 0.267722). Across all six cases, the candidate improves over the older ordinary baseline but loses to the matched depth-output control in three; every case fails per-view preservation. The prior therefore has not established a reliable improvement.

Routing discovery suggested a contrast: shape-frozen depth gives dense DreamSim 0.040254 versus 0.057954 for separate-all, but held-out DreamSim 0.353818 versus 0.270353. Approximately 93% of the signed held-out penalty comes from the close-person view. Both variants were fixed before replication, without substituting a protocol-specific winner. The contrast does not replicate consistently: t04 dense and fresh-seed held-out results reverse its direction, and all original gates fail. It does not establish a generalization boundary.

Training-derived initialization improves held-out DreamSim against its fresh RGB control (0.293936 to 0.259519 with geometry or 0.255996 with geometry and color), but PSNR and LPIPS worsen. Dense recreation collapses on several views (0.177283 to 0.310934 or 0.288940). These results do not establish a reliable baseline improvement.

Frozen camera-clearance masking gives small held-out improvements, including gate passes against the same unmodified fields, while degrading the best dense field. Baseline prediction hashes and DreamSim model parameters match exactly. The training-time empty-space screen is also mixed: dense DreamSim changes from 0.147163 at zero weight to 0.197022 at 0.0001 and 0.091712 at 0.001; held-out values are 0.282016, 0.306708 and 0.301566 respectively. Both active weights fail the all-reference gates. The dense mean improvement is dominated by partial recovery of one severely blurred parking view; three other views regress. Because these runs diverge before guidance begins, the improvement cannot yet be assigned to the regularizer.

Locked held-out cleanup confirmation applies the unguarded quarter-radius mask to native depth-output and coupled-depth fields on t04 seed42 and t02 seed43. t04 means improve from 0.424391 to 0.414429 and 0.390581 to 0.388935. Fresh-seed t02 means worsen from 0.267722 to 0.275591 and 0.281891 to 0.283997. All four cases fail the original per-view gate. Exact baseline prediction pixels and DreamSim weights match, with zero optimizer updates and all field parameters restored. The cleanup therefore does not establish a reliable missing-view improvement and is not promoted to an FSGR component.

The completed shared-state study gives a more specific conclusion than uniform degradation. At weight0.001, dense seed42 DreamSim is0.165423 versus zero-weight repeats0.166479/0.171605; dense seed43 is0.044738 versus0.046340/0.047449. Held-out seed42 is0.290435 versus0.270740/0.290556, whereas held-out seed43 is0.271873 versus0.273308/0.307862. The same guided setting therefore improves dense means on both seeds, but the held-out interpretation depends on seed and control repeat. All original paired per-view gates fail. The zero-weight mean spreads range from approximately2.4% to12.6%; two repeats do not estimate a confidence interval or establish statistical equivalence.

Canonical full-from-scratch native/disabled/L1/ADC discovery is also complete for t02 seed42 under both protocols. Held-out saliency ADC gives DreamSim0.386114 versus native0.293438 and disabled0.284567, with approximately2.23M final Gaussians versus1.27M/1.31M. Saliency L1 gives0.313774. Dense native/disabled means differ greatly (0.062392/0.174725), so single-run component contrasts require repeated controls. Feature-only and Full30k endpoints remain incomplete; successful short canaries establish execution, not final quality.

### 5.1 Next question: quality versus image budget

Low dense-reconstruction error can leave little room for an additional prior, while stronger priors may be more useful with fewer observations. This motivates a sample-efficiency study; it is not a reinterpretation of the current full-pool results. The current held-out scores also leave substantial error, so limited dense headroom cannot explain every negative result.

The proposed primary track uses fixed held-out validation/reporting targets and nested spatially distributed100/75/50/25% subsets of only the non-evaluation training pool. Each subset must be shared by FSGR and native Splatfacto. Teacher contexts and caches may use only that subset. Compare both methods at equal image count, then ask whether a lower-budget FSGR run matches the full-budget native reference. Report actual image counts, all four image metrics, primitive counts and computation; fewer captured images does not imply faster optimization. Any claim of matched quality requires a declared equivalence margin and repeated training runs. See [the proposed protocol](sample_efficiency_protocol.md). No reduced-image improvement is claimed before those experiments.

## 6. Failure analysis and limitations

Provisional visual categories include missing or inconsistent people, foreground streaks and floaters, blurred appearance collapse, facade/detail loss, and glass/reflection mismatch. These observations are hypotheses for a human-reviewed taxonomy, not completed annotation results.

The evidence is limited by two captures at one campus, small correlated validation sets, multiple exploratory interventions, native training variability, and varying Gaussian counts. Feature-guide caches use single-image contexts while geometric priors use multi-view contexts; a gain cannot be attributed solely to supervision placement without matching teacher context. RGB/depth channel parity in a single forward pass does not imply deterministic optimization over 30,000 updates. Separate depth renders add computation, so update-matched results do not imply time efficiency.

Before submission, the study needs a locked final comparison on unused reporting views, enough independent training runs to characterize variability, completed human failure verification, final method ablations for any retained combination, and a justified contribution relative to VGGS and DNGaussian. The current draft deliberately leaves these conclusions pending.

## 7. Conclusion — pending final experiments

The completed experiments show why foundation-model guidance needs component controls and per-view inspection. They do not yet establish a reliable improvement of the original FSGR architecture. The final paper should state the strongest conclusion supported by the locked experiments, even if that conclusion is a reproducible boundary or failure mechanism rather than uniform dominance.
