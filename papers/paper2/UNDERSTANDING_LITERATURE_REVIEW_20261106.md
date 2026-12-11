# Understanding guidance and Gaussian allocation: literature and design review

Reviewed 6 November 2026. Owner: master/designator session. Status: U0 complete;
literature/design only. No new reconstruction jobs, method, sweep or experimental
budget is activated. Authors remain pending. The previous R0–R5 cycle and its
terminal NO_GO for JRTG remain unchanged.

## Decision and comparison of directions

The user selected an understanding-centered Paper 2 as the primary direction.
The target is a general, experimentally supported explanation of how guidance
changes allocation, reconstruction quality and held-out failure risk. A new
quality-improving method is optional; new knowledge and convincing evidence are
required. The two method directions remain possible consequences or alternatives.

| Direction | Required contribution | Fit to present evidence | Principal unresolved burden |
|---|---|---|---|
| Understanding guidance and reliable allocation | Identify mechanisms and their boundaries through controlled interventions, then derive useful diagnostic or evaluation principles | Closest fit: component controls, attention-placement surprises, native repeats, exact-history replay and the failed local gate | Establish a novel explanation beyond prior disagreement/gradient analyses, connect it to held-out outcomes, and replicate beyond the campus/harness |
| Structure-preservation objective and method | Define the structural property, optimize it, and demonstrate perceptual or measured geometric benefits | Some visual and metric disagreement motivates it; no validated objective/method currently establishes the claim | Ground truth or defensible structural endpoints; a working intervention; competitive baselines; generalization |
| Sparse-view quality-versus-capture method | Obtain a convincing quality/capture-cost trade-off against strong sparse-view methods | Existing nested budgets are useful discovery evidence, but gains are mixed | Strong sparse-view baselines, coverage-aware input selection, teacher/input cost and exposure accounting, reproducible advantage |

This ordering is a project judgment, not a literature theorem that successful
methods require a complete understanding first. The analysis direction has its
own substantial novelty and generalization burden. It cannot be made publishable
merely by relabeling an unsuccessful method campaign.

## Search scope and evidence quality

The search covered densification randomness, disagreement/error, initialization
interactions, gradient failure modes, perceptual/structure-guided allocation,
split/clone roles, stochastic exploration, loss-aware refinement and evaluation
reproducibility. Targeted queries also combined Gaussian splatting with causal
analysis, topology replay, shuffled guidance, and random allocation controls.
Only primary papers, author pages and publisher records support the technical
summaries below; third-party generated reviews were not used as evidence.

This is a targeted novelty review, not an exhaustive clearance. Versions and
access depth matter. Full HTML availability does not mean every equation or
implementation has been verified. No published implementation was executed or
source-audited in this phase. Acceptance labels below are those reported by the
primary records as of the review date; preprints are not treated as peer reviewed.

Public source snapshots and retrieval SHA-256 hashes are in
`local_artifacts/fsgr_research/20261106_understanding_literature_v1/` at the
workspace root. `SOURCE_MANIFEST.json` records URLs, retrieval times and failures.
There are 13 successful snapshots and one direct access failure (SSRN); the
SSRN abstract was visible in a search-indexed primary record. Extracted text is
for local reading. It is not a new experiment or a claim of reproduction.

## Closest starting papers

### 1. CoR-GS — the strongest direct overlap

[CoR-GS: Sparse-View 3D Gaussian Splatting via Co-Regularization](https://arxiv.org/html/2405.12110v2)
— Zhang et al.; ECCV 2024; arXiv v2, 11 July 2024.

Sections 3.1–3.2 and Appendix A connect stochastic densification to differences
between reconstructions. Point and unseen-view rendering disagreement increase
during densification; masking high-disagreement regions improves remaining-region
error. The method combines co-pruning and pseudo-view co-regularization. Its
geometric references include dense-trained Gaussian fields rather than exclusively
independent geometric ground truth. **Therefore neither densification-induced
variability nor disagreement as an error indicator is a new headline claim.**

Our possible distinction is an intervention that separates informative guidance,
continuous optimization, allocation history and population effects. The sections
reviewed do not establish that full separation. An exact replay/implementation
comparison remains necessary before claiming a methodological novelty.

### 2. The Role of Initialization — the best analysis-paper template

[The Role of Initialization in 3D Gaussian Splatting](https://arxiv.org/html/2603.20714v4)
— Desiatov and Sattler; accepted ACCV 2026 per author metadata; v4, 7 October 2026.

The study explicitly centers systematic analysis, crossing initialization and
densification in one implementation, with capacity controls, geometric accuracy
and on/off-trajectory NVS. Dense initialization does not consistently improve
standard image metrics with strong densification, while helping off-trajectory
views and geometry. Section 4 and Appendices O–P provide useful protocol,
multi-seed and per-scene reporting precedents. This both supports the analysis
format and rules out claiming initialization interactions or image/geometry
disagreement as untouched territory. [Author implementation](https://github.com/deivse/ivd_splat).

### 3. AbsGS and Revising Densification — known mechanisms to rule out

[AbsGS: Recovering Fine Details for 3D Gaussian Splatting](https://arxiv.org/abs/2404.10484)
— Ye et al.; arXiv, 16 April 2024. Abstract-level screening in this phase.
It diagnoses cancellation of positional-gradient contributions and changes the
aggregation used to trigger refinement. A guidance-induced gain might reflect
how this existing trigger responds, rather than useful semantic information.

[Revising Densification in Gaussian Splatting](https://arxiv.org/html/2404.06109v1)
— Rota Bulò, Porzi and Kontschieder; ECCV 2024; arXiv v1, 9 April 2024.
Sections 3.1–3.5 analyze gradient-trigger limitations, route pixel error to
primitives, correct cloning opacity, control growth, and replace opacity resets.
They explicitly note sensitivity of gradient thresholds to changes in the loss.
Thus map-guided refinement, resource controls and loss/trigger coupling are not
new by themselves. These are essential mechanisms and baselines for our study.

### 4. Perceptual-GS — a close guidance/allocation comparator

[Perceptual-GS: Scene-adaptive Perceptual Densification for Gaussian Splatting](https://arxiv.org/html/2506.12400v2)
— Hongbi Zhou and Zhangkai Ni; accepted ICML 2025 per author metadata; v2, 20 June 2025.

Sections 3.2–3.4 describe edge-derived binary sensitivity maps, a learned
per-Gaussian sensitivity branch, sensitivity-guided refinement and adaptive
depth reinitialization. This closely overlaps the idea of placing more capacity
in perceptually important areas, although its cue is different from VGGT
attention. Its method package has several moving parts: reproducing the whole
package and isolating the guidance component are separate questions. We should
compare matched information/placement controls and resource trajectories, rather
than assume attention is causally responsible for a score change.
[Author implementation](https://github.com/eezkni/Perceptual-GS).

### 5. Decomposing Densification — operation roles already studied

[Decomposing Densification in Gaussian Splatting for Faster 3D Scene Reconstruction](https://arxiv.org/html/2507.20239v1)
— Huang, Liu and Wong; arXiv v1, 27 July 2025; venue not verified here.

The paper analyzes split versus clone, relating splitting to spatial spread and
cloning to local refinement, then proposes a staged schedule with resolution
changes and pruning. Distinct operation roles and early clustering are already
part of the literature. For us, operation identity, timing, ancestry and growth
trajectory are candidate explanatory variables; final Gaussian count alone
cannot represent all those changes.

### 6. Exploration Matters — why reducing variability is not the objective

[Exploration Matters for Escaping the Blur Trap in 3D Gaussian Splatting](https://arxiv.org/html/2607.17965v1)
— Wang et al.; arXiv v1, 20 July 2026; venue not verified here.

Its gradient analysis and component ablations distinguish depth-related and
occlusion-related optimization limitations, and motivate random seeding and
random splitting. This is a direct predecessor for an understanding-first
failure diagnosis. Its component-specific mathematical statements should not
be generalized to every gradient contribution or dataset. Crucially, stochastic
exploration can be useful: reproducibility, correct allocation and good held-out
quality are different properties. Our failed gate cannot establish that every
stability-oriented rule is bad, or that variability is always harmful.

## Further boundaries and design references

| Primary work | What is already addressed | Consequence for our question / access depth |
|---|---|---|
| [3D Gaussian Splatting as Markov Chain Monte Carlo](https://arxiv.org/abs/2404.09591v3), Kheradmand et al.; v3 February 2025 | Stochastic exploration, relocation and explicit population control | A useful exploration baseline; noise can improve quality. Abstract screened; implementation not audited |
| [Variance and Displacement Consistency Aware Densification](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1), Bender et al.; VMV 2026 | Temporal gradient variance and displacement consistency used for selective growth | Generic temporal noise filtering is not a fresh contribution. Publisher abstract/metadata read; PDF not reviewed |
| [Counting Contributions, Not Views](https://arxiv.org/html/2610.27108v1), Rogge et al.; accepted ACCV 2026 per author metadata; 19 October 2026 | Occluded primitives dilute statistics when counted as observed; contribution-aware normalization | Visibility/normalization confounds must be checked before crediting guidance. Abstract/intro screening, full HTML archived |
| [Unified Loss-Aware Density Control for 3DGS](https://arxiv.org/html/2611.02044v2), Kim et al.; accepted NeurIPS 2026 per author metadata; v2 3 November 2026 | Taylor-based split/clone/opacity decisions; Appendix E discusses omitted explicit cross-primitive effects | Generic loss-aware control is crowded. Local training-objective decisions do not themselves establish held-out reliability. Abstract/limitations read |
| [Faster 3DGS Convergence via Structure-Aware Densification](https://arxiv.org/html/2604.28016v1), Lyu et al.; SIGGRAPH 2026; 30 April 2026 | Projected extent versus image frequency, anisotropic splitting and multi-view consistency | A strong structural alternative/baseline already exists; attention or edges alone are insufficient novelty. Abstract screened; full HTML archived |
| [Revisiting Densification in Sparse-View 3DGS: The Role of Stochasticity](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7412571), Deng et al.; SSRN posted 4 September 2026 | Candidate-response diversity and stochastic primitive proposals | Relevant overlap with exploration explanations. Primary indexed abstract only; direct access 403; peer review and full claims unverified |
| [NerfBaselines](https://arxiv.org/abs/2406.17345v2), Kulhanek and Sattler; NeurIPS 2025 Datasets & Benchmarks per author metadata | Small evaluation-protocol changes can shift reported comparisons; reproducible cross-method evaluation | Common renderer/metric protocols are prerequisites, not by themselves a new allocation explanation. Abstract screened; [official project](https://jkulhanek.com/nerfbaselines/) |

## Candidate contribution after accounting for prior work

Working question: **When does guidance improve held-out reconstruction by adding
useful scene information, and when does it merely perturb an adaptive allocation
trajectory? How do these effects change the distribution of errors and failures?**

This is a candidate gap from the reviewed work, not a verified first-of-its-kind
claim. The novelty would need to be a supported decomposition and a reusable
conclusion, rather than another demonstration of seed sensitivity. FSGR is a
starting case study; a broad guidance claim needs other guidance mechanisms and
published comparators.

Four questions organize a possible next design:

1. **Information versus perturbation.** Does aligned guidance outperform
   distribution/strength-matched spatial controls after accounting for sampling,
   cost and population? Existing shifted-map observations motivate this question
   but do not answer it generally. A failed alignment comparison is not proof
   that all teacher information is useless.
2. **Continuous versus discrete routes.** Can the effect be localized to parameter
   gradients, selection of growth parents, count/schedule, or interactions among
   them? Full-state forks, within-lineage interventions and topology-history
   controls are potential tools. Replay is an oracle, and changes a joint bundle
   of decisions; it does not automatically identify a unique mediated percentage.
3. **Training response versus generalization.** Which interventions affect held-out
   mean, predeclared view tails and repeat variability? Can any training-available
   diagnostic prospectively predict harmful allocation? A shared bias can remain
   stable; a useful exploration step can increase disagreement. Neither direction
   is assumed in advance.
4. **Scope and practical consequence.** Does the explanation survive independent
   scenes, strong initialization and more than one density-control implementation?
   The output could be a diagnostic, evaluation standard or experimentally verified
   boundary, even if no new densifier wins. Purely descriptive tables are insufficient.

For an understanding-centered paper, done would mean a defensible answer to a
small, predeclared subset of these questions, appropriate counterfactual controls,
independent confirmation and released reproducibility materials. It would not
mean finding a winning setting. A failure to identify new effects beyond the
closest papers is a legitimate stopping outcome.

## What existing project evidence contributes—and does not

| Evidence | Supported interpretation | Missing for the proposed paper |
|---|---|---|
| AUTH-94 and R1 component/control audit | Mixed effects, guide-placement surprises, native/repeat sensitivity and coupled source routes motivate attribution | Discovery-selected comparisons do not independently confirm a general mechanism; retain all negative runs |
| R2 exact-history intervention | Joint history control reduces repeated-run training-loss RMS 61–79% in four capture/seed cases | No held-out causal endpoint in R2; identities/counts/order/split RNG jointly controlled; execution-path limitations; no claim of explained variance |
| R3 frozen JRTG versus native/repeats/unbounded | This gate failed perceptual/tail criteria despite better PSNR/SSIM and lower population | Does not prove a universal stability/quality trade-off; extensive rejection suppresses growth; no guidance in this intervention |
| Current scene coverage | Two captures supply within-campus replication | Not two independent sites; random initialization and one harness limit generality; geometry and human preference unestablished |

The old NO_GO rejects the frozen remedy and closes its budget. It is not evidence
that the understanding direction has been disproved. Equally, these useful
diagnostics do not already constitute a main-conference-ready paper.

## Reading order and next eligible action

Read CoR-GS §3/Appendix A first, Initialization §4/Appendices O–P second, then
Revising Densification and AbsGS, Perceptual-GS, and Exploration Matters. The
remaining works constrain baseline choice and prevent rediscovering known fixes.

Before any new fit: audit the closest implementations for the proposed controls;
select one explanatory claim and its falsifier; write a new bounded experimental
design with endpoints, independent scenes, controls, budget and stopping rules.
The old R3/R4 specifications are not reused or reopened. This review completes
the requested literature starting point; it does not authorize that future campaign.
