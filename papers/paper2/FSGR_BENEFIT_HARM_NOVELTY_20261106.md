# When does feature guidance help or harm? Novelty and publication assessment

Date: 6 November 2026. Owner: master, single session. This is a targeted
primary-source review and prospective design decision, not an experimental result.
Evidence base: `local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/b0/`
relative to the workspace root. Retrieved HTML and text, URLs, retrieval times,
SHA-256 hashes, and retrieval failures are recorded in `SOURCE_MANIFEST.json`.

## Decision

**CONDITIONAL_GO_TO_FEASIBILITY. The question can support a main-conference
understanding paper; the current evidence is not such a paper.** No exact match
to the proposed complete causal study was identified in this bounded review.
That does not establish first use. The mechanism is a hypothesis, and a new
combination of controls is not itself a substantial knowledge contribution.

Selected question: **Under what conditions does feature guidance change from
helping to harming unseen-view quality, and which interaction in the training
process causes that change?**

The executable first hypothesis is an interaction between a feature objective's
parameter-update route, its direct contribution to adaptive-density statistics,
and an explicit attention-based growth policy. This narrows the broad question
to a manipulable training condition. It does not promise an explanation of all
scene differences, all 94 fits, all guidance methods, or every failure.

**Explicit negative assessment:** a paper reporting only inconsistent FSGR runs,
known loss-to-growth coupling, another shifted-map comparison, or reduced
training-loss divergence would not meet our top-conference objective. Nor would
an isolated bug fix, a favorable pair of runs, or an imprecise null result.

## Search scope and access depth

The review extends the earlier U0 review and U1 novelty V2, rather than treating
their broad-claim rejection as a rejection of every explanation of inconsistency.
Queries included Gaussian splatting with gradient conflict, feature/perceptual
loss, parameter updates, decoupled densification, gradient routing, causal
allocation, benefit/harm, and sign reversal. Primary papers were read at the
sections below. Secondary search summaries were used only to locate primary
sources; they are not evidence for technical conclusions.

The closest new addition is Drop-In Perceptual Optimization, including its
explicit discussion of loss scale, primitive budgets and warm-up. AD-GS and
Effective Gaussian Management also substantially constrain novelty. New code
execution or a full comparator implementation audit was not performed. Earlier
official source pins remain historical references; B1 must check exact source
semantics and versions before implementation. Online versions can change; the
retrieved bytes are the review record. This review is not a systematic census.

## Closest prior work

| Primary source and sections inspected | Established overlap | Remaining distinction to test, not an absence claim |
|---|---|---|
| [CoR-GS](https://arxiv.org/html/2405.12110v2), §§3–4 and Appendix A | Studies field disagreement, its increase during densification, and its association with reconstruction error; co-regularization acts on disagreement. | Explain a conditional guidance effect by independently intervening on gradient routes, with held-out consequences and native/sham controls. Generic variability is already covered. |
| [Drop-In Perceptual Optimization](https://arxiv.org/html/2603.23297), §2.2, §4.1, Appendices A.2–A.3 | Explicitly recognizes that the objective changes both parameter updates and growth; calibrates loss scale for Gaussian budgets and uses warm-up to mitigate instability. | Determine whether selective feature gradients, beyond a global scale change, cause a reproducible benefit/harm boundary under a specified growth context. The two-route observation itself is not new. |
| [FreGS](https://arxiv.org/html/2403.06908v2), §3.2 and ablations | Uses frequency regularization to alter gradients and improve densification. | The proposed study estimates conditional effects of allowing the extra signal into each route, rather than claiming the first auxiliary loss that changes growth. |
| [Perceptual-GS](https://arxiv.org/html/2506.12400v2), §§3.4–3.5 and component analysis | Combines RGB and sensitivity losses with explicit sensitivity-based allocation; discusses loss weighting suppressing growth. The image sensitivity cue uses Sobel-based processing, not VGGT features. | Test how objective and allocation-policy combinations change benefit/harm, with selective routing at an otherwise common state. A combined guidance system or its ablation is insufficient novelty. |
| [AD-GS](https://arxiv.org/html/2509.11003v1), §§3.2–3.3; SIGGRAPH Asia 2025 metadata | Alternates high/low densification with different supervision; diagnoses artifacts under sparse input. | Independently manipulate gradient routes while keeping schedule and continuous objective fixed within the relevant contrast. Another argument for delaying or limiting growth would be weak. |
| [Effective Gaussian Management](https://arxiv.org/html/2509.12742v1), §4.2 | Uses conflicting appearance/geometry gradients to motivate separate Gaussian attributes, rendering and densification operations. | Isolate parameter versus density-statistic routes for an image feature objective, and test a condition predicting the sign of held-out effects. Generic gradient conflict or decoupling is prior art. |
| [Revising Densification](https://arxiv.org/html/2404.06109v1), §§3.1–3.4 | Analyzes gradient-based criteria, derives error-based selection and opacity correction, and controls growth. | Rule out loss scale, operation semantics and execution changes before attributing a new sign-changing effect to guidance. The extra backward computation must be controlled. |
| [AbsGS](https://arxiv.org/html/2404.10484v1), §3 | Analyzes cancellation in aggregated positional gradients and changes their accumulation. | A feature-route contrast must preserve the backend's vector/absolute-gradient semantics. Rediscovering gradient cancellation is not the intended contribution. |
| [The Role and Relationship of Initialization and Densification](https://arxiv.org/html/2603.20714v1), §§4–5 | Studies initialization quality and its interaction with densification, including difficult evaluation viewpoints. | A random-initialization campus effect needs strong-initialization confirmation. Initialization sensitivity alone is already studied. |
| [Exploration Matters](https://arxiv.org/html/2607.17965v1), optimization analysis and experiments | Studies optimization traps and stochastic exploration. | Reduced disagreement cannot be assumed to improve accuracy. A route explanation must retain beneficial exploration as an alternative. |
| [Unified Loss-Aware Density Control](https://arxiv.org/html/2611.02044v2), §4 and Appendix E | Models local loss changes for split, clone and opacity operations, with same-state examples. | Local objective response does not establish a guidance benefit/harm boundary on unseen views. Same-state interventions and loss-aware allocation are not new by themselves. |
| [3DGS-HPC](https://arxiv.org/abs/2603.07587), abstract and [official project](https://cnhaox.com/3DGS-HPC/) | Identifies limitations of semantic/perceptual cues under optimization-induced appearance changes for distractor handling. Full text archived; detailed method not audited here. | Do not claim that feature unreliability on imperfect renders is newly discovered. Our primary condition is a controlled allocation policy, not a newly asserted semantic failure. |

Earlier U1 V2 covers CDC-GS, CAFe-GS, AttentionGS, fixed-budget confidence-aware
densification, target-count control and pruning. These remain relevant if we
claim alignment, parent identity, or effects beyond count. Their previous audit
is preserved at `20261106_understanding_allocation_v1/u1/novelty_worker/`.

## What would constitute new knowledge

A defensible result would connect all three pieces:

1. A repeatable conditional change in guidance's held-out effect, established
   beyond native/wrapper/execution variation and with uncertainty reported.
2. A selective intervention that changes that effect as predicted, while keeping
   the continuous objective, common initial state, and extra computation valid
   for the comparison. A scale-only control distinguishes selective statistics
   from a trivial change in overall gradient magnitude.
3. Independent confirmation and a useful consequence: a validated boundary on
   composing guidance and growth policies, or a training-available diagnostic.
   The current plan selects the boundary route; it does not fit a new predictor.

The four route arms are C00 (neither feature route), C10 (parameter route only),
C01 (density-statistic route only), and C11 (both). C01 is a diagnostic policy.
Removing the direct feature contribution to ADC does NOT freeze topology:
parameter changes still alter later RGB gradients, pruning and visibility.
These are controlled policy effects, not a unique decomposition of natural
mediation or a percentage of variance explained.

The primary condition is explicit attention-based growth off versus on.
Shifted maps are a discovery null, not an eligible favorable condition selected
for the final headline. The rule may explain composition of components without
predicting unseen scene classes. That narrower scope must remain explicit.

## Existing evidence and limits

AUTH-94 is discovery evidence with mixed arms, seeds and protocols. It contains
two campus captures, not 94 independent scenes. Native-repeat variation and
opposite attention/shifted comparisons motivate the question; they do not prove
a reproducible sign reversal. The feature and explicit-map branches also cannot
be treated as the same intervention.

R2's joint-history replay reduced training-loss RMS divergence in four cases.
It did not measure a held-out causal quality effect or isolate feature routes.
R3's JRTG method failed and remains closed. Its PSNR/perceptual conflict does not
prove that stabilization is generally harmful. Historical results stay visible.

## Publication assessment and stopping rule

This is a plausible main-conference **analysis contribution**, conditional on a
nontrivial supported finding. It is not presently publication-ready and no
acceptance probability is claimed. CVPR's official review guidance considers
knowledge advance and potential impact; a state-of-the-art score is not a
universal requirement. This supports the contribution type, not acceptance of
this particular project. [CVPR 2026 reviewer guidance](https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines)

For our target, require valid interventions; a frozen, confirmed held-out
contrast; a specific condition and mechanism; a practical boundary; strong
initialization; transfer checks; and a complete negative/uncertainty record.
Exact sign reversal requires supported benefit in one condition and supported
harm in the other. A difference of effects alone is only moderation. A narrow
confidence interval inside a practical margin can support bounded equivalence;
failure to reject zero cannot.

If only known scale/count behavior, run noise, a wrapper artifact, or an isolated
campus observation remains, state **NO_NEW_EXPLANATION** or **SCOPED_FINDING**.
If precision is inadequate, state **INCONCLUSIVE_PRECISION**. Do not market these
outcomes as having met the main-conference goal. New controls alone do not clear
that goal. Recheck the literature after discovery when the actual claim can be
written precisely, before opening fresh confirmation.

## Next eligible action

B1: reconcile the historical contrasts, inspect/pin the closest code, freeze
the four-route and scale-only implementation, close input/exposure gaps, and
write the B2/B3 specifications. B0 supports this feasibility work only. The
redesign request has not submitted or released scientific jobs. The new master
plan is root `PLAN.md`; old U1–U6 manifests are not release authority.
