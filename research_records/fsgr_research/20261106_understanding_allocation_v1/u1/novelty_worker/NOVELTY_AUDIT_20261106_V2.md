# U1 novelty audit, version 2 — 6 November 2026

Status: **broad claim rejected as insufficiently novel; narrow causal claim
remains plausible but not cleared.** This audit does not establish first use or
main-conference suitability. It covers primary papers, exact interventions, and
official code where available. It is a targeted review, not a systematic
literature search. No runs or quality outcomes were examined.

## Candidate under review

The original broad question was: *when does guidance improve held-out results by
adding useful information, and when does it only change the adaptive allocation
trajectory or Gaussian count?* This question, without a narrower intervention,
is not a novelty claim. Prior work already studies perceptual or visual cues for
allocation, reversed guidance, count-controlled comparisons, and fixed-budget
placement policies.

The narrow surviving candidate is:

> At a common trained state, does assigning a fixed, typed number of clone/split/
> prune operations to parents ranked by an aligned training-image cue change
> short-horizon held-out error relative to a histogram-preserving displaced cue,
> the original gradient ranking, and uniform parent choice? Do full-run aligned
> and shifted guidance arms show a corresponding held-out tail or repeat-risk
> effect?

This is conditional on the cue, operation recipe, training state and datasets.
It is not a claim that attention is generally useful, that equal counts imply
equal capacity, or that the proposed contrast is the first such test.

## Closest precedents and exact overlap

| Work and version | What the paper/code establishes | Effect on our claim |
|---|---|---|
| **CDC-GS**, NeurIPS 2025; official checkout HEAD `84ba6188fc808bdc4118a0ca398e4ddc26da317a`, tree `3f04f2e1ad403de666cd864dd4da5a50e9140000`; no submodules; working tree clean | Uses image-frequency complexity and Gaussian density to choose spatial growth/pruning. The paper has a reverse-CDC ablation. Its pseudocode samples up to `rho_d*N` growth and `rho_p*N` prune candidates at each refinement; the official code implements these fractions with candidate-availability caps. The reverse condition changes final count, so the reported reverse comparison does not hold the full population trajectory fixed. | Directly anticipates the general claim that spatial cue alignment can change allocation and image quality. It also has event-level nominal operation budgets. Our claim cannot be “guidance alignment matters at equal Gaussian count.” A remaining distinction is a fixed histogram-preserving spatial displacement and a same-state intervention with exactly matched *realized typed operations* and held-out outcomes. |
| **CAFe-GS**, HAL v1; official source commit `89b63b9297b007415222d17343c1c8c627bed396` | Error-based allocation is modulated by a frequency-gap map; reports cue on/off, threshold curves, and quality at matched final counts on Mip-NeRF360, Tanks&Temples and Deep Blending. Code implements the frequency option and candidate operations. | Attention×error cue and a displaced map differ. However, using a guidance-off comparison, the same dataset family, or a final-count comparison is not novel by itself. Paper/code review did not find an exact eventwise typed-count same-state intervention. |
| **Perceptual-GS**, arXiv v2 (20 June 2025); official source commit `67ad193d3caca9ea2e981e101187be73db0ff59c` | Learned perceptual sensitivity guides Gaussian refinement, with joint objective and depth/clone components. | Perceptual spatial cue guidance and robustness are already studied. Do not claim the first perceptual/attention-guided densifier. The narrow candidate isolates cue alignment and parent selection from its broader pipeline. |
| **AttentionGS**, arXiv paper (30 June 2025) | Structural attention and opacity-weighted gradients guide reconstruction and densification, especially under random initialization. | Attention-guided density control is prior art. The cue definition, initialization and causal question differ. |
| **Efficient Confidence-Aware Densification for 3DGS**, arXiv v1 (9 October 2026) | In a fixed-budget MCMC framework, it changes where new primitives go and which primitives are relocated away. Ablations test relocation and sampling distributions; it reports novel-view quality across 24 scenes. | Strong recent overlap with “placement, not count, affects quality.” The proposed same-state typed-parent intervention must contribute a mechanism explanation beyond another fixed-budget placement comparison. This is an arXiv preprint in the reviewed version; no peer-reviewed venue or public official code was verified in this audit. |
| **Smart Target Point Control**, arXiv v1 (15 May 2026) | Adjusts gradient and opacity-culling thresholds to track a target population trajectory while retaining the original densify/prune schedule. It compares against hard cutoff for capacity-matched evaluation. | Population trajectories and capacity-confounded comparisons are already explicit topics. It does not prescribe parent identities or test cue alignment. The novelty cannot be “we control the count over time.” No official code was found in the paper page or targeted search. |
| **SplatQ**, arXiv v1 | Compares same-field equal-quota selection for post-training pruning, with repeated fixed-budget pruning and fine-tuning. | Same-state quota selection is not new as a broad concept. The proposed intervention concerns online growth/prune events during training and tests held-out effects. |
| **CoR-GS**, arXiv v2 and official commit `1db13a4da6ef6dd61da674d87d76cc342572badf` | Relates densification stochasticity and field disagreement to reconstruction error, then uses co-pruning and pseudo-view co-regularization. | Variability, disagreement, and their relationship to quality are not new. The proposed claim must explain a distinct intervention, not repackage repeat sensitivity. |
| **Revising Densification**, ECCV 2024; **AbsGS**, official commit `87d7a5aac21c0b237a6af9e715e3a0c7df4902d3` | Error-based parent selection, loss/statistic coupling, growth controls, and gradient aggregation failure modes. | These are required alternative explanations and controls, not novelty claims. |

The CDC checkout and its key file hashes are in `SOURCE_PINS_V2.json`; the other
official checkout revisions and key hashes remain in `SOURCE_PINS.json`. The
published-paper records are linked below. Key CPU source review was limited to
allocation methods; environments were not built and comparator runs were not
attempted.

## Exact control search

Targeted searches covered shifted, shuffled, inverted and random guidance maps;
same-state forks; matched final counts; fixed-budget growth; and parent identity.
The reviewed close papers did not show the complete planned combination:

1. the same map values displaced after the final image transforms;
2. the same parent state and continuous photometric optimization;
3. exactly equal realized clone, split and prune counts at each event;
4. aligned, shifted, gradient and uniform-random parent arms; and
5. short-horizon held-out mean/tail endpoints, connected to full-run contrasts.

This is a bounded-search result, not proof of absence elsewhere. CDC-GS samples
nominally fixed fractions but caps selection by available candidates and has
additional gradient and opacity rules. Its paper's Reverse-CDC result changes
the final count. The new confidence-aware preprint works at fixed population
budgets but uses MCMC relocation, not this common-state typed clone/split/prune
fork. These differences leave room for the proposed test, but do not alone make
it a conference-level contribution.

## Novelty decision

- **Do not use:** “we show guidance improves reconstruction,” “allocation
  alignment matters beyond count,” “we control the count,” “attention is useful,”
  “densification is stochastic,” or “placement matters at fixed capacity” as the
  central novelty claim.
- **Still testable:** a controlled finding about this specific cue's spatial
  alignment and parent identities, under exact typed-count interventions, that
  predicts or changes held-out tails/repeat risk and survives independent
  scenes and a second implementation.
- **Publication outlook:** the narrow question could support a publication if
  the effects are clear, independently confirmed, and yield a practical
  diagnostic or boundary. At present it is not established that this work would
  be novel or strong enough for a main conference. A small, underpowered null or
  an intervention that only reproduces known fixed-budget placement results
  would not meet the goal.
- **Gate:** novelty remains `NOT_CLEARED_PENDING_MASTER_REVIEW`. Continue the
  remaining U1 feasibility checks without submitting runs. If the later source
  and control audit cannot preserve this narrow distinction, revise the study
  design before any scientific job; do not treat unused GPU hours as a reason to
  proceed.

## Primary sources

- [CDC-GS paper, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/b91cc0a242e6518ee731f74e82b2eebd-Paper-Conference.pdf); [official code](https://github.com/ZhemengDong/CDC-GS).
- [CAFe-GS paper, HAL](https://hal.science/hal-05583323/document); [official code](https://github.com/InterDigitalInc/CAFe-GS).
- [Perceptual-GS, arXiv v2](https://arxiv.org/abs/2506.12400v2); [official code](https://github.com/eezkni/Perceptual-GS).
- [AttentionGS, arXiv](https://arxiv.org/abs/2506.23611).
- [Efficient Confidence-Aware Densification, arXiv v1](https://arxiv.org/abs/2610.13541).
- [Smart Target Point Control, arXiv v1](https://arxiv.org/abs/2605.16158v1).
- [SplatQ, arXiv v1](https://arxiv.org/html/2610.13503v1).
- [CoR-GS, arXiv v2](https://arxiv.org/abs/2405.12110v2); [official code](https://github.com/jiaw-z/CoR-GS).
- [Revising Densification, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08041.pdf).
