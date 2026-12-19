# After placement controls: regularization as a separate mechanism

Update29 October2026: the proposal below has now led to the separately declared
[dropout interaction study](dropout_attention_protocol_20261029.md). Its fixed
configuration is an uncompensated opacity mask, not a reproduction of the full
DropoutGS or DropGaussian algorithms. Quality outcomes are still pending. The
original note remains below as a dated record of the motivation.

Research note, 28 October2026. The six-arm placement/strength follow-up is already
submitted. This note records a possible subsequent branch; it is not a claim
that dropout has been implemented or evaluated in this FSGR cohort.

The current held-out images contain severe foreground shards, veils and melted
structure, including in native Splatfacto. The observed attention benefit could
come from preventing particular obstructions rather than recovering genuinely
correct high-frequency geometry. This is an inference from the images, not an
identified causal failure mode.

## Relevant primary evidence

[DropoutGS](https://arxiv.org/html/2504.09491v1) combines random Gaussian dropout
with edge-guided splitting. Its motivation is the tension between excessive
capacity under sparse observations and detail loss from overly simple models.
This is a close conceptual precedent for combining detail allocation with a
separate generalization mechanism; neither targeted splitting nor that tradeoff
is a new idea by itself. Its experiments do not establish effectiveness in our
85-image outdoor setup.

[DropGaussian, CVPR2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Park_DropGaussian_Structural_Regularization_for_Sparse-view_Gaussian_Splatting_CVPR_2025_paper.pdf)
studies random training-time Gaussian removal as structural regularization.
It motivates exposing otherwise occluded primitives to optimization. It is
evidence for testing a stochastic regularizer, not a guarantee of improvement
or a substitute for checking the exact rendering and compensation rules.

[AD-GS](https://arxiv.org/abs/2509.11003) alternates densification regimes and
combines capacity changes with geometry-related constraints. Its multi-component
design must not be called reproduced by merely stopping growth earlier.

## Possible controlled follow-up

First finish the static-attention replication and the uniform/template/shift
controls. If a guide merits further testing, compare four declared conditions:
guidance disabled, attention alone, regularization alone, and their combination.
Use three training seeds and the same frozen validation-only protocol. Select
one modest dropout rate and fixed schedule before new results; retain zero-rate
controls. Do not add an uncontrolled dropout sweep on the reporting images.

Before submitting such jobs, verify exact native identity at zero rate, keep
evaluation rendering deterministic with all primitives, use a separate recorded
random generator so dropout does not consume camera/split RNG, and verify that
projected primitive indices, visible-count statistics, opacity compensation and
densification gradients remain correctly aligned. Audit the paper's actual
implementation before calling the branch a reproduction. A control with dropout
alone is essential for attributing any gain to attention.

This branch is deferred until the current controls supply evidence. New strengths
or regularizers must be reported as validation-selected experiments, with a
locked configuration tested on additional data before a general benefit claim.
