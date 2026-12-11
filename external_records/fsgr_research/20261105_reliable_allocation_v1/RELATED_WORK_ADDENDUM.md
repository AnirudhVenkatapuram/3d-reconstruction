# Additional primary-source collision check

5 November 2026; analysis while R2 repeats run. No change to frozen experiments.

[Unified Loss-Aware Density Control for 3D Gaussian Splatting](https://arxiv.org/abs/2611.02044),
Kim/Chung/Heo, arXiv first submitted1November2026, revised3November; author metadata
lists NeurIPS2026 acceptance. The abstract and v1 full text describe Taylor-based
per-primitive estimates for split, clone and selective opacity decay. Splitting
uses joint position/scale curvature; cloning and decay estimate objective change.
Thus proposing local objective-benefit scores or replacing blanket opacity resets
alone would have close current prior art. Version-specific equations must be
checked against v2 before any actual implementation comparison.

[AD-GS: Alternating Densification for Sparse-Input 3D Gaussian Splatting](https://doi.org/10.1145/3757377.3763993),
SIGGRAPH Asia2025. The publisher's abstract/sections describe alternating aggressive
growth and pruning/geometry regularization, with paired pseudo-view consistency
and depth smoothness. Stochastic splitting and ensuing floater chains are already
discussed there. An instability narrative alone is insufficient differentiation.

Inference for R3 review: our exact full-state/topology replay provides a diagnostic
that can help distinguish explanations. It does not automatically create a novel
remedy. The next design must identify an experimentally supported gap beyond
variance smoothing, view support, frequency cues and local loss-benefit heuristics.
No comparison or performance superiority over these papers is established here.
