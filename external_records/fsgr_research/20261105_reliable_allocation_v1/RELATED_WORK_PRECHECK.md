# Preliminary novelty check during R2 queue/startup

Date: 5 November 2026. Status: evidence for design review, not R3 authorization.
The R2 gate remains unchanged. No remedy has been selected or trained.

- [Variance and Displacement Consistency Aware Densification for Gaussian Splatting](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1),
  Bender/Bisht/Kolb, VMV 2026, DOI10.2312/vmv.20261016. Publisher-indexed
  abstract describes smoothed gradient magnitude, online temporal variance and
  net-displacement/path-length consistency for clone/split selection. It reports
  roughly20% fewer splats at comparable quality. Direct publisher fetch returned403;
  details are abstract-level, not a verified full-equation comparison. Thus a generic
  variance-aware threshold or smoothing remedy is already close prior art.
- [Improving 3D Gaussian splatting with reliability-guided densification and hierarchical semantic supervision](https://www.sciencedirect.com/science/article/abs/pii/S1047320326002737),
  Pang et al., JVCIR121,104978,2026, DOI10.1016/j.jvcir.2026.104978.
  Publisher-indexed abstract describes support-weighted growth, scale anchors and
  hierarchical semantic supervision. Direct full fetch returned403. This is an
  explicit collision for reliability-guided/semantic-feature framing; the phrase
  itself cannot constitute novelty. Publication-month/index dates differ, so no
  precise online publication date is asserted here.
- [Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification](https://arxiv.org/abs/2604.28016),
  Lyu et al., arXiv30April2026, SIGGRAPH2026 listed. Primary abstract compares
  projected extent to local frequency, uses axis-specific splits and aggregates
  observations across views. Generic multiview consistency is insufficient novelty.
- [Reframing Gaussian Splatting Densification with Complexity-Density Consistency of Primitives](https://proceedings.nips.cc/paper_files/paper/2025/hash/b91cc0a242e6518ee731f74e82b2eebd-Abstract-Conference.html),
  Dong et al., NeurIPS2025 main track. Official abstract uses wavelet-derived image
  complexity and inverse-neighbor-distance density to allocate/prune primitives.
  Merely reallocating more points to textured image regions is already established.

Inference: if R2 passes, the remaining possible contribution needs a concrete,
different intervention grounded in the measured decision-path mechanism, plus
verification against full methods/official code where available. A positive replay
diagnostic alone neither establishes novelty nor a deployable reconstruction gain.
If no defensible distinct rule survives R3 design review, record a design no-go;
do not launch the30-fit pilot just because its budget exists.
