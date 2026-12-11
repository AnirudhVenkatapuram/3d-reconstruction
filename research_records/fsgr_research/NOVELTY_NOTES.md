# Novelty assessment, updated 2026-10-19

Post-training enhancement of a Gaussian scene is established prior work. It is incorrect to claim the broad strategy is new. Exact parameter-subset novelty is not established by the current search, and freezing native attributes is not by itself a new architecture.

Primary sources checked:

- [3DGS-Enhancer, NeurIPS 2024](https://arxiv.org/abs/2410.16266): enhanced views fine-tune an initial 3DGS model. Direct prior art for improving an already trained scene, although the mechanism uses video diffusion.
- [2DGS-R](https://arxiv.org/abs/2510.16837): hierarchical refinement, in-place cloning, then fine-tuning with opacity frozen. Staged refinement and attribute freezing are established ideas; its 2DGS mechanism differs from this experiment.
- [Seeing What Matters](https://arxiv.org/abs/2606.11782): a lightweight content/view-dependent 2D perceptual synthesis wrapper for existing 3DGS representations. Direct prior art for perceptual post-enhancement, with a different rendering intervention.
- [Drop-In Perceptual Optimization for 3DGS](https://arxiv.org/abs/2603.23297): perceptual objectives across Gaussian representations. Improving a perceptual metric through another objective is not sufficient differentiation.
- [SHAC-PCA/SHAC-LST](https://zhuzhiwei99.github.io/projects/2026_LowRankSH/Low-Rank_Approximation_for_Efficient_Compression_of_Gaussian_Splatting_Spherical_Harmonics.pdf): low-dimensional SH coefficient representations. Generic low-rank appearance is already covered.
- [PerceptualGS](https://arxiv.org/abs/2506.12400), [TileGS](https://ojs.aaai.org/index.php/AAAI/article/view/37997), [TextureGS](https://arxiv.org/abs/2403.10050), [Content-Aware Texturing](https://repo-sam.inria.fr/nerphys/gs-texturing/), [HarmoGS](https://arxiv.org/abs/2605.13073), and [OP2GS](https://arxiv.org/abs/2605.20044) also constrain broad claims about importance, textures, gradient harmonization, and separate opacities. Earlier notes should not be interpreted as an exhaustive review of these papers.

The current candidate is a native seven-variable capacity control: DC color3, opacity1, log-scale3, with centers, rotations and angular SH fixed. It preserves original Adam moments and rates. It is not yet a new correction-head architecture. Discovery validation is0.0614743 against the strongest native reference0.0616927, only~0.35% better on one scene/seed, with82.8% of baseline improvement concentrated in one view.

Next evidence is frozen in [the replication protocol](20261019_diffuse_replication/PLAN.md): three continuation-order seeds on each of two existing trained scenes, matched full-native59 and position-fixed56 controls. All original overlaps remain intentional. Candidate/settings are fixed; validation determines decisions and test is reporting only. No threshold relaxation or test-based selection.

A positive replication could justify engineering a distinct, state-preserving efficient head, with render/Jacobian/export equivalence and a fair optimized-native-subset baseline on matched hardware. It would still require a narrower novelty review. No new-architecture, speedup, semantic-interpretability, or full-scene-compression claim is currently established. Keep failed feature-guided and shared-field experiments visible.
