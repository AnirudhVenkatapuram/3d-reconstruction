# Literature update and the remaining claim

Checked29 October2026. This is a targeted search, not a guarantee that every
similar paper has been found. Positive metrics alone do not establish novelty.

| Primary source inspected | Relevant overlap | Consequence for FSGR |
|---|---|---|
| [DropoutGS, CVPR2025](https://arxiv.org/html/2504.09491v1), method and official code | Gaussian dropout regularization, full/dropout consistency, and a separate detail-allocation mechanism. | Combining dropout and guided growth is established prior art. Attribute any benefit specifically to the tested VGGT signal and its interaction with regularization. |
| [AttentionGS, submitted30 June2025](https://arxiv.org/abs/2506.23611), abstract | Structural/geometric and texture attention for random-initialization reconstruction, with opacity-weighted densification gradients. | Generic attention-guided detail refinement is not a sufficient novelty claim. The abstract does not establish identity with our VGGT camera-query map or loss. |
| [HeroGS, submitted1 March2026, v2 3 March](https://arxiv.org/abs/2603.01099), abstract | Low-level feature-adaptive densification/pruning within a broader hierarchy of image and geometry guidance. | Feature-driven high-frequency refinement already has direct prior work. Its full algorithm has not been reproduced here. |
| [Perceptual Quality Densification for Gaussian Splatting, GCPR2026 institutional listing](https://anguilla.dbs.ifi.lmu.de/publications/gkg%2B26/), abstract | Learned artifact/confidence maps, multi-view Gaussian scoring, and perceptually guided allocation. | The proposed “important regions preserved despite global scores” motivation has close overlap. The listing says to be published; full text/code were not available on that page, so exact algorithm comparisons remain pending. |

The defensible candidate contribution remains a precise, tested mechanism:
**whether training-only, joint-view VGGT attention supplies useful allocation
information beyond current RGB error, shifted-map controls, repeated disabled
baselines and a separately controlled regularizer.** That is a hypothesis; the
completed attention-only/quota/transport results weaken it, and the first
dropout seed does not establish it.

An eventual positive result should be locked and replicated rather than followed
by more t02 tuning. Include other image metrics and retained failed views; do not
claim sharper important regions from lower whole-image DreamSim. The first new
combined seed actually worsens fixed structural-crop DreamSim. Two captures of
one campus do not establish multi-site generality. Independent human/task-based
importance evidence and broader scene confirmation remain separate requirements
for those broader claims.

If the current method does not replicate, the next declared consistency adapter
addresses an explicit objective difference found in the primary implementation.
It is not evidence that the new branch will work, and it is not presented as a
new dropout algorithm. See the
[conditional next-stage protocol](../../fsgr/docs/conditional_dropout_next_steps_20261029.md).
