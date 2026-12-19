# Research audit of the FSGR architecture figure

Checked 28 October 2026. This is an architecture and experimental-design audit,
not a positive reconstruction result. The figure inspected is
[`fsgr/FSGR_architecture.png`](../FSGR_architecture.png); the larger rendering is
[`fsgr/assets/fsgr_architecture.png`](../assets/fsgr_architecture.png). The exact
lowercase, hyphenated filename supplied in the request was not present. Both
available images depict the same three-column design.

The revised, code-native [attention architecture SVG](fsgr_attention_architecture_20261028.svg)
separates the phase-1 attention/error experiment from the dashed, separately
tested feature-loss follow-up. It is an experimental design diagram, not an
illustration of guaranteed output improvement.

The design is a scientifically reasonable **combination of research-inspired
hypotheses**, but it is not a fully specified algorithm and its complete
combination is not validated by the cited literature. A small, explicit
instantiation is appropriate. Adding arbitrary trainable transformer/fusion
layers merely to match the drawing would make the first test harder to
interpret.

## Correction to the original idea: VGGT is not VGG plus a transformer

**VGGT means Visual Geometry Grounded Transformer.** It is not a
VGG16/VGG19 convolutional feature extractor combined with a transformer. The
inspected pretrained VGGT uses a DINOv2 vision-transformer image encoder and
alternating frame/global transformer blocks. Its name does not establish the
proposed division “VGG preserves local texture, transformer provides global
structure.” [VGGT paper](https://arxiv.org/abs/2503.11651),
[official encoder/aggregator configuration](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py),
[DINOv2](https://arxiv.org/abs/2304.07193).

VGG16/19 are a separate family of deep convolutional networks. Adding an actual
VGG perceptual branch would be a distinct, named experimental component—not
something already supplied by VGGT. The original VGG results concern visual
recognition and transferable representations, not a guarantee that this new
combination preserves reconstruction texture. [Very Deep Convolutional Networks
for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556).

Several intermediate VGGT feature tensors can still be compared, but they are
multiple **layers**, normally at one patch resolution, rather than an automatic
multiscale CNN pyramid. Geometry-trained features may be useful while being
insensitive to some high-frequency appearance differences. Whether their loss
restores lettering, brick texture or foliage is therefore an empirical question;
it does not follow from the model name or its geometry performance. A
multi-intermediate-feature objective needs matched preprocessing and declared
per-layer normalization/weights and should be ablated independently.

**LPIPS is itself a deep-feature perceptual distance, not a pixel-level loss.**
Its use of intermediate visual representations means that “we compare feature
maps rather than pixels” is not, by itself, a distinction from existing
perceptual losses. A VGGT-specific contribution would need evidence for the
chosen representations or geometry/attention interaction beyond established
feature matching. [Zhang et al., The Unreasonable Effectiveness of Deep Features
as a Perceptual Metric, CVPR 2018](https://arxiv.org/abs/1801.03924).

Feature consistency also does not force correct semantic shape or physical
geometry. An image-feature loss can change opacity, color or view-dependent
appearance while leaving incorrect geometry; a lower image distance is not a
surface-accuracy measurement. Likewise, high attention is not proven to mean
high information, an edge, or a region needing more primitives. Those links are
the hypotheses under test. The experiment uses a fixed30,000-update endpoint,
not an unbounded “train until all features are fully resolved” stopping rule.

The original idea's **high-information × high-reconstruction-error** proposal is
more specific than applying a static saliency map everywhere. A static
reference-only attention map does not test that interaction. The revised study
should explicitly separate error-only, attention-only and attention-times-error
guidance before attributing an effect to the conjunction. No existing result
justifies saying that the proposed architecture “solves” blur or sparse views.

## What the figure gets right, and what needs qualification

| Figure element | Research grounding | Required qualification or change |
|---|---|---|
| Frozen VGGT feature guide | VGGT uses a visual encoder and alternating within-frame and joint cross-frame transformer attention; its features are useful for downstream geometry and synthesis tasks. | Call the actual checkpoint a **frozen VGGT encoder/aggregator**, rather than an unspecified new “VGGT-Hybrid” backbone. Its downstream success does not validate the proposed loss or weighting. [VGGT, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.html). |
| Early “structural” and late “semantic” features | Different layers can provide different visual representations. | In the present implementation these are selected layer outputs, not separately trained or validated structure/semantics heads. Rename **early-layer** and **late-layer** features until those interpretations are tested. |
| “Multi-scale” stack | Multiple resolutions can be useful, but taking several transformer layers alone does not change image or patch resolution. | Rename **multi-layer features at one patch resolution**, or explicitly add and ablate an image/feature pyramid. Keep the first attention experiment at one declared resolution. |
| Global attention maps | DINO shows that some self-attention maps reveal object structure; VGGT contains genuine global attention modules. | Explicitly define queries, keys, layers, head reduction and image context. DINO's class-token evidence does not establish that a VGGT camera token measures reconstruction importance. [DINO, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.pdf). |
| Saliency maps | A spatial importance hypothesis can be tested. | The existing map is normalized patch-feature magnitude. It is not extracted attention, calibrated confidence, or measured human saliency. High-norm features need not correspond to useful detail. [Vision Transformers Need Registers, ICLR 2024](https://openreview.net/pdf?id=2dnO3LLiJ1). |
| Feature-steered adaptive density control | Allocation rules materially affect Gaussian reconstruction, and perceptual allocation has established prior art. | Keep native gradient handling intact; isolate the map from a global growth-rate change and report capacity. Generic learned/perceptual allocation is not sufficient novelty. [AbsGS](https://arxiv.org/abs/2404.10484), [Revising Densification, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08041.pdf), [Perceptual-GS, ICML 2025](https://arxiv.org/abs/2506.12400). |
| Image loss plus VGGT feature loss | Combining image fidelity and perceptual objectives is plausible. | A VGGT geometry-trained embedding is not automatically an appearance metric. Specify token normalization, matched render/reference preprocessing, selected layers, weight and schedule. Test it separately from attention. |
| Feature-alignment feedback | A differentiable frozen feature loss can send gradients back to the rendered RGB and Gaussian scene. | Show a **frozen** guide and a **detached** cached weighting map explicitly. A cached reference map is not an iterative render-conditioned attention update. |
| Improved final-view grid | It illustrates the intended outcome. | Treat it as a conceptual aspiration, not evidence. Replace result illustrations in a paper with genuine scored renderings and retained failures. Correct the “Gansification” typo. |

The strongest current reason to test actual attention is the implementation gap:
the original training path uses `guide.saliency` and feature tokens, while the
cached `attention` field is a layer-average activation-magnitude proxy and is not
used by reconstruction. A negative result from that path does not evaluate a
genuine attention-guided method.

## Closest work and the remaining distinction

These primary sources were checked28 October2026. No claim that attention,
feature matching, perceptual densification or residual-guided allocation is new
in isolation is justified.

- [Sparse View Distractor-Free Gaussian Splatting](https://arxiv.org/html/2603.01603v1)
  (submitted2 March2026), SectionIV-B, already uses VGGT for cross-view entity
  matching. It uses masked patch queries, cross-view feature affinity and layer
  aggregation to find correspondences, followed by geometric validation for
  static-mask construction. Its attention-related matching and distractor-mask
  objective differ from the proposed camera-query softmax map used to modify
  Gaussian allocation. This is relevant prior art, not evidence that our map or
  recreation objective will improve. The desired reproduction of observed
  people also differs from automatically removing transient objects.
- [Perceptual Quality Densification for Gaussian Splatting](https://anguilla.dbs.ifi.lmu.de/publications/gkg%2B26/)
  is listed by its institution for GCPR2026 with publication status “To be
  published.” Its available abstract describes learned2D artifact-aware quality
  maps, multi-view aggregation into Gaussian scores, and guided densification.
  Only that institutional abstract was inspected here; no claim of complete
  method reproduction follows. It overlaps the broad perception-to-allocation
  idea and must be acknowledged even before a full paper is available.
- [Improving Gaussian Splatting with Localized Points Management, CVPR2025](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_Improving_Gaussian_Splatting_with_Localized_Points_Management_CVPR_2025_paper.html)
  identifies error-contributing3D zones using rendering errors and multi-view
  constraints, allocates points there, and resets opacity in front of affected
  regions. Thus, error-aware point management is also established prior art.
  Our simple attention-times-RGB-residual priority is not a reproduction of its
  geometry-aware zone identification or opacity intervention.

A defensible contribution would have to come from the precisely defined
attention/error interaction, reproducible controls, and a confirmed boundary of
benefit—not simply combining familiar blocks or changing the scene type.

## A precise first definition of genuine global attention

For one frozen VGGT global block, let `Q` and `K` be the actual per-head query and
key vectors **after the block's Q/K normalization and positional rotation**. In
evaluation mode its attention probabilities are:

```text
A[h,q,k] = softmax over every key k of (Q[h,q] · K[h,k] / sqrt(head_dim))
```

Use the last declared global block initially. Select the camera-token query row
from every image in a fixed multi-image context. Average these rows over source
camera queries and heads, then read the patch-key positions belonging to the
target image and reshape them to its patch grid. Name the result
**camera-query-to-patch global attention**, rather than generic “saliency.” This
is a simple, computationally tractable hypothesis; the particular row and layer
choice is not a published optimum for Gaussian reconstruction.

Keep camera and register queries separate in the first experiment. Registers
have a different learned role, so including them by default adds an unexplained
change. Do not remove special-token keys before softmax: that changes the
distribution. Store each target's original patch mass, special-token mass and
normalization metadata before creating any display/weighting map. A per-image
normalized heatmap no longer preserves cross-image attention probability mass.

The local attention implementation follows
`qkv → q_norm/k_norm → RoPE → scaled_dot_product_attention`. The global block sees
`S × P` tokens jointly. `patch_start_idx` is 5 for the inspected checkpoint: one
camera token, four register tokens, then patch tokens. The first frame uses
distinct learned camera/register embeddings from the remaining frames. Freeze
context order and record source query identities. Averaging all context camera
queries avoids arbitrarily selecting only the first frame's row, but does not
prove order invariance. The official implementation documents the architecture;
the exact local source hashes must accompany runs. [Official VGGT attention
implementation](https://github.com/facebookresearch/vggt/blob/main/vggt/layers/attention.py),
[official aggregator](https://github.com/facebookresearch/vggt/blob/main/vggt/models/aggregator.py).

### Alternative definitions belong in later ablations

The mean incoming attention from all patch queries to each patch key is a
different valid summary. It avoids treating the camera query as a universal
importance token, but can give diffuse maps and adds quadratic work if explicitly
recomputed. Selected/query-chunked exact probabilities can bound memory; sampled
query averages must be labeled sampled, not full incoming attention.

Attention rollout attempts to account for information mixing across layers; it
is not the same as averaging raw attention maps. Correct rollout for alternating
frame/global blocks must include residual paths and correct within-/cross-frame
token indexing. Start with the simpler declared last-block measurement, then
ablate a carefully validated rollout if warranted. [Quantifying Attention Flow
in Transformers, ACL 2020](https://aclanthology.org/2020.acl-main.385/).

Attention weights measure an internal routing distribution, not the marginal
value of spending another Gaussian on a pixel. Evidence about their explanatory
limitations in NLP is a reason to test that connection, not evidence that VGGT
attention cannot work. [Attention is not Explanation, NAACL 2019](https://aclanthology.org/N19-1357/).

The new local cache diagnostics are also a reason for caution: within-target
patch attention has high normalized entropy (approximately0.9928–0.9974 across
the100 t02 maps). A colorful percentile heatmap can therefore exaggerate a
small raw difference. These are dataset-specific map diagnostics, not a paper
result or evidence that the maps identify edges, semantics or reconstruction
error. Raw diagnostics are retained in
[`DIAGNOSTICS.json`](/scratch/qzf7nj/wriva/fsgr_research/20261028_t02_global_attention_cache_v1/DIAGNOSTICS.json).

## Minimal changes to make the schematic experimentally coherent

1. Label existing VGGT blocks accurately, keep them frozen, and declare the
   context size, selected layer and patch resolution. Avoid a new trainable
   backbone or fusion module in the first study.
2. Make the two guides explicit: `S` = activation-magnitude map and `A` = actual
   camera-query global-attention map. Preserve raw arrays and normalization
   provenance for both. If their mixture is tested later, use a declared fixed
   blend such as `w*S + (1-w)*A` before proposing a learned fusion.
3. Draw separate switches for loss weighting, growth steering and feature loss.
   The attention-only first comparison should leave feature loss disabled; the
   previous beta0.1 resource failures would otherwise obscure the map test.
   Add an explicit rendered-RGB residual input if claiming the original
   attention-times-reconstruction-error mechanism.
4. Retain native L1+SSIM photometry and native gradient/density bookkeeping in
   the reference. Add bounded, mean-normalized weighting or an explicitly
   controlled density threshold modification. Do not silently change native
   loss scale, opacity rules, population limits, cameras or initialization.
5. Replace the guaranteed-looking output column with an evaluation stage:
   recorded RGB metrics, per-view failures, population, time and human review.

The fixed-alpha/beta formula in the figure omits these choices. They are
necessary algorithm definitions, not merely implementation details.

### Make the attention–error interaction explicit

A simple prospective definition is:

```text
E(x) = mean over RGB channels of abs(render(x) - reference(x))
R(x) = E(x) / (E(x) + tau)
P(x) = stop_gradient(A(x) * R(x))
```

Here `A` is the declared attention-derived importance map and `tau` is fixed
before scoring. The bounded residual term is an engineering choice, not a
published optimal threshold. It suppresses extra allocation to an already
well-reconstructed region even if that region receives high attention. Detach
the map when using it as a weighting/allocation signal, and update it only from
the actual rendered training view with a matching reference. Keep its pixel
coordinates and resize policy consistent with the rasterizer and guide map.

The necessary controls are `P=R` (error only), `P=A` (attention only), and `P=A*R`
(the interaction). If the product helps but error-only is equally good or
better, the evidence favors residual allocation rather than the VGGT attention
component. These variants need matching schedules, bounded normalization and
reported map strength/primitive counts; the product may otherwise merely weaken
all guidance. A constant map matched to the active map's mean and a shuffled
attention map help test spatial placement. Those controls do not guarantee
equal final capacity or equal optimizer trajectories.

The concrete phase-1 implementation uses a different, now declared placement
rule: pool aligned channel-mean absolute RGB error to a37×37 coarse grid, form
tie-aware ranks of attention and error, multiply them, then rank the product.
The entire priority is detached, and exactly zero-error coarse patches are
suppressed. This matches the revised SVG's
`rank(rank(A) * rank(E))`; the bounded `E/(E+tau)` formula above remains an
alternative prospective definition, not a claim about the current runner.
Ranking tests relative placement and is not calibrated confidence. Native
L1+SSIM is retained and the feature coefficient is zero during map isolation.
The teacher uses four observed images per context with the target first, with
official padding inverted when placing the guide on the image.

## First t02 experiment and ablation logic

The authorized task is **observed-view recreation**: all 100 canonical t02
images, including the five validation-designated and ten reporting-designated
views, are student training inputs. The teacher may also see them. This is
intentional and must be recorded as overlap, not described as unseen-view
generalization. Keep WRIVA cameras fixed and the existing scored image identities
and pixels unchanged.

The first phase should preserve the existing shared random 50,000-Gaussian
initialization so the attention intervention can be compared fairly with native
Splatfacto. This is a declared departure from the idea's SfM/coarse-geometry
initialization option. Original 3DGS itself starts from calibrated sparse points;
that motivates an additional initialization control, not silently changing only
FSGR's starting conditions. A later random-versus-SfM/coarse-geometry factorial
comparison should give both native and FSGR the same initialization in each
cell. [Original 3D Gaussian Splatting](https://arxiv.org/abs/2308.04079).

Training on all100 observed images cannot demonstrate sparse-view robustness or
missing-view generalization. Those require a separate reduced-context or
held-out protocol. Any improvement in this phase must be described as observed-
view reconstruction under the declared100-image setting.

Use the same frozen **multi-image** contexts to extract activation and attention
maps. At least two images are required to test a cross-frame map. A global block
fed one image still performs spatial attention, but does not test cross-view
reasoning. Comparing an eight-image attention guide with a single-image
activation guide confounds context with map type. A bounded deterministic context
for each target is compatible with training on the complete100-image dataset;
state clearly that the teacher is not processing all100 simultaneously.

Start with native and guidance-disabled controls, then isolate:

| Comparison | Question isolated |
|---|---|
| Attention-only growth versus context-matched activation-only growth | Does genuine attention improve allocation over the old proxy? |
| Attention-only L1 versus native/disabled | Does attention help when it changes the image objective rather than allocation? |
| Error-only growth versus attention-only growth versus attention × error growth | Does attention add value beyond the current reconstruction residual, and does the proposed conjunction help? |
| Attention-guided growth versus a constant-map growth control | Is the benefit spatial placement rather than globally easier growth? |
| Attention map versus a fixed spatial permutation with the same values | Does map placement matter beyond its histogram and scale? |
| Attention-L1 plus attention-growth versus each single branch | Do the two mechanisms complement or interfere? |
| A declared stable feature objective plus the best predeclared attention arm | Does feature matching add value after map effects are isolated? |

For a placement test, tie-aware percentile maps can match the distribution
between attention and activation controls. This intentionally tests ranking, not
confidence; it can amplify tiny raw differences, so report raw range/entropy and
keep near-constant maps identifiable. A constant map with matching mean is
especially important for density control: even a spatially uniform positive map
can lower every growth threshold, whereas mean-normalized L1 remains unchanged.

Use matched update counts, hardware and initial tensors; compare from a shared
pre-guidance state where appropriate. Include a second identical zero-guidance
branch because earlier native/native runs diverged numerically. A shared seed is
not enough to guarantee the same optimizer trajectory. Retain failed or resource-
stopped arms rather than clipping away inconvenient outcomes.

Choose map strengths and any feature coefficient using the designated validation
analysis, not by repeatedly optimizing reporting scores. Report DreamSim as
primary, plus PSNR/SSIM/LPIPS, all view deltas, Gaussian counts and compute. Show
the same scene views in qualitative comparisons. All100 reconstruction images
can be audited for training fidelity, but neither100 correlated views nor five
validation views count as independent scene replications.

“Significantly improves” needs independent training repetitions and uncertainty
analysis; a lower single-run mean or a screening-gate pass is not statistical
significance. Three seeds on one capture are useful diagnostic evidence, not broad
scene generalization. A publishable claim would next need confirmation beyond
the selected t02 run and a direct distinction from existing perceptual allocation
work. An attention-only success would support that precisely defined component,
not automatically validate the entire drawing.
