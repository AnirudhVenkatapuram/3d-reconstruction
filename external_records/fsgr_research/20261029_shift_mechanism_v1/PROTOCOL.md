# Isolating the shifted-attention result

Exploratory diagnostic declared after all36 dropout/consistency fits completed.
The shifted attention×error+dropout arm beats aligned in all3 seeds; the aggregate
gain concentrates at validation055. Current raw attention has a broad row pattern.
These observations do not yet identify a training mechanism or semantic importance.

1. Inspect all85 training RGB images with the exact aligned/shifted cached maps,
   their difference and a GT-derived luminance-edge proxy. Reproduce the stored
   shifts and verify the histogram; report every image, not just favorable maps.
   Camera-center proximity determines six training neighbors for each of all5
   validation views; report orientation differences too. No teacher attention is
   extracted from held-out targets. Overlaying a training map on055 would be false.
2. Score both originals and fixed spatial/frequency hybrids for all15 existing
   seed/view pairs. Swap each4×4 tile, the existing fixed structural rectangle,
   and its complement in both directions. Also exchange low/high-frequency
   components with Gaussian sigma4/12 native pixels. A hybrid is a diagnostic
   pixel array, not a rendered reconstruction or a proposed prediction method.
   DreamSim is nonlinear; tile gains are not additive. Frequency recombination
   clips to[0,255] and records clipping. Fixed choices precede these new scores.
3. Replay all85 training cameras through both final fields for all3 seeds. Use
   the same cached maps and same-image errors to compute aligned/shifted priority
   counterfactuals **within a fixed field**, isolating map placement from a changed
   error image. Rendered validation RGB must first reproduce the saved endpoint.
   Replay priority uses the final checkpoint, a fixed common background and a
   deterministic dropout mask. It is not a recovered historical priority map.
   Record this distinction in every interpretation.

Compare edge/texture recovery with removal of broad veils and low-frequency
appearance changes. Edge magnitude does not measure semantic importance and can
respond to plants, people, artifacts or noise. Existing fixed crops are AI-defined
and exploratory. The full other4 views remain controls; reporting10 RGB stay
unscored and outside teacher/student training. Do not train on validation pixels.

All added image metrics use the same DreamSim0.2.1/open_clip_vitb32 weights and
preprocessing as original endpoints, with hashes verified. GPU diagnostics use
A6000/ml_at_uva. Preserve old sources/results; no method is promoted from these
post-hoc diagnostics. A new training intervention is needed before attributing a
whole-run effect causally to a particular image region or attention component.
