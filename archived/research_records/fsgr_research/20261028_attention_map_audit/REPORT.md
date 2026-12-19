# Independent all-100 t02 global-attention guide audit

This audit examines guide maps and extraction integrity, not the trained reconstruction or geometric accuracy. All 100 t02 images are observed training inputs by design; the four-view teacher contexts include designated scoring views.

## What was verified

- All 100 raw NPZ hashes, every stored cache/index hash and provenance hash, and all 100 canonical input-image hashes match their frozen manifests.
- Each target is first in a deterministic context of four distinct training views. The map uses the final global block (23), four camera-token queries and 16 heads; keys include every patch and special token.
- All maps are finite, nonconstant and in range. Cyclic-shift negative controls are exact shifts of the stored attention map and preserve its full fp16 histogram for every image.
- The recorded real-GPU parity check reports exact native aggregator outputs at layers 0 and 23, unchanged RNG and a frozen teacher. This audit independently reproduces the map coordinate transforms; it does not rerun the pretrained GPU model.
- All 100 coordinate records match official pad geometry. The six fixed preview inputs reproduce the official frozen loader pixel-for-pixel. Original PNG references in this package are exact copies.

## Raw probabilities are diffuse but not constant

Across 100 raw 37×37 target grids, normalized entropy is 0.992777–0.997428 (1 denotes uniform). The median coefficient of variation is 0.2653; the median largest weight is 1.851× the mean. The top 10% of patches receive a median 15.62% of target patch mass, versus about10% for a uniform distribution.

This is measurable spatial contrast rather than machine-epsilon variation. It is also a broad, weakly concentrated distribution. Percentile normalization turns these differences into a full rank range, so a vivid rank heatmap must not be mistaken for strong raw confidence. The raw-density previews use a fixed0–3× valid-region mean scale, without percentile contrast enhancement.

After removing padding, the interpolated density has a median effective-support fraction of 97.07% (entropy perplexity divided by valid pixel count). This calculation describes the map distribution; it is not a fraction of correctly reconstructed surfaces.

## Cross-view key positions carry actual attention probability

A median 75.084% of selected camera-query probability goes to keys in other views; 74.113% goes specifically to other-view patch keys. The mean total special-token mass is 1.294%. The largest source-view row-sum error is 1.2e-07.

Uniform attention over the joint context already assigns75% of its mass to other-view keys. With1369 patch and5 special tokens per view, its other-view patch-key baseline is75%×1369/1374 =74.727%. Thus the observed approximately75% cross-view mass confirms probability on the joint global module’s cross-view positions; it does not demonstrate learned correspondence, useful geometric reasoning, or useful densification. Attention probability alone also omits the contribution and possible cancellation of value vectors. Camera-token query reduction measures destination-key attention, not depth confidence.

## Attention and activation magnitude differ

Spearman correlation between attention and same-pass feature magnitude on raw37×37 grids has median -0.1252, range -0.6085 to 0.3626. On the aligned stored rank maps, median correlation is -0.2620, range -0.7653 to 0.3666.

The two maps are not interchangeable. Their disagreement does not establish which is a better reconstruction guide. The frozen four-view context and same-pass features control teacher context while changing the signal.

## Shared central-band pattern: a further confound to isolate

Visual inspection of the six fixed previews shows a broad central horizontal high-priority band in attention ranks across different views. The feature-magnitude ranks often emphasize lower foreground regions instead. This shared pattern can reflect model/token-position bias, common building-centered capture composition, or both; these observations do not isolate its cause.

Across all100 images, Pearson correlation between each stored attention percentile map and the mean of the other99 maps has median 0.8884, range 0.5619 to 0.9708. The row-mean spatial profile accounts for a median 84.71% of within-map variance. These are image-coordinate pattern statistics, not cross-view geometry or reconstruction-quality measurements.

A useful future control is the leave-one-out mean attention map multiplied by the current reconstruction error, with the same ranking and zero-error suppression. This preserves the typical spatial prior while removing image-specific attention. The present cyclic-shift control tests placement, but by itself cannot distinguish useful image content from a common center/horizon prior. No cache or active training arm was changed by this audit.

## Coordinate placement and numerical reconstruction

All input images are1008×756. Official pad preprocessing resizes them to518×392 and adds63 white rows above and below. Spatial features live on37×37 patch grids. The extractor first interpolates to518×518, removes exactly those63-row borders, then resizes/ranks the valid region into a518×518 cache in original-image coordinates. The renderer later resamples that cache to its own image dimensions. Cropping the map removes padded guide locations; it does not remove padding’s possible influence on the teacher features.

Independent CPU reconstruction of the rank/cache path gives attention mean absolute error 2.68e-08, maximum stored-value difference 0.000488; corresponding magnitude errors are 3.88e-08 and 0.000488. CPU/GPU bilinear interpolation and subsequent near-tie ordering can differ slightly before fp16 storage; these differences are explicitly retained rather than asserted bit-identical.

## What still needs testing

The guide is a declared camera-query definition, not attention rollout, a dedicated saliency head, a relevance guarantee, or a reconstruction result. We have not measured map stability to context order, anchor choice, image perturbations or query/head/layer alternatives. Constant maps would be a clear problem; these maps are nonconstant, but percentile ranks can still amplify diffuse or uncertain evidence. Actual model quality must be judged by the controlled ADC/attention×current-error ablations, both ordinary controls, repeated seeds and per-view images.

[Interactive preview page](index.html) · [Six-preview panel](six_preview_panel.png) · [All100 statistics](all100_statistics.png) · [Shared spatial template](shared_spatial_template.png) · [Per-image CSV](per_image.csv) · [Machine-readable audit](AUDIT.json)
