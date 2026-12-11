# FSGR DreamSim ablation atlas

Created 8 November 2026 for presentation and review. The atlas separates the main FSGR studies into multiple panels rather than placing every arm on one chart.

## Read the charts

- DreamSim is lower-is-better.
- Each panel keeps its source study, capture and training protocol separate. Reconstruction scores and held-out scores are not pooled.
- Small dots show individual run means. Large dots show the mean for the plotted arm. Whiskers show sample standard deviation across runs when multiple runs are available. They are descriptive run spread, not confidence intervals.
- The vertical dashed line marks the panel's native or named zero/reference arm. The yellow band shows ±0.005 DreamSim around that anchor as an engineering tolerance only.
- A score below the reference is an observed improvement in that comparison. It does not establish statistical significance or an independently confirmed causal benefit.
- The early October 19 adapter/capacity tests are separate one-scene frozen-base diagnostics. They are shown in separate panels and are not the same as end-to-end FSGR training.
- No chart calls an observed DreamSim difference statistically significant. “Significant ablation” means a meaningful experimental design change, not a significant metric difference.

## Included evidence

The plotted source rows include the October 19 one-scene appearance, attribute, spatial, footprint and capacity tests; October 27 single-fit discovery screens; October 28 three-seed attention/quota and recreation studies; October 29 attention transport and dropout/consistency studies; October 30 matched-shift and feature/budget results; and all 94 completed AUTH-94 fit rows. AUTH-94 rows retain their capture, protocol, seed/repeat arm and individual fit score.

The file `dreamsim_rows.csv` contains every plotted run-level observation with provenance fields. `dreamsim_summary.csv` reports means and run-level standard deviations. The plotted source evidence is preserved in the original campaign folders; this atlas does not modify their results.

## What each ablation changes

The labels below describe the change from the named reference. “Native” means the standard Splatfacto training/rendering path for that campaign. “Disabled” means the FSGR wrapper is present but its guidance effects are off; it is a separate control because wrapper execution can itself change numerical trajectories. A “zero” arm usually computes the relevant path but applies zero weight, so it can control for computation and code path. Labels are specific to each study; the same short name can mean a different control in another campaign.

### Feature loss and component combinations

- **Native / native repeat:** Ordinary Splatfacto with its RGB photometric objective and native adaptive density control (ADC). The repeat starts from the same declared setup and measures execution sensitivity.
- **Disabled / disabled repeat:** The FSGR-capable model or wrapper runs with feature guidance disabled. This checks whether a result needs an active feature signal, while retaining the wrapper path.
- **Feature β=1e-6 or β=1e-5 (`feature_b1e6`, `feature_b1e5`):** Adds the frozen VGGT feature-matching loss to the ordinary RGB objective at the listed weight. The feature loss is a rendered-view versus training-image representation loss. These rows do not add attention-based growth unless the panel explicitly says so.
- **Full β=1e-6 or β=1e-5 (`full_b1e6`, `full_b1e5`):** Combines the feature loss with the campaign's other FSGR components, including weighted photometric loss and feature-guided density/allocation. It changes several components at once, so a difference from native cannot be assigned to one component.
- **Full β=0 (`full_b0`):** Keeps the full-FSGR execution and non-feature components but sets the feature-loss weight to zero. It is a combination control, not necessarily identical to the separate guidance-disabled wrapper.
- **L1 only (`l1_only`):** Adds the FSGR weighted-L1 photometric term, with the feature loss off. In AUTH-94 the weighted-L1 strength is fixed at 1.
- **Density only (`density_only`):** Adds the FSGR density/ADC guidance component, with feature loss off. AUTH-94 uses the fixed density strength of 2 for this component study.
- **L1 + feature (`l1_feature`):** Adds both weighted L1 and VGGT feature loss. Comparing with `l1_only` asks whether the feature term helps on top of weighted L1.
- **Density + feature (`density_feature`):** Adds both density guidance and VGGT feature loss. Comparing with `density_only` asks whether feature loss helps on top of density guidance.
- **Feature graph zero (`feature_graph_zero`):** Runs the live feature graph and checks its raw feature path, then sets the applied feature gradient to zero. This tests whether computation/path changes alone can explain a result; it does not apply feature information to the update.
- **Feature image-budget rows:** `feature_b1e6`/`feature_b1e5` change the VGGT feature-loss weight; `full_b1e6`/`full_b1e5` combine that loss with other FSGR terms. Budget labels such as 100, 50, 25, 85, 43, or 22 refer to the number of training images in that separate protocol, not to an additional loss component.

### Attention, feature maps, and density allocation

These methods change which Gaussian primitives receive clone/split opportunities through ADC. They are allocation interventions; the attention-only studies turn feature loss off so the map-to-growth path can be studied separately.

- **Attention ADC (`attention_adc`, `aligned`):** Uses a spatial map derived from VGGT attention over actual training views to change allocation priority for projected Gaussians. “Aligned” means the map remains at its original image locations.
- **Attention strength 0.125 / 0.25 / 0.5 (`attention_l0125`, default `attention_adc`, `attention_l05`):** Uses the same aligned attention map with different density-guidance strengths. This changes the amount of allocation pressure, not the map source.
- **Error-only ADC (`error_only_adc`, `quota_error`):** Uses current RGB reconstruction error to guide where growth is assigned, without attention. In the quota study, it reallocates a fixed current-state native clone/split quota.
- **Attention × error (`attention_error_adc`):** Multiplies the attention priority by the current RGB error map. This asks for locations that are both attended and poorly reconstructed.
- **Shifted attention (`shifted`, `shifted_attention_adc`, `quota_shifted`):** Applies a spatially displaced attention map as a placement control. For `quota_shifted`, it reallocates the same growth quota using the shifted map; in older ADC variants, nonnegative priority can also lower growth thresholds and alter total growth pressure.
- **Shifted attention × error (`shifted_attention_error_adc`, `shifted`, `quota_shifted` in the product/quota study):** Multiplies RGB error by a spatially shifted attention map. It preserves a map-shaped signal but breaks the original attention-to-image alignment.
- **Vertical / horizontal shifts:** Shift the attention map in one image direction to test whether any spatial displacement has the same effect.
- **Uniform ADC / `quota_uniform`:** Assigns the same priority everywhere. In matched quota runs, this reproduces native selections at the same state and is a control for the quota machinery, not a learned guide.
- **Shared template (`template`, `shared_template_adc`):** Uses a fixed average attention pattern from other training views rather than the current view's attention. It tests whether a generic spatial pattern explains the result.
- **Feature-magnitude ADC:** Uses the magnitude of VGGT feature activity as the allocation signal instead of attention. It tests whether the effect comes from generic feature magnitude rather than attention structure.
- **Residual map:** Uses an image residual/feature disagreement map, rather than the raw attention map, to set spatial priority.
- **Quota allocation (`quota_attention`, `quota_error`, `quota_shifted`):** Keeps the native clone/split count at each shared state and changes which eligible Gaussians receive those events. This isolates allocation placement better than simply lowering a threshold. Final model populations can still diverge as training proceeds.
- **Threshold allocation (`threshold_aligned`, `threshold_shifted`):** Changes the ADC growth threshold using aligned or shifted attention×error priority. This changes both where growth occurs and overall growth pressure, unlike a fixed-count quota. In AUTH-94, the threshold rule is the historical `tau / (1 + 0.25 × mean priority)` rule.
- **Current-error quota (`quota_error`):** Gives quota priority to high RGB-error regions without attention.
- **Growth map off/on in the prospective Paper 2 matrix:** Map-off uses native ADC thresholding. Historical map-on changes threshold according to attention priority; it combines spatial targeting with a threshold shift. These map-on outcomes are distinct from old fixed-quota arms.
- **Native allocation / guided allocation:** In the early density pilot, both arms continue the same renderer, with a fixed target population; `native_allocation` uses the stock ADC ranking and `guided_allocation` uses the FSGR priority to choose candidates. The latter changes both ranking and computational path.

### Dropout and consistency variants

- **Dropout only (`drop_only`):** Applies the campaign's masked-render/dropout photometric training intervention without attention-based allocation. It is a regularization control; this implementation is not the published DropoutGS method.
- **Attention/error zero (`attention_error_zero`, `drop_zero`):** Keeps the relevant attention/error or dropout training path available but gives the tested component zero strength. `drop_zero` is the zero-dropout reference in the dropout block.
- **Attention/error + dropout (`attention_error_drop`):** Combines attention×error allocation with the masked-render dropout photometric intervention.
- **Error + dropout (`error_drop`):** Uses RGB-error allocation and dropout, without attention.
- **Shifted attention×error + dropout (`shifted_attention_error_drop`):** Same combined dropout design but spatially shifts the attention map. It tests whether correct alignment is needed.
- **Consistency only (`rdr_only`):** Adds the fallback render-consistency regularizer without attention allocation.
- **Attention only in the consistency study (`rdr_attention_zero` / `rdr_attention`):** `rdr_attention_zero` is the live consistency/attention path with the relevant weight zero; `rdr_attention` applies the attention component with consistency training. The paired rows ask whether attention adds value in this fallback design.
- **Consistency zero controls (`rdr_zero`, `rdr_zero_repeat`):** The zero-weight consistency path and its execution repeat. These show baseline and run-to-run variability for that study.
- **Attention + consistency (`rdr_attention` in the combination comparison):** Adds the attention-based component to consistency training. It is compared with consistency-only and zero controls; it should not be conflated with `attention_error_drop`.

### Teacher-map, image-edge, and objective pilots

- **Stock / frozen base:** `frozen base` is the saved renderer before the pilot continuation; `stock` applies the ordinary continuation objective. These are not always the same as the scratch-training `native` arms in later studies.
- **Residual (`residual`):** Adds a normalized residual/feature-disagreement signal in the pilot implementation, with the ordinary photometric objective retained. This pilot uses a fixed continuation checkpoint and does not test the later shared-state ADC mechanism.
- **WD-R (`wd_r`):** Replaces/augments the pixel objective with Wasserstein Distortion using VGG features plus L1/SSIM, following the paper's objective equation as an adaptation. It is a comparator, not an FSGR feature ablation.
- **WD-R + residual (`wd_r_residual`):** Combines WD-R photometric supervision with the residual priority component.
- **Saliency 0.5 / 1.0 (`saliency_05`, `saliency_10`):** Weights the pilot's RGB photometric loss using a teacher-derived saliency map at the listed scale. It does not change model capacity or add a learned adapter.
- **Saliency rank (`saliency_rank`):** Uses the rank ordering of saliency rather than its raw magnitude to form the pilot's loss weights.
- **Feature contrast (`feature_contrast`):** Uses a contrast between frozen-teacher features of the rendered image and its training reference in the pilot loss/priority path. It is a single-fit discovery variant, distinct from the final matched-live feature objective.
- **RGB edges (`rgb_edges`):** Uses an RGB edge/residual map as the spatial guide instead of teacher attention. It tests whether an image-derived structural signal suffices.

### October 19 frozen-base adapter and capacity diagnostics

These panels freeze an existing base renderer and optimize only selected appearance parameters or a small adapter. They are not native-versus-FSGR full training runs.

- **Dense photo:** A dense photometric adapter with many trainable appearance parameters.
- **Dense DC photo / dense linear photo:** Dense appearance adapters using, respectively, the DC color representation or a linear photometric parameterization.
- **Native SH photo:** A photometric adapter that updates the native spherical-harmonic appearance coefficients.
- **Stock continue / fixed-background stock:** Native continuation controls; the latter holds the background fixed.
- **Color only / opacity only / shape only / centers only:** Update only the named attribute group while freezing the others. “Shape” refers to scale/rotation shape parameters; “centers” refers to Gaussian positions.
- **Geometry only:** Updates position, scale, rotation and opacity groups while freezing color appearance.
- **Opacity + shape:** Updates opacity and scale/rotation together.
- **All attributes / anchored all:** Updates the full selected attribute set, with the anchored version retaining its prescribed anchor/freeze constraints.
- **Global / coarse / uniform photo:** Small appearance adapters with, respectively, a global parameter, coarse spatial cells, or a uniform spatial representation.
- **Random refined photo / adaptive photo:** Spatial adapters with randomly refined cells or refinement allocated adaptively from the pilot's utility signal. The adaptive pilot failed its predeclared quality comparisons.
- **Footprint 2 / 4 / 8:** Updates a low-dimensional spatial footprint representation with 2, 4, or 8 subdivisions/units. These are capacity levels, not feature-loss weights.
- **Native 4 / 7 / 8 / 11 warm:** Native renderer continuation with only the named number of parameter groups/variables unfrozen, using the warm-start schedule. The 7-variable candidate updates DC color, opacity and axis scales while freezing centers, rotations and higher-order SH.
- **Native restart 8 / native 8 cold:** Eight-variable subset controls with a restarted or cold schedule, used to distinguish parameter selection from warm-start history.

## Label mapping in the figures

Some panels use abbreviated arm names from the original result files. Use the provenance columns in `dreamsim_rows.csv` to identify the exact campaign. In particular, `shifted` may mean shifted attention-only, shifted attention×error, or shifted product plus dropout depending on its source study; `disabled` may mean wrapper-off guidance or a zero-component control; and `native` can be scratch Splatfacto or the native continuation control. Interpret each label together with the figure title and source campaign.

## Known scope limits

The atlas includes completed endpoints surfaced by campaign result files and findings. Some exploratory campaign directories contain earlier snapshots, superseded partial summaries, or studies of the old frozen-base adapter architecture; those are not silently pooled. Where a family has several records, each study is a separate panel. The charts are a presentation aid, not a statistical re-analysis. Seed count is not scene count; t02/t04 are captures from one campus. Held-out validation is not the same as a fresh independent test set.

## Source records

- `20261019_*` pilot `RESULTS.md` and `comparison.csv` files.
- `20261027_*` discovery screens `RESULTS.json` and `RESULTS.md`.
- `20261028_attention_replication_review_v1/SNAPSHOT.json` and `FINDINGS.md`.
- `20261029_attention_complete_review_v1/RESULTS.json` and `FINDINGS.md`.
- `20261029_dropout_completed_review_v1/RESULTS.json` and `FINDINGS.md`.
- `20261030_remaining_tests_review_v1/RESULTS.json` and `RESULTS.md`.
- `20261101_component_attribution_v1/NEW_ATTRIBUTION_RESULTS.json`, `NEW_ATTRIBUTION_RESULTS.md`, and `FINDINGS.md`.
