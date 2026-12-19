# Held-out FSGR: preservation of task-important structures

Prospective follow-up, 28 October 2026. Motivated by the user's hypothesis that
attention guidance may retain important image content despite worse whole-image
agreement. This does not reinterpret the recreation cohort as held-out evidence.

## Hypothesis and information boundary

Question: on photographs excluded from reconstruction fitting, does genuine
VGGT-guided allocation preserve independently designated structures more
accurately than native Splatfacto and current-error-only allocation?

Use canonical t02 supplied WRIVA cameras. Train on the fixed 85-image pool;
exclude all five validation and ten reporting RGB images from both student
training and teacher extraction. Teacher contexts contain four training views
only. No target-image attention map or target RGB loss is available to the
training algorithm. WRIVA cameras are supplied references; this is not a study
of estimating unseen camera poses.

The 100-image recreation cohort remains intact. It cannot answer this held-out
question. Lower DreamSim means better agreement. A worse global score with
better region scores could support a **localized fidelity tradeoff**, not an
overall-quality improvement or proof of accurate physical geometry.

## Frozen method comparison

Six arms: native Splatfacto, guidance-disabled FSGR, static genuine-attention ADC,
current-error-only ADC, genuine-attention × current-error ADC, and cyclically
shifted-attention × current-error ADC. Retain the existing attention definition,
preprocessing, detached rank-product priority, strength 0.25, native photometric
loss/refinement rules, 50k random initialization, and feature-loss weight zero.
The static attention arm tests the user's allocation idea without error gating;
the product arm tests the original attention-and-error formulation.

Use seeds 42/43/44 and fixed final 30k updates on A6000 under ml_at_uva. Six
601-step correctness canaries precede the 18 full runs. All arms retain the
same 5M resource abort; no quality stopping or automatic method promotion.
Report Gaussian count/time as well as image metrics. Seed variability and the
native/disabled instability remain relevant controls.

The first collection scores only the five validation-designated images.
Reporting targets remain unscored during exploratory method choice. A positive
finding requires subsequent locked-method confirmation, including another
capture and any claimed sparse training budget.

## Define importance independently

Prepare a **reference-only** annotation page before inspecting new held-out
predictions. The page contains no attention map, method rendering, score, or
suggested favorable region. An annotator can select static structures relevant
to site reconstruction: building boundaries, windows/doors, facade detail,
signage, or another explicitly described task target. Record why a region is
important. Small RGB patches are not automatically geometric ground truth.

Annotations record the exact reference image hash, normalized bounding box,
category, and annotation provenance. Exported boxes are proposed regions until
reviewed and locked. Empty templates are not human verification. Save the
annotation file/hash and lock time before calculating any region comparison;
report later additions separately. The tool's author field is user supplied,
and no default selection is represented as a human decision.

VGGT attention is the intervention, **not the definition of evaluation
importance**. High-attention regions can be an exploratory analysis, labeled
as such. The observed central-band bias means that even favorable results may
reflect a spatial prior; a shared-template guide is a useful later control.

## Evaluate the tradeoff

Retain whole-image DreamSim, LPIPS, PSNR, SSIM and failure cases for all five
validation targets. Add a prospective region analysis on the same locked
reference-coordinate boxes for every method and seed:

- Crop DreamSim and LPIPS assess local perceptual agreement. Use identical
  source rectangles and pinned metric preprocessing; the scores are not
  numerically interchangeable with whole-image scores.
- Crop PSNR/SSIM and gradient error help distinguish actual detail agreement
  from merely sharp-looking texture. Record native crop size and avoid tiny
  crops that become interpolation artifacts.
- A blinded paired review should ask whether the expected structures are
  present, correctly placed, and faithful to the reference. Sharp invented
  windows or signs do not count as preserved detail.
- Retain all chosen regions and all seeds, including complete rendering
  failures. Aggregate regions within image before descriptive seed summaries;
  do not count correlated crops as independent scenes.

The overall-quality question retains its original whole-image endpoint; this
adds a separately stated localized-fidelity question. Regions and metrics must
not be chosen after seeing which comparison wins. Until independent region
annotations are available, only whole-image results and explicit qualitative
examples can be reported. No localized-benefit result is claimed by this plan.
