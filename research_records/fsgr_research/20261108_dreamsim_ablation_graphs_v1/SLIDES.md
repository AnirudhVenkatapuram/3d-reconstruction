# Slide plan and speaker bullets

This is a concise presentation version of the FSGR ablation results. Use the matching `slideNN_*.png` or PDF visual for each slide. The audience does not need to read the full atlas glossary first.

## Slide 1 — Problem and motivation

**Visual:** `slide01_motivation.png`

- A 3D scene model is trained from a limited set of photos. It must also render viewpoints that were not used for training.
- Gaussian Splatting represents the scene as many small, colored 3D blobs called Gaussians.
- FSGR asks whether image features from a frozen vision model can guide training and improve new-view renders.
- The practical concern is that extra guidance may help some views but make other views worse.
- This work tests that tradeoff; it does not assume feature guidance will win.

**Plain-language terms:** A *held-out view* is a photo the renderer did not train on. *DreamSim* compares a rendered image with its reference image; lower scores mean the two look more alike according to that metric.

## Slide 2 — Benchmark context

**Visual:** `slide02_benchmark.png`

- The six-trial benchmark combines three ways to estimate camera poses—COLMAP, VGGT, and WRIVA—with two renderers—NeRF and 3DGS.
- A camera pose says where the camera was and which direction it faced when a photo was taken.
- These six pipelines show why pose estimation and renderer choice matter for image quality.
- The later FSGR experiments mainly add training guidance to Gaussian Splatting. They are not a complete FSGR version of all six benchmark pipelines.
- Therefore, the FSGR ablations answer a narrower question: what happens when particular guidance components are added to a Gaussian Splatting training setup?

## Slide 3 — Method: what was changed

**Visual:** `slide03_method.png`

- The study tests two different additions.
- First, a *feature loss* asks the rendered training view to match image features extracted by a frozen VGGT teacher. A loss is a numerical penalty used to tell training what to improve.
- Second, *growth guidance* changes where Adaptive Density Control (ADC) adds or splits Gaussians. ADC is the normal process that adjusts how many 3D blobs represent the scene.
- The controls include standard native training, a guidance-disabled wrapper, uniform or RGB-error maps, aligned or shifted attention maps, and repeated runs.
- A shifted map is intentionally moved away from its original image location. It tests whether the correct attention location matters.
- The campaign uses two campus captures, t02 and t04, with several training seeds and multiple training/validation protocols. The captures are not independent sites.

## Slide 4 — Attention and quota results

**Visual:** `slide04_attention.png`

- On held-out t02 views, the three-seed native mean is about 0.307 DreamSim. The guidance-disabled mean is about 0.281.
- Aligned attention alone and attention multiplied by image error do not beat the disabled control on the mean in this study.
- With a fixed growth quota, the shifted attention map has a lower mean (0.272) than aligned attention (0.293) and uniform allocation (0.280).
- RGB-error quota also has a lower mean than the native benchmark (0.278 vs 0.307), but this is a different policy from feature attention.
- These are promising observations, especially for shifted quota, but they do not show that the original attention alignment caused the gain. The shifted map wins more often than the aligned map here.
- Each small dot is one training seed; the larger marker is the mean. Lower is better.

## Slide 5 — AUTH-94: controlled growth/allocation variants

**Visual:** `slide05_auth94_growth.png`

- AUTH-94 includes 60 growth-control fits across t02 and t04, with three seed fits per arm and capture. It also includes native and guidance-disabled execution repeats.
- The *quota* arms keep the number of clone/split events fixed at the same training state, then change which Gaussians receive them. This helps separate “where growth happens” from “how much growth happens.”
- The *threshold* arms change the growth threshold using an attention/error map. They can change both where growth occurs and the total growth pressure.
- On t02, native, disabled, and quota means are close. On t04, shifted quota is lower than native, but repeat controls also differ noticeably.
- Aligned and shifted threshold variants are not consistently better than native. The result changes by capture and policy.
- The graph includes the individual seed points so viewers can see that means hide variation.

## Slide 6 — Feature-loss results

**Visual:** `slide06_feature.png`

- The feature-only variant with weight β=1e-5 lowers the dense t02 mean from 0.149 to 0.131. This is the clearest feature-loss improvement in the one-seed result.
- However, those dense images were also used for training. The score is reconstruction quality, not unseen-view quality.
- At 85 held-out training images, feature-only β=1e-5 is worse than native: 0.311 versus 0.267. At 43 images, β=1e-6 is slightly better (0.303 vs 0.304), a very small one-seed difference. At 22 images it is worse (0.363 vs 0.356).
- The full combination of feature loss plus other FSGR components loses to native in all completed feature/image-budget settings shown.
- The dense β=1e-5 result also improves only one of the five views and worsens the other four. It is a tradeoff, not a broad improvement.
- Here β (“beta”) is simply the weight that controls how strongly the feature-matching penalty affects training.

## Slide 7 — Dropout and shifted-map results

**Visual:** `slide07_dropout.png`

- *Dropout* here means training with a partially masked render as an additional photometric intervention. It is not the same as turning off the whole model.
- Attention×error plus dropout has mixed results: it improves against zero controls in some seeds but is worse than attention×error without dropout on the three-seed mean.
- The shifted attention×error plus dropout combination has a lower mean (0.276) than the dropout zero control (0.311), and it beats the aligned combination in all three seeds in this exploratory study. The related paired-shift screen also found lower mean DreamSim for shifted maps (0.283) than aligned maps (0.289), but not lower than its guidance-disabled control (0.272).
- This is a real observed improvement for that specific combined configuration versus its zero and aligned controls on t02. It is not a general FSGR win: the map-only shifted result did not beat the disabled control, and t04 did not reproduce a benefit for the aligned attention×error plus dropout combination. The reason the shifted combination helps remains unknown.
- The t04 transfer screen did not reproduce an advantage for the aligned attention×error plus dropout combination; its mean is worse than the t04 zero controls.

## Slide 8 — Conclusion and why the overall result is inconclusive

**Visual:** `slide08_conclusion.png`

- The work identifies specific variants that lower DreamSim in particular comparisons, especially shifted growth maps and shifted attention×error plus dropout on t02.
- It does not identify a single FSGR recipe that reliably improves unseen-view rendering across seeds, captures, and protocols.
- The strongest feature-loss gain is on training-overlap reconstruction views, not the held-out result.
- Native and disabled repeats vary. A score difference from one baseline run may include ordinary training sensitivity.
- t02 and t04 are two captures from one campus. They do not show that the result transfers to independent locations.
- Some results improve average DreamSim while a subset of individual views gets worse.
- Best conclusion: FSGR contains promising configuration-specific effects, but the evidence does not yet establish a general improvement over the six-pipeline benchmark or explain which part causes the change.
- “Inconclusive” does not mean “no effect.” It means the current tests cannot separate a reliable general benefit from configuration, view, and training-run variation.

## Suggested final spoken line

“Feature guidance sometimes helps, but the winner depends on the training configuration and view. The clearest gains came from shifted controls, which means we have not yet shown that correctly aligned feature attention is the cause. The next step is a controlled test of which training route turns guidance from helpful to harmful.”
