# Actual-image assessment: first held-out attention run

This is an **unblinded AI visual review**, not a human annotation result or a
confirmatory important-region evaluation. All five held-out validation views
were inspected as full-image/crop panels; image55 native/disabled/attention and
image61/76 native/attention were also inspected at native full-image resolution.
Reference-only crop definitions were saved before opening the held-out
predictions; whole-image scores had already been read. Original reference files
and scored-reference PNGs have different encodings, but decoded RGB pixels match
exactly for all five images. Exact scored PNGs and source hashes are preserved.

The 30 recreation endpoints and their collector are complete. At this snapshot,
3/18 held-out endpoints are complete: seed42 native, disabled, and static genuine
attention ADC. Other held-out arms/seeds remain pending or running. Only the five
validation-designated targets are scored. All15 validation/reporting RGB images
are excluded from the held-out student and teacher training; fixed WRIVA cameras
are supplied. Attention ADC uses density strength0.25 and feature-loss weight0.

## What the images show

| View | Native DreamSim | Attention ADC DreamSim | Visual assessment of important structures |
|---|---:|---:|---|
| 020 | 0.13802 | 0.15596 | Lettering, columns, window divisions and bicycle rack survive in both; no convincing local improvement over native. Vegetation and image edges remain corrupted. |
| 050 | 0.42012 | 0.39021 | Column/window layout remains recognizable, but both have melted glass/frame details. The missing reference person and ground artifacts remain. No strong high-frequency preservation result. |
| 055 | 0.52619 | 0.21550 | Clearest encouraging example. The distant entrance/facade is much less obscured by foreground streaks with attention. Disabled FSGR also improves substantially over native. Attention still distorts the car/tree region and leaves shards around the person/road. This is reduced obscuration, not proof that fine geometry is correct. |
| 061 | 0.38037 | 0.38136 | A limited example consistent with the proposed global/local tradeoff. Attention removes the bright white wash over part of the right facade and leaves the entrance visible, despite slightly worse global DreamSim. Lettering is imperfect in both; attention has prominent left-side streaks and both have severe foreground/sky fragments. Local visibility improves in a portion of the facade; uniform sharper structure is not established. |
| 076 | 0.21474 | 0.17044 | Entrance, facade lettering and bicycle rack are recognizable in both. Attention changes/reduces some surrounding artifacts, but fine door/window detail is not unambiguously sharper throughout. Both lose the person and retain substantial vegetation artifacts. |

Mean held-out DreamSim is native **0.335888**, disabled **0.288301**, and attention
ADC **0.262696**. Attention improves3/5 views over native and4/5 over disabled.
The relative mean reductions are21.8% and8.9%, respectively. These are exploratory
single-seed results. Approximately85% of the net native-to-attention mean reduction
comes from image055, so this is not yet broad, repeatable improvement.

Attention uses1,490,558 Gaussians versus1,243,514 native (about20% more), and training takes1,017s versus839s. Extra capacity and compute remain part of the comparison.

The other metrics provide useful limits. Native/attention PSNR is14.743/15.197,
SSIM0.3528/0.3622 and LPIPS0.5564/0.5367. Against disabled, attention has slightly
lower PSNR and SSIM, while DreamSim and LPIPS improve. No metric alone establishes
semantic correctness or task-important high-frequency fidelity.

The hypothesis remains plausible, with image055 offering a useful positive
example and image061 a localized visibility/global-score tradeoff example.
**It is not established across views or seeds.** Error-only and shifted-attention
controls have not finished; a gain can reflect allocation, extra capacity, a
shared spatial prior, or stochastic optimization. Independent important-region
annotations remain pending; no crop scores are presented as confirmatory evidence.

## Completed recreation study

Across all three seeds, whole-image DreamSim averages0.042889 for native,
0.139781 for static attention ADC,0.108212 for error-only ADC, and0.076885 for
attention×error ADC. These are observed training images, not held-out results.
Attention×error improves over error-only in2/3 seeds but trails native in all3.
Native/disabled instability persists. Viewed recreation examples show static
attention's blurred facade in seed43/image061 becoming clear in seed44, and
attention×error's severe blurred entrance in seed43/image055. Better local
allocation is not a consistent property of the current recreation results.

The viewer includes all30 recreation endpoints, all3 currently finished held-out
endpoints, every planned pending slot, allfive validation views, and identical
structural rectangles across methods/seeds. Display panels resize only for layout;
linked whole images and cropped PNGs preserve the original pixels. Human review
and the rest of the18 held-out endpoints are still needed.
