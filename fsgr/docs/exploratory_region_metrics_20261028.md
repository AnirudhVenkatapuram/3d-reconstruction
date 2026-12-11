# Fixed structural-crop diagnostic

This is a separate exploratory diagnostic, not a replacement for whole-image
DreamSim or the independently annotated important-region study. It does not
satisfy human verification or establish semantic importance.

Reuse the exact five AI-defined t02 rectangles in the first visual-review
package. They were chosen from reference images before opening the first
held-out predictions, after whole-image scores had been read. Preserve that
selection history and every view. No rectangles are changed after the replicated
outcomes, and no best method-specific crop is substituted.

Score all 36 completed t02 held-out cases using identical crops across methods
and seeds. Also declare the same diagnostic prospectively for all 18 quota fits,
before their quality results exist. Only the five validation targets are used;
reporting images remain unscored. Missing or failed runs remain explicit.

Record crop DreamSim, PSNR, SSIM, LPIPS and mean absolute RGB finite-difference
gradient mismatch. Pin DreamSim0.2.1/open_clip_vitb32 and verify that its full
parameter hashes match the whole-image evaluator. Record all other metric
versions and weights. Native crop sizes must be at least64 pixels on both axes.
Metric preprocessing is shared across comparisons; crop scores are not
numerically interchangeable with whole-image scores.

Aggregate the five regions within each training seed before comparing methods.
Keep every per-region result. Better crop agreement can reflect less obscuration,
different placement or sharper detail; it is not automatically a geometry or
semantic-preservation improvement. The primary whole-image results and failures
remain beside it. No statistical significance or automatic promotion follows
from this diagnostic. Independently defined/reviewed regions on further data
remain necessary for the stronger important-region hypothesis.
