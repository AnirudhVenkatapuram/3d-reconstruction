# Dropout interaction: dated partial results

9/15 final endpoints available at 2026-10-29T15:13:25.611045+00:00.

Seed42 combined DreamSim0.259547 versus zero0.270604/repeat0.269326/guidance0.279918/dropout0.344082. Combined improves against each zero control on3/5views, but image055 regresses. PSNR andSSIM improve; LPIPS worsens against both zero controls. No across-seed claim yet.
Dropout alone severely fails at055(DreamSim0.68294). Compare all views and controls. Positive first-seed DreamSim is a reason to complete replication, not to declare a publication-ready method.
New primary-paper audit finds DropoutGS uses a full-render photometric loss plus full/dropout-render consistency. The current dropout study instead supervises a masked render with GT; it is a declared simpler adaptation, not a reproduction. A consistency-only addition is a separate possible mechanism if the current method fails replication.

## Completed-seed contrasts

- Seed42, combined minus drop_zero: dreamsim=-0.011057, psnr=+0.328387, ssim=+0.018784, lpips=+0.013136
- Seed42, combined minus drop_zero_repeat: dreamsim=-0.009778, psnr=+0.092596, ssim=+0.016069, lpips=+0.017654
- Seed42, combined minus drop_only: dreamsim=-0.084535, psnr=+0.883246, ssim=-0.004063, lpips=-0.036350
- Seed42, combined minus attention_error_zero: dreamsim=-0.020371, psnr=+0.211125, ssim=+0.025298, lpips=+0.009242

## New fixed-crop check

Seed42 combined crop DreamSim0.243027 is worse than both zero controls0.179647/0.206034. Its crop LPIPS0.357981 is also worse than0.304737/0.327291. These results do not support improved fidelity in the selected structural regions, despite the better whole-image DreamSim. No human readability claim follows.

AI inspected055/050/061contactpanels: dropout-alone055 is nearly covered by a large veil; combined055 retains a visible entrance but blurs and stretches its facade relative to zero controls. At050 the main facade is still blurred; the person is absent across predictions. At061 the combined image reduces a bright right-side obstruction relative to guidance-only, but ground/sky artifacts remain severe. The visual evidence is mixed, not a general detail-restoration result.

Seed43 zero and zero-repeat are0.274018 and0.336264. This large repeat difference is retained; do not choose one baseline or call a small first-seed gain robust. All remaining seeds and attribution controls are still pending.
