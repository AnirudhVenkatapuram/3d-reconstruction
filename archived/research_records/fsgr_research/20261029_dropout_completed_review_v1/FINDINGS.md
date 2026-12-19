# Completed dropout and consistency results

2026-10-29T18:50:07.854184+00:00

All36 full fits and180 fixed-crop pairs completed. No reporting-target scoring. No reliable positive FSGR claim from this batch.

## Dropout interaction
Combined mean whole DreamSim0.296338 vs zero0.310686/repeat0.313488 and attention×error alone0.283284. It improves against each zero control in2/3 seeds, but worsens against guidance alone in2/3. Dropout alone0.306184 is mixed; the combined effect is not consistent improvement over its components.
Shifted attention×error+dropout0.276301 beats aligned0.296338 in all3 seeds. Shifted also has better crop mean0.200635 vs aligned0.254315 and better global PSNR/SSIM/LPIPS means. This contradicts attributing the gain to the correct spatial placement of the tested attention map; it does not identify why the shifted control helps.
Aligned combined crop mean0.254315 is worse than both zero controls0.230213/0.249520 and guidance alone0.243341. The important-region hypothesis is not supported by these selected structural crops. Human/task-level importance remains unmeasured.

## Consistency fallback
Consistency alone whole DreamSim0.286732 improves over its first zero control0.308437 but slightly worsens against the repeat0.285109. Its crop mean0.214693 is slightly lower than both controls0.234649/0.216256, but this is not evidence that the difference is statistically reliable or semantically meaningful.
Consistency+attention whole0.308862/crop0.251833 is worse than consistency alone0.286732/0.214693, attention alone0.303200/0.231090 and the repeated zero control0.285109/0.216256. This does not rescue the FSGR attention claim.

## Interpretation
The first-seed positive did not become a robust method result. Ordinary repeat trajectories vary substantially; preserve both repeats and all three seeds. Do not present one selected repeat as the definitive baseline or call small differences equivalent.
The t04 dropout transport stage remains prepared and unsubmitted because the complete validation screen failed. The fallback ran automatically as declared, and all15 fits completed. No more GPU training is queued by this batch.
These are controlled exploratory results for two specific guidance/regularization designs on one capture. They do not prove that every possible FSGR formulation fails. Current evidence is suitable for an honest sensitivity/failure analysis; it does not support claiming a reliable positive FSGR reconstruction method.

## Paired comparisons
Negative delta favors the candidate; all per-view values are in RESULTS.json.

- dropout, attention_error_drop vs drop_zero: mean whole delta-0.014348, crop delta+0.024102; whole improves in2/3 seeds.
- dropout, attention_error_drop vs drop_zero_repeat: mean whole delta-0.017151, crop delta+0.004796; whole improves in2/3 seeds.
- dropout, attention_error_drop vs attention_error_zero: mean whole delta+0.013054, crop delta+0.010974; whole improves in1/3 seeds.
- dropout, attention_error_drop vs drop_only: mean whole delta-0.009846, crop delta+0.019556; whole improves in1/3 seeds.
- dropout, attention_error_drop vs error_drop: mean whole delta-0.020367, crop delta+0.003316; whole improves in2/3 seeds.
- dropout, attention_error_drop vs shifted_attention_error_drop: mean whole delta+0.020036, crop delta+0.053680; whole improves in0/3 seeds.
- consistency, rdr_attention vs rdr_zero: mean whole delta+0.000425, crop delta+0.017184; whole improves in2/3 seeds.
- consistency, rdr_attention vs rdr_zero_repeat: mean whole delta+0.023754, crop delta+0.035578; whole improves in0/3 seeds.
- consistency, rdr_attention vs rdr_only: mean whole delta+0.022130, crop delta+0.037140; whole improves in1/3 seeds.
- consistency, rdr_attention vs rdr_attention_zero: mean whole delta+0.005662, crop delta+0.020744; whole improves in1/3 seeds.
- consistency, rdr_only vs rdr_zero: mean whole delta-0.021705, crop delta-0.019956; whole improves in2/3 seeds.
- consistency, rdr_only vs rdr_zero_repeat: mean whole delta+0.001623, crop delta-0.001563; whole improves in2/3 seeds.

## AI visual inspection

Unblinded, post-metric examples; every prediction remains available. No human-verified rating or readability claim.

- dropout_s43_image_000055: Aligned attention+dropout produces a large veil that hides nearly the entire entrance. Shifted attention retains a recognizable facade despite severe foreground obstruction. The zero control also retains more facade structure than the aligned combination.
- dropout_s44_image_000061: All arms retain severe ground/sky shards. The shifted control reduces the bright right-side obstruction relative to aligned attention-only, but none approaches the clean reference or restores a clean foreground.
- consistency_s44_image_000055: The zero repeat and consistency-only retain a more recognizable entrance than the first zero control. Attention+consistency introduces additional wide streaks and facade blur. This illustrates both repeat variability and failure of the combined method.
- consistency_s43_image_000061: Consistency-only reduces a bright facade obstruction seen in the first zero control; attention+consistency retains a recognizable entrance but substantial noise and streaks persist. This local example does not overturn the poorer across-view combined mean.
