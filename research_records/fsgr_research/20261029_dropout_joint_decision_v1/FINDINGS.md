# Completed dropout interaction and attribution decision

2026-10-29T15:56:44.603833+00:00

This is a validation-selected screen for the next fixed experiment, not a publication decision. Reporting views remain unscored.

Status: next_correctness_stage_released

| Seed | Method | DreamSim | PSNR | SSIM | LPIPS | Gaussians |
|---|---|---:|---:|---:|---:|---:|
| 42 | drop_zero | 0.270604 | 15.061 | 0.3676 | 0.5296 | 1,295,728 |
| 42 | drop_zero_repeat | 0.269326 | 15.297 | 0.3703 | 0.5251 | 1,361,293 |
| 42 | drop_only | 0.344082 | 14.506 | 0.3904 | 0.5791 | 1,222,911 |
| 42 | attention_error_zero | 0.279918 | 15.178 | 0.3611 | 0.5335 | 1,528,459 |
| 42 | attention_error_drop | 0.259547 | 15.389 | 0.3864 | 0.5427 | 1,324,007 |
| 43 | drop_zero | 0.274018 | 15.231 | 0.3653 | 0.5416 | 1,264,972 |
| 43 | drop_zero_repeat | 0.336264 | 14.756 | 0.3646 | 0.5584 | 1,148,404 |
| 43 | drop_only | 0.319870 | 14.850 | 0.3870 | 0.5727 | 1,063,177 |
| 43 | attention_error_zero | 0.298886 | 14.946 | 0.3604 | 0.5473 | 1,385,941 |
| 43 | attention_error_drop | 0.339423 | 14.886 | 0.3896 | 0.5597 | 1,147,619 |
| 44 | drop_zero | 0.387435 | 14.655 | 0.3691 | 0.5728 | 1,142,591 |
| 44 | drop_zero_repeat | 0.334874 | 14.876 | 0.3630 | 0.5612 | 1,205,776 |
| 44 | drop_only | 0.254599 | 15.526 | 0.3880 | 0.5402 | 1,168,535 |
| 44 | attention_error_zero | 0.271046 | 15.323 | 0.3637 | 0.5249 | 1,417,540 |
| 44 | attention_error_drop | 0.290042 | 14.849 | 0.3789 | 0.5601 | 1,245,891 |
| 42 | error_drop | 0.310746 | 14.834 | 0.3820 | 0.5605 | 1,350,072 |
| 42 | shifted_attention_error_drop | 0.251480 | 15.790 | 0.3893 | 0.5321 | 1,332,682 |
| 43 | error_drop | 0.327840 | 14.695 | 0.3807 | 0.5630 | 1,265,853 |
| 43 | shifted_attention_error_drop | 0.317953 | 15.082 | 0.3864 | 0.5497 | 1,220,170 |
| 44 | error_drop | 0.311528 | 15.084 | 0.3801 | 0.5627 | 1,310,394 |
| 44 | shifted_attention_error_drop | 0.259471 | 15.633 | 0.3837 | 0.5432 | 1,342,658 |

Eligible for locked t04 transport: False.
Exploratory fixed-crop screen: False. No human importance or readability claim.
Selected next stage: fallback. All controls, per-view regressions and failures remain in DECISION.json.
