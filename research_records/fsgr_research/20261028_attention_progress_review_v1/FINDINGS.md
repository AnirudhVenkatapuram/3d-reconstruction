# Genuine attention: dated progress review

2026-10-28T18:26:42.191913+00:00

Completed endpoints: **18/30**. All100 t02 images, including these five scoring targets, are in student training and eligible teacher contexts.
This measures observed-view recreation. Feature loss is disabled to isolate attention. Reporting targets have not been scored.

| Seed | Arm | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Training seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | native | 0.041422 | 24.442 | 0.7441 | 0.2968 | 867,765 | 790.7 |
| 42 | disabled | 0.196763 | 21.229 | 0.6712 | 0.4315 | 842,706 | 785.0 |
| 42 | magnitude_adc | 0.156575 | 22.992 | 0.7033 | 0.3766 | 935,354 | 974.2 |
| 42 | attention_adc | 0.191387 | 21.866 | 0.6911 | 0.4056 | 961,386 | 886.5 |
| 42 | shifted_attention_adc | 0.072420 | 23.406 | 0.7392 | 0.3199 | 953,690 | 877.8 |
| 42 | attention_l1 | 0.159362 | 22.456 | 0.6899 | 0.3939 | 882,834 | 865.4 |
| 42 | attention_adc_l1 | 0.158715 | 22.482 | 0.6996 | 0.3890 | 950,509 | 997.1 |
| 42 | error_adc | 0.047981 | 24.299 | 0.7384 | 0.3117 | 968,137 | 1061.3 |
| 42 | attention_error_adc | 0.056535 | 24.062 | 0.7354 | 0.3229 | 993,266 | 1083.8 |
| 42 | shifted_attention_error_adc | 0.046742 | 24.373 | 0.7467 | 0.2990 | 988,979 | 973.4 |
| 43 | native | 0.047135 | 23.921 | 0.7433 | 0.2855 | 852,724 | 746.0 |
| 43 | disabled | 0.159407 | 23.051 | 0.7011 | 0.3749 | 859,814 | 740.5 |
| 43 | magnitude_adc | 0.164663 | 22.897 | 0.6993 | 0.3832 | 898,753 | 860.2 |
| 43 | attention_adc | 0.172393 | 22.735 | 0.6992 | 0.3909 | 1,012,417 | 894.5 |
| 43 | shifted_attention_adc | 0.156930 | 23.020 | 0.7005 | 0.3793 | 927,331 | 958.1 |
| 43 | attention_l1 | 0.150035 | 22.757 | 0.7024 | 0.3695 | 854,124 | 849.8 |
| 43 | attention_adc_l1 | 0.167844 | 22.634 | 0.7036 | 0.3766 | 972,924 | 985.4 |
| 43 | error_adc | 0.200570 | 21.033 | 0.6764 | 0.4276 | 961,990 | 1052.6 |
| 43 | attention_error_adc | pending | | | | | |
| 43 | shifted_attention_error_adc | pending | | | | | |
| 44 | native | pending | | | | | |
| 44 | disabled | pending | | | | | |
| 44 | magnitude_adc | pending | | | | | |
| 44 | attention_adc | pending | | | | | |
| 44 | shifted_attention_adc | pending | | | | | |
| 44 | attention_l1 | pending | | | | | |
| 44 | attention_adc_l1 | pending | | | | | |
| 44 | error_adc | pending | | | | | |
| 44 | attention_error_adc | pending | | | | | |
| 44 | shifted_attention_error_adc | pending | | | | | |

Primary candidate comparisons (negative favors attention × error):

- Seed 42, versus `error_adc`: ΔDreamSim +0.008554; per-view deltas retained in SNAPSHOT.json.
- Seed 42, versus `native`: ΔDreamSim +0.015113; per-view deltas retained in SNAPSHOT.json.
- Seed 42, versus `disabled`: ΔDreamSim -0.140228; per-view deltas retained in SNAPSHOT.json.
- Seed 42, versus `shifted_attention_error_adc`: ΔDreamSim +0.009794; per-view deltas retained in SNAPSHOT.json.

No method is selected from a partial cohort. Inspect all seeds and error-only/shifted controls before a feature-alignment follow-up.
Native and guidance-disabled runs can diverge substantially despite matched initialization; a single lucky seed is not evidence for the guide.
The viewer includes all five validation-designated targets and every completed arm, with missing endpoints explicit. Images are exact copies of scored PNGs; no enhancement or metric-ranked crop.
