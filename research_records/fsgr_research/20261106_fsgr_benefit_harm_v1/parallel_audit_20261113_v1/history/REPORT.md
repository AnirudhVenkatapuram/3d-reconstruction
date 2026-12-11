# Full-history attention and per-view audit

PASS_RECORDED_SUMMARY_CHECKS

15 completed fits; 1845 logged growth events.

| Run | Events | Steps | Changed-candidate events | Max mean relative gap |
|---|---:|---|---:|---:|
| attention_t04_s42_C00_aligned | 123 | 1100–14900 | 0 | 5.48e-07 |
| attention_t04_s42_C00_permuted | 123 | 1100–14900 | 123 | 3.91e-07 |
| attention_t04_s42_C00_uniform | 123 | 1100–14900 | 123 | 3.13e-07 |
| attention_t04_s42_C00_error_only | 123 | 1100–14900 | 123 | 6.29e-07 |
| attention_t04_s42_C11_permuted | 123 | 1100–14900 | 123 | 2.36e-07 |
| attention_t04_s42_C11_uniform | 123 | 1100–14900 | 123 | 4.71e-07 |
| attention_t04_s42_C11_error_only | 123 | 1100–14900 | 123 | 3.93e-07 |
| attention_t04_s43_C00_aligned | 123 | 1100–14900 | 0 | 5.49e-07 |
| attention_t04_s43_C00_permuted | 123 | 1100–14900 | 123 | 5.49e-07 |
| attention_t04_s43_C00_uniform | 123 | 1100–14900 | 123 | 3.92e-07 |
| attention_t04_s43_C00_error_only | 123 | 1100–14900 | 123 | 3.93e-07 |
| attention_t04_s43_C11_aligned | 123 | 1100–14900 | 0 | 3.14e-07 |
| attention_t04_s43_C11_permuted | 123 | 1100–14900 | 123 | 1.69e-07 |
| attention_t04_s43_C11_uniform | 123 | 1100–14900 | 123 | 5.5e-07 |
| attention_t04_s43_C11_error_only | 123 | 1100–14900 | 123 | 3.93e-07 |

## Per-view C11 minus C00 DreamSim

Negative favors C11. These are paired view descriptions, not independent sample sizes.

| Seed | Policy | Mean | Median | Better / worse views | Better / worse beyond .005 |
|---|---|---:|---:|---|---|
| 42 | permuted | -0.02337 | -0.01634 | 10 / 5 | 9 / 4 |
| 42 | uniform | 0.03109 | 0.00446 | 6 / 9 | 5 / 7 |
| 42 | error_only | 0.01883 | -0.00327 | 8 / 7 | 7 / 7 |
| 43 | aligned | 0.01787 | 0.02426 | 5 / 10 | 5 / 10 |
| 43 | permuted | 0.00608 | 0.00846 | 7 / 8 | 5 / 8 |
| 43 | uniform | -0.08144 | -0.03885 | 9 / 6 | 9 / 3 |
| 43 | error_only | 0.04206 | 0.01053 | 4 / 11 | 3 / 11 |

## Limits

- 15 of 16 completed fits only; missing seed42 C11 aligned
- Recorded means and std cannot reconstruct or independently verify full threshold histograms. Frozen threshold_options performs exact permutation-histogram checks at runtime; successful jobs support that check but logs lack threshold arrays.
- Candidate differences do not identify actual clone/split ancestry or render regions.
- All comparisons are discovery, one capture and two seeds; views are correlated, not independent replicates.
- Per-view contrasts describe affected views, not causal feature localization.
