# Where did an FSGR variant beat native?

Lower final whole-image validation DreamSim, matched capture/protocol/seed/reference pixels. All comparisons and negative means remain in the CSV/JSON. This is descriptive, not component attribution.

| Cohort | Capture/protocol | Variant | Native | Variant | Seeds better | View pairs better | Type |
|---|---|---|---:|---:|---:|---:|---|
| original_components | t02/heldout | disabled | 0.293438 | 0.284567 | 1/1 | 2/5 | disabled_control |
| heldout_attention_and_quota | t02/heldout | disabled | 0.306935 | 0.280632 | 2/3 | 10/15 | disabled_control |
| heldout_attention_and_quota | t02/heldout | attention_adc | 0.306935 | 0.286327 | 1/3 | 7/15 | variant |
| heldout_attention_and_quota | t02/heldout | attention_error_adc | 0.306935 | 0.289431 | 1/3 | 8/15 | variant |
| heldout_attention_and_quota | t02/heldout | shifted_attention_error_adc | 0.306935 | 0.294167 | 2/3 | 9/15 | variant |
| heldout_attention_and_quota | t02/heldout | uniform_adc | 0.306935 | 0.298623 | 2/3 | 7/15 | control |
| heldout_attention_and_quota | t02/heldout | template_adc | 0.306935 | 0.304855 | 1/3 | 6/15 | control |
| heldout_attention_and_quota | t02/heldout | attention_l0125 | 0.306935 | 0.294162 | 1/3 | 9/15 | variant |
| heldout_attention_and_quota | t02/heldout | attention_l05 | 0.306935 | 0.293587 | 2/3 | 8/15 | variant |
| heldout_attention_and_quota | t02/heldout | quota_uniform | 0.306935 | 0.280036 | 3/3 | 10/15 | allocation_control |
| heldout_attention_and_quota | t02/heldout | quota_attention | 0.306935 | 0.293287 | 1/3 | 7/15 | variant |
| heldout_attention_and_quota | t02/heldout | quota_shifted | 0.306935 | 0.271641 | 3/3 | 5/15 | variant |
| heldout_attention_and_quota | t02/heldout | quota_attention_l05 | 0.306935 | 0.296190 | 2/3 | 7/15 | variant |
| heldout_attention_and_quota | t02/heldout | quota_error | 0.306935 | 0.277644 | 3/3 | 11/15 | variant |
| heldout_attention_and_quota | t04/heldout | shifted_attention_error_adc | 0.406395 | 0.396632 | 3/3 | 28/45 | variant |
| dropout_consistency | t02/heldout | drop_only | 0.306935 | 0.306184 | 1/3 | 10/15 | variant |
| dropout_consistency | t02/heldout | attention_error_zero | 0.306935 | 0.283284 | 3/3 | 7/15 | variant |
| dropout_consistency | t02/heldout | attention_error_drop | 0.306935 | 0.296338 | 1/3 | 11/15 | variant |
| dropout_consistency | t02/heldout | shifted_attention_error_drop | 0.306935 | 0.276301 | 2/3 | 10/15 | variant |
| dropout_consistency | t02/heldout | rdr_zero_repeat | 0.306935 | 0.285109 | 2/3 | 9/15 | disabled_control |
| dropout_consistency | t02/heldout | rdr_only | 0.306935 | 0.286732 | 2/3 | 11/15 | variant |
| dropout_consistency | t02/heldout | rdr_attention_zero | 0.306935 | 0.303200 | 1/3 | 9/15 | variant |
| t04_new_dropout | t04/heldout | drop_zero_repeat | 0.406395 | 0.370207 | 3/3 | 28/45 | disabled_control |
| t04_new_dropout | t04/heldout | drop_only | 0.406395 | 0.401049 | 2/3 | 24/45 | variant |
| feature_budget_reconstruction_100 | t02/reconstruction | feature_b1e5 | 0.148918 | 0.131483 | 1/1 | 1/5 | feature_variant |

Native references for followup/quota/dropout are reused by fixed identity; they are not contemporaneous shared-state forks. Seeds and views within one site are not independent-site replication.

Default beta0.1 Full runs failed resource guards; completed small-beta Full dense runs remain worse than their native control. No positive completed Full-original-architecture claim.

The newer paired-state study has no separately named plain-native fork. Its disabled controls are used for mechanism attribution, not counted here as native Splatfacto.

Notable tradeoffs: shifted quota beats native in all3 t02 seed means but only5/15 view pairs. Uniform quota improves10/15 pairs and error quota11/15. Dense feature1e-5 wins only1/5 views (061), regressing the other4. Treat all of these as cases to isolate, not mechanisms already proven.
