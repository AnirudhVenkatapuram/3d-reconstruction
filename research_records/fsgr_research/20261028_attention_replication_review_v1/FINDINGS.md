# Completed t02 attention replication

2026-10-28T22:48:56.746294+00:00

All36 held-out fits are complete: twelve methods × three training seeds, five validation views each. The30 recreation fits are also retained in the viewer. Cameras are fixed WRIVA; all15 diagnostic/reporting RGB images are absent from held-out student and teacher training. The reserved reporting images remain unscored in this attention study.

## Global results

| Method | Mean DreamSim ↓ | Sample SD across seeds | Mean Gaussians |
|---|---:|---:|---:|
| Native Splatfacto | 0.306935 | 0.025956 | 1,272,083 |
| Guidance disabled | 0.280632 | 0.021400 | 1,307,395 |
| Attention ADC (0.25) | 0.286327 | 0.023229 | 1,418,155 |
| Attention × error ADC | 0.289431 | 0.019831 | 1,381,930 |
| Error-only ADC | 0.334351 | 0.012631 | 1,320,378 |
| Shifted attention × error | 0.294167 | 0.016000 | 1,400,561 |
| Shifted attention ADC | 0.317594 | 0.034890 | 1,358,280 |
| Feature-magnitude ADC | 0.328847 | 0.033522 | 1,350,081 |
| Uniform ADC | 0.298623 | 0.031560 | 1,372,937 |
| Shared-template ADC | 0.304855 | 0.049991 | 1,317,247 |
| Attention ADC (0.125) | 0.294162 | 0.022543 | 1,391,978 |
| Attention ADC (0.5) | 0.293587 | 0.021132 | 1,546,840 |

The earlier seed42 result does **not** establish a consistent improvement. Default static attention improves the native mean, but is slightly worse than guidance-disabled FSGR. The strength sweep does not beat the disabled mean either. There is no evidence of statistical equivalence or significant inferiority from this small screen; it simply fails to establish the desired improvement.

Useful but narrower observations: static genuine attention beats the feature-magnitude and shared-template controls in allthree seeds. Attention×error beats error-only in allthree seeds, but does not beat native/disabled consistently. The latter may mitigate a poor allocation rule rather than improve ordinary reconstruction. All these are descriptive within-capture comparisons, not independent-site or statistical-significance findings.

## Actual-image review

The same five structural crop rectangles and allmethods/seeds are retained. In seed43/image055, attention×error leaves a more recognizable entrance than native while whole-image DreamSim is worse; its large foreground artifacts remain. In seed44/image055, static attention obscures the entrance more than native. In seed44/image061, static attention removes a bright obstruction and improves the whole-image score, while the product guide adds prominent streaks. These examples support investigating local/global tradeoffs, but not a reliable important-region benefit. The AI-defined crops are exploratory and human verification remains pending.

The separate fixed-crop diagnostic will score allthese rectangles without changing the whole-image primary endpoint or adapting boxes to a method. It is not a human-importance study, and localized image agreement is not ground-truth geometry.

## Architecture change and next experiments

The existing nonnegative density modulation always lowers thresholds and mixes placement with increased growth pressure. A new isolated quota allocation rule preserves the native clone and split counts from each run’s current state, then changes which eligible primitives receive growth. It keeps mandatory screen-size splits, native operations and pruning. It does not match final populations across independent runs.

Allsix extended5001-update GPU canaries pass. Each exercises43 refinements through5000, preserving native current-state counts; the uniform control changes no selections. Nonuniform guides change selections in the post4000 gradient-only phase. The prepared601-step version was superseded without submission because mandatory screen splits dominate the first refinement. There are18 new full30k fits, three seeds each, with no automatic quality selection.

A separate locked t04 transport study runs the original six default methods at unchanged strengths with255 training images,15 validation and30 reporting images. It is cross-capture evidence from the same campus, not independent-site replication. Allsix correctness canaries pass;18 full fits are submitted. Teacher extraction contains only the255 training RGB images.

Allnew jobs use ml_at_uva/A6000. Full quota-count audits and exploratory crop metrics are scheduled after the new fits. No full-architecture feature-loss improvement is claimed; feature loss remains disabled in these allocation studies.

## Artifact scope

This is an unblinded AI review. Source metric and PNG hashes, native reference-pixel parity, allcase scores, and the original crop-selection history are preserved. No figures were enhanced and no failing view or seed was removed. Crop rectangles and display resizing are visualization choices, with exact PNGs linked. The scientific plot shows seed values and means, not confidence intervals over correlated image views.
