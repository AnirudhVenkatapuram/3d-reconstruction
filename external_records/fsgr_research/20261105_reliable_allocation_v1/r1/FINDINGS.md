# R1: existing-evidence diagnosis

Decision: **PASS_TO_R2**.

Matched camera sequences; repeated actual-native branches show loss and population divergence. Missing full decision masks means observation alone cannot isolate topology mediation.

All94 endpoints,60 full trajectories and60 final ancestry vectors accounted for. Full-trace camera parity was checked, including steps after the first population difference. No new training, rendering or scoring.

## Actual-native repeat sensitivity

| Capture | Seed | First loss difference | First population difference | RMS loss difference2001–5000 | Ancestor distribution TV |
|---|---:|---:|---:|---:|---:|
| growth_t02 | 42 | 1004 | 1101 | 0.00903343 | 0.437211 |
| growth_t02 | 43 | 1005 | 1101 | 0.00874413 | 0.378207 |
| growth_t02 | 44 | 1005 | 1101 | 0.01427669 | 0.323780 |
| growth_t04 | 42 | 1003 | 1101 | 0.01716770 | 0.420056 |
| growth_t04 | 43 | 1006 | 1101 | 0.01490014 | 0.415605 |
| growth_t04 | 44 | 1003 | 1101 | 0.01514322 | 0.336827 |

## Interpretation

Repeated native branches diverge despite verified matching start states. Uniform quota changes zero current-state masks but also develops different final trajectories. This weakens causal interpretations of old versus fresh quality gaps; it does not prove all gains are noise.

Aligned attention is not supported as the source of useful information in these settings. Shifted quota is capture-dependent. Feature gradients enter the shared image-to-Gaussian optimization graph, so their effect on density statistics needs a separate intervention from feature-value or map-alignment controls.

Current-state quota equality is verified within each run; different final counts are expected after fields evolve independently. Forced screen splits and sampled parent statistics are in RESULTS.json; ancestry concentration is a distributional diagnostic, not proof of better geometry.

Counts in training_trace are logged before the AFTER_TRAIN_ITERATION density callback. A growth event recorded at step1100 is reflected in count1101; this is callback order, not a missing optimizer update.

## Missing evidence before a method claim

- AUTH94 stores growth counts and sampled parent geometry/ancestry, not every exact operation mask/RNG tape.
- H1 still needs an intervention prescribing topology history while leaving continuous optimization active.
- Source routing supports feature-to-growth coupling as a possibility; it does not show that coupling caused any specific quality failure.
- No generalization claim beyond this harness/random-initialized campus cohort.

Next: bounded R2 topology-replay pilot in PLAN.md. A fixed recorded history is a diagnostic oracle, not the proposed deployable remedy.
