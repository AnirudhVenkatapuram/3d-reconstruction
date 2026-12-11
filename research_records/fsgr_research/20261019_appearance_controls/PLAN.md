# Appearance continuation controls

The previous shared spatial field failed its validation quality/capacity gate. No replication was launched. The remaining useful observation is that dense appearance adaptation improves reconstruction DreamSim relative to a completed Splatfacto checkpoint. This study tests whether that gain is architectural or ordinary additional optimization.

## Matched inputs

All branches start from the same step-29999 checkpoint, use 600 extra updates and the same explicit seed-42 camera order. The intended reconstruction view overlap is retained. Validation stems 086–090 are used for comparisons; test stems 091–100 are reported without selecting configurations. The bounded dense-photo branch and the no-change baseline are reused from the completed source snapshot, with original provenance.

## Controls

1. Bounded degree-1 per-Gaussian residual: existing dense control, epsilon 0.05.
2. Bounded degree-0 per-Gaussian residual: four times fewer trainable coefficients; all other adapter settings unchanged.
3. Linear degree-1 residual: same initial Jacobian epsilon, learning rate, optimizer and coefficients, but no tanh bound. Report image changes without imposing the bounded branch's certificate.
4. Ordinary full degree-3 SH appearance optimization with frozen geometry. Restart Adam using the base config's original DC and AC learning rates. This replaces the original SH appearance rather than storing a second residual representation.
5. Native full Splatfacto continuation with loaded Adam moments, counters, learning rates and schedulers. Preserve the original native random training background.
6. Native full continuation with the same fixed background as the adapter controls, to isolate the background confound. All other native settings are retained.

The installed Trainer interprets max_num_iterations as extra updates after a loaded checkpoint. It is set to 600, so resumed steps are 30000–30599. Periodic evaluation/saving is disabled during these 600 steps; final checkpoints and common metrics are retained in new output directories.

## Resume integrity

The installed Splatfacto loader replaces Gaussian Parameter objects after native Trainer constructs optimizers. The control repairs optimizer references while preserving optimizer objects and their loaded state, so callbacks and schedulers retain valid references. Tests verify that loaded Adam moments/counters survive and the replaced parameters update. The GPU run records rebound groups, initial/final optimizer state summaries, geometry hashes, reference renderer parity, final step and per-view image changes.

## Timing and interpretation

Native timing includes a sum of train_iteration calls and a separate full training wall time including native checkpoint saving. Adapter timings from the previous cohort cover their optimization loop. They are not perfectly identical timing scopes; use them diagnostically, not as a precise system speedup claim. Report GPU peak memory, trainable parameter counts and deployment storage conventions explicitly.

This is a diagnostic control study, with no automatic replication or novelty claim. If ordinary continuation matches or beats the adapter, a comparison against the frozen base alone is insufficient evidence of a new architecture's value. Any follow-up direction must use the strongest relevant control.
