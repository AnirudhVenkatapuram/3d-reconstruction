# Attribute interventions on the continued scene

The completed continuation controls show a large validation gap: full native Splatfacto 0.06198 (native random background) or 0.06236 (matched fixed background), versus ordinary frozen-geometry full-SH fitting 0.07370 and bounded appearance adaptation 0.07462. This rejects a quality-advance claim for the tested appearance-only adapters.

Before constructing another architecture, identify which attribute changes account for the gap. Use the fixed-background continuation at step 30599, so its training background matches the frozen-geometry controls. Gaussian count and identity ordering remain unchanged after native densification stopped.

Render seven relevant states: original base; base with only continued SH colors; only continued opacity; only continued scales/quaternions; only continued means; all continued geometry/opacity with original colors; all continued attributes. The last state must reproduce the saved full native reference within 0.001 dB PSNR and 0.0001 DreamSim per view. A unit test verifies selected-only changes, non-aliasing and rejection of topology mismatches.

These are post-hoc interventions, not separately optimized ablations or an additive causal decomposition. Jointly optimized attributes can interact; a failed isolated swap does not show that attribute is useless. The experiment identifies candidates for actual controlled retraining.

All original reconstruction views and split semantics remain unchanged. Compare on validation; test views are reported without selecting a direction by their scores. No extra optimization is run. Source checkpoint and source code are pinned in spec.json. Slurm account ml_at_uva; A6000/A40 production GPUs are allowed. There is no automatic expansion or positive architecture claim.
