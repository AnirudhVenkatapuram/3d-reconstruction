# Combination experiment

Submitted under ml_at_uva: canary22076741, pilot22076742, report22076743. Only the WD-R+normalized VGGT arm is trained; three single-option controls are reused with hashed provenance. All start from the identical t02 VGGT-pose reconstruction checkpoint, same 300-update sequence and native Adam state. This is fixed-topology validation-only discovery, with intended reconstruction train/reporting overlap. The VGGT RGB-gradient budget remains relative to native photometric loss, independent of WD-R magnitude.

Both individual learned losses failed on this base. The combination was planned before their final outcomes and is retained as one complementarity diagnostic, not a parameter sweep. If it fails, the next bounded experiment is a 0.1 learning-rate factor for native and the best of the tested losses; all other settings stay fixed. The factors, gates and reporting-test policy are not selected from reporting metrics.

## Completed combination

All40 matched-control integrity checks pass. Combined validation DreamSim0.09577831 versus WD-R0.09647716, VGGT-only0.06870369, native0.06854084, frozen0.06367354. The combination beats WD-R on all five views (~0.724% mean improvement) but fails against VGGT/native/frozen. Descriptive interaction contrast=-0.00086170; no significance or method-quality claim. See RESULTS.md, RESULTS.json, per_view.csv and human_review/index.html.

Automatic follow-up selected residual/VGGT as the least-bad learned option for the planned0.1 LR-factor control. That cohort is ../20261027_evidence_cycle_v1/stability_lr01. User subsequently explicitly requested continued research until improvement and approved use of3D diagnostics. The finite controller is one cycle, not an overall instruction to stop research. A separate camera-alignment probe and matched RGB/depth/opacity sweeps are active.
