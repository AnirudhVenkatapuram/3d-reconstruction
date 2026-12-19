# Experiment assessment — 27 October 2026

Original batch ended20October. Inspection found90complete Nerfacto cells,90Splatfacto runtime failures (missing native Ninja executable in production PATH),36t04COLMAP cells skipped due zero registered validation cameras despite3/30 scoring cameras being registered. No paper-study jobs remained active before recovery investigation.

The original smoke activated Conda; production invoked the same Python without putting that environment's native executables first in PATH. These90 failures are infrastructure errors and cannot support a scientific renderer-failure claim.

## Full-budget Nerfacto results on exact common targets

DreamSim lower is better. Mean ± sample standard deviation across three training seeds. Target cohorts are shared across all successful calibration/budget/track/seed conditions within each capture. t04 common support includes WRIVA/VGGT only.

| Capture | Calibration | Targets | Recreation | Renderer-held-out | Held-out minus recreation |
|---|---|---:|---:|---:|---:|
|t02|colmap|8/10|0.1929 ± 0.0323|0.3439 ± 0.0145|+0.1510|
|t02|vggt|8/10|0.2756 ± 0.0242|0.4127 ± 0.0137|+0.1371|
|t02|wriva|8/10|0.2401 ± 0.0110|0.4209 ± 0.0218|+0.1808|
|t04|vggt|30/30|0.6924 ± 0.0041|0.7140 ± 0.0094|+0.0216|
|t04|wriva|30/30|0.4865 ± 0.0160|0.5564 ± 0.0129|+0.0699|

## Scientific assessment

Promising descriptive findings: target inclusion has a measurable, calibration/capture-dependent effect on fitted versus held-out fidelity. VGGT registers all t04 images yet has much worse Nerfacto image fidelity than WRIVA. COLMAP's largest t04 component covers only3/30 designated targets. Registration, calibration disagreement, and rendering quality therefore need separate reporting.

The central calibration × representation claim remains untested: there are no completed full Splatfacto runs, no six-cell common-support tables, and no four-cell renderer-by-target-inclusion contrasts. Two captures provide only one-site evidence. Human-verified canonical labels and author metadata remain pending. The present material does not constitute a finished publishable benchmark.

Recovery must preserve all90 complete Nerfacto runs and original failures, repair exact batch/smoke PATH parity, verify beyond densification, and rerun only failed Splatfacto cells under ml_at_uva. The t04 empty-validation guard requires a separate setup audit; it does not mean SfM registered no target cameras.
