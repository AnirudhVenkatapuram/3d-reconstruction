# User-directed GPU route diagnostic — 7 November 2026

Owner: master. Status: PASS_SYNTHETIC_REAL_RASTER_ONLY. No scientific fit or
held-out metric. The user explicitly asked for a GPU job after the previous
B1 recovery-cap stop; GOALS/PLAN record the narrow diagnostic exception.

Job 22632696 requested one A6000 under ml_at_uva and failed before rasterizing:
`ninja` was not on PATH. Preserve its result and 14-second allocation. One
versioned B2 infrastructure recovery, 22632806, added ns2/bin to PATH and used
a copied, separately hashed build cache. It completed 0:0 on NVIDIA RTX A6000
after 985 allocated seconds. Both jobs together cost 999 GPU-seconds, 0.2775
GPU-hours, charged to B2's four-hour correctness preparation and 324-hour
overall cap. The B2 recovery is consumed. CUDA rebuilding dominates the 16:25
allocation and cannot predict live FSGR fit time.

`local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/
gpu_route_diagnostic_20261107_v2/FINAL_RECEIPT_22632806.json` records source
hashes, accounting and limits. The real gsplat 1.4.0 rasterizer evaluated
three synthetic Gaussians with a proxy feature loss. C00/C10/C01/C11/CS
produced intended parameter-gradient grouping and saved selected ADC-statistic
sources; actual captured rasterizer absolute gradients matched ordinary backward.
This is not an FSGR Trainer/teacher, checkpoint restore, growth callback, real
scene, held-out quality or causal outcome. B1 remains incomplete; B2 scientific
fits, B3–B5 and the A1 improvement evaluation remain unreleased.

Next eligible work: reconcile the prior B1 CPU recovery deviation under user
direction and finish actual FSGR trainer integration/source and input locks;
then test teacher, state restoration, camera/guide binding, native/wrapper,
growth and runtime under applicable gates and remaining caps. Do not call this
synthetic pass a scientific result or a training-speed measurement. Check
squeue and sacct before any submission; the unrelated interactive session was
left untouched.
