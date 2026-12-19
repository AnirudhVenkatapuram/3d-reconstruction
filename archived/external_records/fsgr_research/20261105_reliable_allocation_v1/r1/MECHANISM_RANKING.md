# R1 hypothesis ranking and boundaries

1. H1: adaptive topology selection amplifies small continuous differences.
   Best-supported next test. Full restored state/first RGB/loss and camera sequences
   match, yet all six native-repeat cases diverge within several updates and show
   a population difference after the first refinement. This is observational evidence
   for a mediation experiment, not proof that topology causes poor held-out quality.
   R2 prescribes exact history without changing native photometric optimization.
2. H3: feature gradients affect continuous appearance and subsequent growth jointly.
   Plausible source-path mechanism. Frozen feature loss and photometric losses
   backpropagate through one shared renderer graph; native screen-gradient statistics
   subsequently guide growth. Feature-only seed43 benefits but results are mixed.
   Existing endpoint and zero-feature controls do not causally isolate the two paths.
3. H2: spatial alignment of VGGT attention is the informative allocation signal.
   Current cohort does not support this explanation: aligned quota/threshold variants
   lose matched native means, while a shifted quota has capture-dependent benefit.
   Native sensitivity limits attributing all shifts to meaningful semantic guidance.

Uniform current-state quota reproduces the native candidate mask exactly in its
own state. It does not force independent runs to follow the same optimization
trajectory or produce identical final populations. The old equality control is
therefore useful but cannot substitute for R2's exact-history intervention.

Retrospective tail measurements in RESULTS.json are discovery diagnostics. The
new prospective tail endpoint is locked for later pilots, not a replacement for
unfavorable historical whole-image DreamSim results.

R1 disposition: PASS_TO_R2; no new method, geometry claim, or significance claim.
