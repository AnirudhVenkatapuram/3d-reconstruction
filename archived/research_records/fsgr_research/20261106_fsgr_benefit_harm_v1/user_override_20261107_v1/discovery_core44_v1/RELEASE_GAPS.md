# Scientific release gaps — core44

1. The draft worker is an intentional hard stop. Implement a versioned merged
   trainer that runs exactly the requested task row, settings and route/map
   callbacks. Pin and audit all input source, environment, split, seed, output,
   initial state, camera queue, training-only teacher context and map guide hashes.
2. Integrate teacher-excluded serializer with sidecar, optimizer/scheduler/
   scaler/RNG/camera state, teacher reattachment and verify actual new-process
   resume and independent renderer/evaluation load. Record actual sizes and
   filesystem/user quota rather than assuming an upper bound.
3. Integrate separately pinned float metrics and open_clip_vitb32 DreamSim,
   per-view IDs and scores, mean, predeclared worst-20% aggregate, exact final
   step and fail-closed incomplete score handling. Validate on real split and
   provenance without accessing reporting test outcomes.
4. Verify full-state map-off same-state routes and map-on native callback to
   a real step1100 growth event; one-step map accumulation is not a growth
   test. Verify static histogram/range and threshold semantics; disclose mean
   threshold shift. Freeze exact statistical comparisons before outcomes.
5. Establish global project-wide %16 throttle including scoring/probes and
   account for each task; do not prequeue afterany dependent science purely on
   job completion. Check queue, sacct and hashes just before any submission.

The user authorized submission only once specified parity and integration checks
pass. These requirements operationalize an accurately conducted experiment;
no quality-based rerun, threshold tuning or favorable seed selection is allowed.
