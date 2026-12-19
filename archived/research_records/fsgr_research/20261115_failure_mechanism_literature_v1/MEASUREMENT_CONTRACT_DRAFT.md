# Failure measurement contract — prospective draft v1

Owner: master. Date: 15 November 2026 local / 16 November UTC.
Status: CPU preparation; not a frozen scientific analysis or GPU release.

Preserve original tags/rows. Each new annotation separates four axes:

1. **Observed symptom:** detached-looking fragment, haze, false transparency,
   detail loss, duplicate/streak, texture replacement, reflection mismatch,
   scale-dependent aliasing, path-dependent popping, peripheral misregistration,
   radial brightness falloff, or color-channel displacement. Allow multiple
   symptoms and `unresolved`; no forced mutually exclusive root cause.
2. **Scene/content and location:** transient candidate, reflective candidate,
   transmissive candidate, repetitive/low-texture candidate; facade, text,
   near ground, far ground, sky, horizon, image periphery. These are descriptive
   attributes, not causal diagnoses.
3. **Candidate mechanism and evidence level:** untested, observationally
   compatible, selective intervention supported, or independently confirmed.
   Known mechanisms remain alternatives until measured in this case. Do not
   infer an off-surface primitive from a sharp shard in a single image.
4. **Protocol/task:** static-background recovery versus dynamic reconstruction;
   renderer RGB exposure, teacher RGB exposure and calibration RGB exposure;
   reconstruction versus heldout; discovery versus fresh confirmation; camera
   source/gauge, scale, implementation/version and actual run identity.

Required annotation fields: annotation ID; original row ID/hash; run/source/
checkpoint identity; scene/seed/arm/policy/protocol; view and region identity;
axes above; evidence references; rater ID/blinding status; uncertainty; missing
data reason. Preserve legacy severity separately. Do not invent metric values
or new severity cutoffs from old text descriptions.

Region masks for treatment comparisons must be specified without consulting
treatment renders. Use identical regions across arms and retain full-view
primary outcomes. Historical worst-view curation is discovery only; it cannot
estimate failure prevalence. Newly labeled old outputs remain retrospective.
Independent human ratings require a new annotation protocol and agreement
analysis; AI labels do not count as human judgments.

Measurements needed for particular claims:

| Claim | Required additional evidence |
|---|---|
| Off-surface geometry | Suitable independent depth/surface reference or controlled synthetic geometry, plus primitive visibility/contribution. |
| False transparency | Known opaque region and transmittance/controlled background intervention; separate genuine glass. |
| Sorting-related popping | Fixed camera trajectory and visibility/sorting evidence, beyond two unrelated stills. |
| Scale aliasing | Controlled focal-length/distance or image-sampling comparison with correct reference resampling. |
| Dynamic ghosting | Temporal/static scene evidence and explicit desired reconstruction target. |
| Peripheral calibration error | Audited camera/ray domain, resize/crop/distortion convention and suitable geometric reference. |
| Detail recovery | Reference-aligned full-view and fixed-region fidelity; sharpness alone is insufficient. |

For a proposed removal experiment, freeze the symptom endpoint, severity,
correct-content recovery, collateral failures, all secondary metrics and costs
before fresh outcomes. Use a cause-targeted intervention plus relevant known
remedy and sham/control where feasible. Report suppression on the tested domain;
do not imply universal removal. Hiding a symptom by smoothing, deletion or
hallucination is not established recovery.

First feasibility step: inventory available saved masks/threshold populations,
parent IDs, gradients, depth/alpha and camera history for core44/attention16.
Do not assume exact arrays exist because summary logs or assertions exist.
The draft becomes an analysis specification only after formulas, populations,
timing, sources, exact rows and missing-data handling are frozen in a child spec.
