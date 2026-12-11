# Specific failure-view register

Owner: master. Date:21November2026. Status: baseline-only register complete;
new component comparisons pending endpoint completion. No new training runs.

User requests specific t02/t04 views with specific failures to assess published
modifications. Deliverables at
`local_artifacts/fsgr_research/20261121_failure_view_register_v1/`:
VIEW_FAILURE_REGISTER.tsv, REGIONS.json, SOURCE_VIEWS.json,
HISTORICAL_CROSSWALK.json, VALIDATION.json and comparison/crop review panels.

All5t02 and15t04 current validation views were visually inspected using only
historical core44 native seed42 map-off predictions and references.27regions
record symptoms, exact crops, source image hashes and content-preserving repair
criteria. Includes3lower-damage controls. AI observations only, no human ratings,
causal diagnosis, off-surface verification or transmittance evidence. Reference
person absent in t02image000050 is flagged as a static/dynamic target conflict.
No new treatment predictions were inspected to choose views/regions.

Selection occurred after the12component fits were launched; it is secondary
baseline-selected discovery analysis, not original preregistration. Original
full-view and fixed3x3 analyses remain unchanged. Every region is retained across
all methods/seeds; no outcome-selected crops. No test image was inspected or
rendered. Historical taxonomy examples are documented t02 cases;10of11unique
stems now map to training by stem, image000090 maps to test. Cross-protocol raw
identity was not audited, so tags are not silently transferred to new runs.

Current full array23292600 all12running at this update; collector23292601 follows
afterany. New fixed-ROI scorer23293553 follows collector afterany and reads only
validated outputs, retaining gaps. Scoring is1A6000x15min maximum, no training or
new renderer/teacher exposure. It produces REGION_RESULTS.json with cropDreamSim,
8bitPSNR,reference-gradient error,outside-ROI MAE and paired component-minus-native
contrasts. It cannot automatically conclude artifact removal. More convincing
repair requires reference content recovery and preservation of unaffected areas.

Budget: first smoke610GPU seconds, fresh-process evaluations292GPU seconds;
full12fits max24GPUh and this scorer max0.25GPUh -> total ceiling24.501GPUh,
within frozen26GPUh scope. Actual failures/accounting remain included. No extra
seed, rerun, percentage, external fit or other paper pipeline released. Account
ml_at_uva, paired RTX A6000, no internal concurrency/array throttle.

Next: inspect full/collector/scorer accounting, validate REGION_RESULTS and create
all-arm same-crop comparisons. Keep visual outcomes separate from score changes;
do not label geometry or opacity causes from appearance alone. Do not claim all
taxonomy categories are validated: specular/glass and peripheral-depth causes
are not established by this register. Publication goal remains unmet.
