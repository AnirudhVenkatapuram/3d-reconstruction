# Paper 1: CVPR 2027 workshop assessment

Assessed 28 October 2026. This is an internal positioning note, not a submission
or an acceptance prediction. Author information and human ratings remain pending.

Paper 1 is a plausible submission to a workshop covering outdoor reconstruction,
multi-view geometry, or reconstruction evaluation. Its present evidence supports
a **controlled diagnostic case study**, rather than a broad benchmark of outdoor
scenes. A new rendering algorithm is not necessary for this contribution; the
paper must make its experimental insight useful and distinguish it from prior
calibration/rendering comparisons.

## Venue and timing, verified from organizers

The [CVPR 2027 workshop call](https://cvpr.thecvf.com/Conferences/2027/CallForWorkshops)
lists workshops on 20–21 June 2027. The 4 November 2026 deadline is for **workshop
proposals**, not our paper. Individual workshop calls and paper deadlines must
be checked once selected; the call expects workshop websites by January 2027.
For archival papers, it lists accepted-author metadata on 29 March and
camera-ready submission on 23 April 2027. Do not infer our submission deadline
from those dates. The call and conference dates page differ slightly in the
presentation of workshop decisions; neither date is needed to submit our paper.

Historical topic matches, **not confirmed 2027 venues**, include the 2026
[Image Matching workshop](https://image-matching-workshop.github.io/),
[Urban Scene Modeling workshop](https://usm3d.github.io/), and
[Learning 3D with Multi-View Supervision workshop](https://3dmv.org/2026/).
The first two are particularly relevant to camera estimation and outdoor site
modeling, respectively. Check the actual 2027 scope and archival track before
choosing. A workshop abstract and an archival full paper have different purposes.

## Evidence already available

- All 216 intended renderer fits are scored and audited on A6000 GPUs: three
  calibration sources × two renderers × two captures × two exposure tracks ×
  three spatial support budgets × three seeds.
- The same targets support observed-view recreation and renderer-held-out
  evaluation. Target imagery remains available to camera estimation in both;
  the held-out track is therefore explicitly target-assisted calibration.
- Six-method common-target contrasts and full available-support quality are
  reported separately. COLMAP target coverage is 8/10 for t02 and 3/30 for t04.
- Splatfacto has lower DreamSim in 100/108 common-target renderer pairs. All
  eight exceptions occur in t04 renderer holdout. These are correlated fits at
  one site, not 108 independent observations or a population interaction test.
- Exact scored images are packaged for blinded review. The separate AI review
  is exploratory evidence; it is not a human annotation study.

These points are grounded in the current [manuscript](manuscript.tex),
[completion audit](COMPLETION_HARDWARE_AUDIT_20261028.md), and the all-A6000
effective manifest/summary referenced in [README.md](README.md).

## Changes needed for a convincing workshop paper

1. **Lead with a narrow diagnostic question.** Suggested title:
   *Calibration, Coverage, and Renderer Exposure in Outdoor Scene Reconstruction:
   A Controlled Case Study*. Ask whether favorable observed-view quality
   persists when the same target images are excluded from renderer fitting,
   and how registration coverage affects the apparent pipeline comparison.
   Do not promise a general interaction law that two captures cannot establish.
2. **State the information boundary visually.** A single pipeline diagram should
   show which RGB images camera estimation, renderer fitting, and scoring see.
   Keep recreation and target-assisted renderer holdout in separate tables or
   clearly separated panels. Images used in fitting are recreation targets,
   not evidence of unseen-view generalization.
3. **Put coverage beside every quality result.** In particular, COLMAP's three
   t04 targets cannot represent the whole 30-view task. Show the common-target
   comparison, the all-available WRIVA/VGGT results, and explicit denominators.
4. **Finish the human review or narrow the qualitative claim.** Use the blinded
   forms before revealing identities or scores. Report visible symptoms with
   examples and rating denominators. A method-specific prevalence claim needs
   verified labels; an illustrative failure analysis can make a smaller claim.
5. **Make the distinction from close work explicit.** NVS-HO already uses
   COLMAP/VGGT × Nerfacto/Splatfacto; Meza et al. already evaluate calibration
   through downstream rendering. Mind the Gap already investigates spatial
   holdout and representation rankings. Our useful combination is fixed-target
   exposure comparison, spatial nested support, and the separation of coverage
   from conditional fidelity in this outdoor setting. See the
   [literature review](literature_review.md); dataset choice alone is insufficient.
6. **Replace the long technical-report layout with a focused paper.** Follow the
   eventual workshop's 2027 format and page limit. Keep one protocol diagram,
   one coverage/quality table, one exposure/budget contrast figure, and one
   verified failure panel in the main text. Move the full 216-cell table,
   infrastructure history, configuration details, and historical pilot results
   to supplementary material. The existing 20-page article is a working report.

## Highest-value extra experiment

Adding an independent site is the strongest way to support broader claims.
The current local inventory establishes one site only; do not relabel two
trajectories or different buildings in one capture as independent-site replication.
An added site's exact workload depends on its available RGB/camera data; do not
fabricate an extra-site result from the current exports.

If additional data remain unavailable, keep the case-study scope. A focused
calibration ablation is more informative than blindly expanding the whole grid:
freeze full-pool calibration while reducing renderer support, then compare with
the current per-budget calibration. This would isolate the role of changing
camera-estimator support more directly. It is **not yet a completed experiment**.
A strict renderer-training-only calibration condition would separately test
target assistance; it needs a declared way to register/evaluate new target cameras.

Do not treat extra jobs as a prerequisite for every workshop. For the narrow
case-study version, the immediate work is human verification, sharper analysis,
and compression of evidence already collected. For broad outdoor benchmark or
causal claims, additional independent data/controls are necessary.

## Suggested main-paper order

1. Problem and closest-work distinction.
2. Exposure diagram, fixed targets, spatial support protocol, and controls.
3. Coverage-aware quality and seed variation, separated by capture/track.
4. Same-target exposure and support sensitivity; descriptive contrast estimates.
5. Verified failure examples, limitations, and reproducible artifacts.

FSGR stays outside this paper's 3×2 factorial table. Its current research
outcome does not determine whether Paper 1 is publishable.
