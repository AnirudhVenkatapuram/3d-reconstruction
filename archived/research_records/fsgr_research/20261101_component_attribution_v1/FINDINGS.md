# 1 November2026: component attribution and VGGT-pose comparison

All78 preceding final30k fits and final collector have now completed successfully. No pending endpoints remain in that batch. New attribution tests are a separate campaign.

## Completed feature and image-budget block

Whole validation DreamSim, seed42 (lower better):

| Protocol/train images | Native | Disabled | Feature1e-6 | Feature1e-5 | Full1e-6 | Full1e-5 | Full beta0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense/100 |.148918|.159878|.186851|.131483|.204712|.228897|.304077|
| Heldout/85 |.267265|.310038|.345402|.310540|.300049|.358219|.389878|
| Heldout/43 |.303956|.303334|.302607|not run|.344671|not run|.364428|
| Heldout/22 |.356147|.351704|.362899|not run|.366969|not run|.368621|

Dense feature1e-5 wins061 and worsens the other4 views. At43 images feature1e-6 improves native by.001349 and disabled by.000727: a small one-seed difference, not a demonstrated image-efficiency or equivalence result. Full loses to native in every completed setting. Neither tested feature weight wins against native at heldout85 or22.

## Does FSGR beat VGGT+3DGS?

Here3DGS means native Nerfstudio Splatfacto using VGGT camera poses, random50k initialization,30k updates and A6000. Twelve saved checkpoints were evaluated read-only on exactly the same5/15 Paper2 validation identities. Old Paper1 test means were not used as validation references.

| Capture/protocol/cohort | WRIVA native | WRIVA FSGR variant | VGGT-pose native | Seeds |
|---|---:|---:|---:|---:|
| t02 heldout, error quota |.306935|.277644|.324725|3|
| t02 heldout, shifted quota |.306935|.271641|.324725|3|
| t04 heldout, shifted attention×error without dropout |.406395|.396632|.639799|3|
| t02 dense, feature1e-5 discovery |.148918|.131483|.120985|1|

Those heldout variants beat VGGT-pose native in mean DreamSim, but WRIVA-pose native also beats it. The pipeline gap cannot all be credited to FSGR. The recent dense feature-only winner loses to VGGT-pose native on its matched seed/views. Every eligible variant/control and negative comparison remains in all_pipeline_comparisons.csv. These representative rows are not a universal winner claim. The earlier dense attention×error block gives.076885 vs VGGT.078129 while its native WRIVA.042889 is better still; do not pool different native blocks.

Pose sources and calibration exposure differ. Paper1 VGGT calibration uses support plus validation/reporting RGB to estimate cameras in both tracks; renderer heldout fitting excludes those RGB. FSGR's heldout teacher contexts use actual training RGB only. This is a whole-pipeline comparison, not a pure guidance effect, strictly training-only pose estimation, original-3DGS-code benchmark or VGGT point-cloud seeding. All current selection metrics remain validation-only.

## New tests submitted

60 shared-native-state growth forks across t02/t04: actual native/repeat, disabled/repeat, uniform/error/aligned/shifted quotas and aligned/shifted thresholds, with dropout off. Complete-state, first RGB AND loss, class/mask/count correctness gates through5000 precede full30k fits. Uniform quota reproduces native current-state selection mathematically; its mean gap cannot demonstrate learned guide information.

32 interaction/replication fits: fill L1+feature and density+feature pairs with zero-feature component repeats in seed42, both protocols; replicate locked feature-only beta1e-5 at43/44 with native/native-repeat/disabled/disabled-repeat, both protocols. Weights1e-5/1/2 are fixed before new scores. Two extra live-feature-graph controls zero the actual feature gradient after raw checks, separating feature signal from custom loss-path/teacher-compute effects. No best-seed filtering or automatic positive claim. Sources/specs/inputs are pinned; all GPU jobs use ml_at_uva/A6000 and the common5M resource abort.

## AI visual inspection (unblinded, not human ratings)

t02heldout055: both pose pipelines' native renders have strong streaks/veils; selected quota outputs expose more building but remain distorted. Dense061: feature1e-5 is sharp while VGGT native, WRIVA native and Full1e-6 are blurred. Dense055: feature1e-5 is badly blurred while VGGT-native is relatively clear. t04heldout006: all pipelines heavily fragment;159: all recognizable, with more distorted surfaces/markings in VGGT-native in the inspected seed42 panel. These examples do not establish geometric accuracy or independent human benefit. Human ratings of earlier outputs are not assigned to new models.
