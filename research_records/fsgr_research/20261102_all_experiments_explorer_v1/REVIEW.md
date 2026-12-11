# What merits further investigation?

Snapshot: 2026-11-02T18:12:45.106035+00:00. Read-only analysis; existing four held-out feature fits are still running.

## First priority: t04 shifted-quota allocation

Three-seed mean DreamSim is 0.371511, versus 0.391381 for matched native. It wins3/3 native seed means,3/3 against both native runs, and2/3 against all four native/disabled controls. Only22/45 individual seed/view pairs improve against the primary native. No all-view or significance claim.

| Seed | Native | Native repeat | Shifted quota | Difference vs native |
|---|---:|---:|---:|---:|
| 42 | 0.419996 | 0.401427 | 0.398072 | -0.021923 |
| 43 | 0.370224 | 0.420933 | 0.361683 | -0.008541 |
| 44 | 0.383924 | 0.374979 | 0.354777 | -0.029147 |

The same t02 branch wins1/3 native seed means and changes the mean 0.282032→0.292141 (worse). This is capture-dependent evidence, not a universally winning recipe. Shifted maps are placement controls; this does not establish aligned attention or semantic importance.

On t04, mean PSNR changes14.1296→14.1727, SSIM.44908→.44784, and LPIPS.63601→.63548. DreamSim gains therefore do not imply uniform metric gains. Mean absolute native-versus-native-repeat seed gap is.02607, compared with mean shifted-quota improvement.01987. This is descriptive repeat sensitivity, not an estimated significance threshold.

Next analysis: compare allocation events, population trajectories, parent locations, and exact-view artifacts with all controls; repeat the active branch and confirm across independent captures only under a new scoped experiment assignment. Do not immediately combine more modules.

## Provisional second lead: weighted L1 plus feature loss, dense seed42

DreamSim.041332 versus L1-only.047607, identical-recipe L1 repeat.163861, feature-only discovery.131483 and reused discovery-native.148918. The matching Full beta1e-5 discovery scored.228897. These are different optimization trajectories, not proof of a causal component gain. Large same-recipe variation and a single initial seed prevent a consistency claim. The held-out combination is still running; inspect it before deciding on additional replication.

Fresh dense feature-only seed43 scores.072658 versus native.164243 and native-repeat.146826, but disabled.047404 is better. Seed44 feature-only.170289 loses to native.049507 and repeat.047531. Thus the feature-only discovery is not a reliable three-seed dense improvement.

## Lower priority or unresolved

Neither aligned quota nor either threshold branch beats primary native in any of the three new t02 seed means. On t04, aligned quota and both threshold branches also lose all three primary-native means. The dense density+feature combination.257583 loses to reused native.148918. These results lower the priority of combining those tested settings without a specific new explanation.

## Completeness and interpretation

The explorer has799 metric-evaluation records and348 additional unscored training/canary/failure/plan rows. Distinct rescoring or base/final evaluations can refer to the same trained model; this is not a count of unique trained models.

228 scored variants lack an established native comparison. Their scores/settings remain visible but are not counted as wins or losses. Unknown historical metadata stays unknown. The seven three-initial-seed win groups in the matrix include controls and reused native references. Their existence does not establish one variant that wins across all protocols/captures/settings.

No metric scoring, rendering, training, cancellation or publication was performed. Current94-fit integrity checks are in INTEGRITY.json; full coverage and source hashes are in COVERAGE.json/SOURCES.json.
