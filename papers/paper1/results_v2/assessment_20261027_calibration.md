# Calibration coverage and empty-validation assessment — 27 October 2026

**t04 COLMAP produced usable partial reconstructions. Its 36 renderer cells were skipped by our validation guard, not by a complete absence of estimated cameras.** Sparse registration coverage is a genuine remaining limitation, distinct from this execution error. No new calibration jobs or camera modifications were made for this assessment.

## What exists

| Non-evaluation pool budget | Available calibration images | Selected component | Reconstruction training | Held-out training | Registered validation | Registered scoring / designated |
|---|---:|---:|---:|---:|---:|---:|
| 100% | 300 | 47 | 47 | 44 | 0 / 15 | 3 / 30 |
| 90% | 275 | 45 | 45 | 42 | 0 / 15 | 3 / 30 |
| 75% | 237 | 35 | 35 | 32 | 0 / 15 | 3 / 30 |

The same three designated targets are registered at every budget:

- `images/image_000007.png`
- `images/image_000210.png`
- `images/image_000236.png`

All three are also present in WRIVA and VGGT scoring sets at every budget. A matched comparison across calibration sources can therefore score these three identities without inventing cameras. Its conditional quality must always be accompanied by COLMAP's **3/30 = 10% target coverage**. Comparing this conditional mean directly with another method's 30-view mean is invalid.

The calibration directories contain `calibration_complete.json`, raw camera exports, aligned estimated transforms, and coverage ledgers. Each calibration has a positive-scale, full-rank support-only Sim(3) alignment, using 44/42/32 non-evaluation cameras. Held-out training excludes all three scored images; reconstruction training includes them by design. These split facts do not depend on renderer seed, so three renderer seeds are feasible for each of the six budget/track packs. Seeds replicate fitting stochasticity, not independent scenes or new target views.

## Largest-component policy and actual registration loss

The incremental mapper returned multiple sparse models. Directly reading the saved COLMAP models gives:

| Budget | Component sizes | Unique registered images across returned models | Scored views across all returned models | Validation across all returned models |
|---|---|---:|---:|---:|
| 100% | 47, 26, 11 | 84 | 6 / 30 | 0 / 15 |
| 90% | 45, 25, 11 | 79 | 6 / 30 | 0 / 15 |
| 75% | 35, 18, 11 | 64 | 6 / 30 | 0 / 15 |

Some returned models share image identities, so summing component sizes overstates unique coverage at 90%. Runtime model-dictionary keys and saved directory ordering are not interchangeable; camera membership and sizes establish the selected component.

The declared largest-component policy discards three otherwise registered scoring cameras in smaller components: `image_000056`, `image_000157`, and `image_000196`. Thus selected-component coverage depends partly on an explicit pipeline choice. This does not explain away the sparse result: even the union of returned models covers only six scoring views and no validation views. Merging independent models with separate reference alignments would change the calibration protocol and introduce additional alignment choices. It is outside this minimal repair.

The full-budget database contains SIFT features for all 15 validation images: minimum 136, median 842, maximum 2,606. Thirteen have at least one geometrically verified pair with at least 15 correspondences. Their absence from returned reconstructions is therefore not caused by missing RGBs, empty SIFT extraction, or deliberate exclusion of validation inputs. Exact failure causes beyond the recorded matching/mapping decisions have not been established; feature/matching statistics alone cannot prove a particular geometric cause.

## The execution guard was too strict

`paper1_v2_calibrate.py` sets `runnable = all(train, val, test)`. The production worker trusts this flag and records `calibration_failed` before training. The runner additionally rejects an explicit empty `val_filenames` list. Those guards unnecessarily require validation images even though the protocol selects a fixed final checkpoint and disables periodic validation.

Installed Nerfstudio explicitly permits this case:

- The base data manager initializes evaluation machinery only when the evaluation dataset is nonempty.
- The trainer checks evaluation-dataset truthiness before calling validation, with the source comment “Do not perform evaluation if there are no validation images.”
- CPU construction of the actual t04 data parsers and datasets succeeded with train/validation/test counts **44/0/3**, **42/0/3**, and **32/0/3**.
- Both the Vanilla data manager used by Nerfacto and the FullImage data manager used by Splatfacto initialized on CPU for both 75% tracks, retaining `test_mode='val'`, a genuinely empty validation dataset, and unchanged train identities.

No substitute validation frames, reused test-as-validation split, or target gradients are needed. The minimal repair changes only the requirement that validation be nonempty. Explicit split declarations and nonempty training/scoring sets remain mandatory. Held-out target exclusion remains enforced.

## Versioned recovery and verification

The historical runner and calibration artifacts remain unchanged. New `paper1_v2_run_empty_val.py` is byte-identical to the original frozen runner except for its explicit-empty-validation guard. Its SHA-256 is `e8479a1e104da25b9d6e1e1211763f6b5612e314b9648e2ccb34dbd10aae77ea`. All six actual-pack preflights passed. Three regression tests passed, confirming that missing explicit validation, empty training/scoring sets, and held-out target overlap still fail.

`experiment_manifest_v2_t04_empty_val_recovery_20261027.json` defines the same 36 scientific cells: two tracks × three budgets × two renderers × three seeds, each at 30,000 iterations, with original cell IDs, original 30 designated scoring identities, and preserved original-output references. New outputs use `/scratch/qzf7nj/wriva/paper1_v2/training/20261027_t04_colmap_empty_val_v1`. The actual scoring subset remains three views. The manifest pins runner, estimated-transform, calibration, evaluator, and metric-script hashes.

Bounded Nerfacto smoke **22068820** completed 700 iterations and all four metrics on the three true held-out targets. Its outputs are execution evidence and are excluded from scientific 30,000-iteration results. Formal verification checks target exclusion, canonical ground-truth pixels, exact metric identities/hashes, native backend, scientific controls and package/source identity against the original WRIVA reference run.

The durable recovery plan is in `t04_empty_val_recovery_execution_20261027.json`:

| Job | ID | Gate / scope |
|---|---|---|
| Empty-validation Nerfacto smoke | 22068820 | 700 iterations; completed |
| Global Splat smoke verifier | 22068652 | Passed; shared native build/runtime gate |
| Empty-validation smoke verifier | 22069061 | After both smoke dependencies terminate |
| Full canaries | 22069062 | Splatfacto reconstruction 100%, Nerfacto held-out 75%, seed 42; after verified smoke |
| Canary verifier | 22069063 | Full checkpoint, initialization, controls, four metrics, three exact target pixels |
| Remaining 34 cells | 22069064 | After verified canaries; concurrency two |
| Failure guards | 22069065 / 22069066 | Cancel downstream training if smoke/canary verification fails |

All new jobs use `ml_at_uva`, with explicit invalid-dependency handling and versioned outputs. At most two of these renderer tasks run concurrently, alongside the separate Splat repair's concurrency six. This assessment does not claim that the 36 full experiments have finished merely because they are scheduled.

## Implications for the paper

The calibration-failure label should be corrected in status reporting to **`skipped_validation_guard`** for the historical 36 cells. Registration coverage remains a legitimate measured pipeline failure and should be reported separately from conditional render quality.

WRIVA-relative support alignment RMSE is 1.86 m, 1.88 m, and 11.69 m at the three budgets. On the three registered targets, mean WRIVA-relative orientation disagreement is approximately 2.28°, 2.84°, and 134.77°. These are reference-calibration discrepancies, not independently measured ground-truth errors. They flag a particularly poor 75% calibration result without establishing a unique cause.

Nominal spatial subsets are nested, but realized COLMAP support is not strictly nested: two support frames (`image_000086`, `image_000206`) register at 90% but not at 100%. Consequently, its budget effects include registration changes as well as renderer fitting. Report nominal and realized support together.

Completing this repair enables an honest partial-coverage t04 factorial comparison. It does not establish strong cross-scene generalization: t02 and t04 are captures of the same site, and t04 COLMAP contributes only three conditional scoring views. A paper can present a controlled site-level case study with registration coverage and matched-view failure analysis; broad benchmark claims require additional independent-site evidence. Renderer seed replication and repaired validation plumbing cannot substitute for that evidence.

Machine-readable evidence: `assessment_20261027_calibration.json` and `assessment_20261027_empty_val_cpu.json`. This audit did not launch new SfM variants, merge components, alter poses, or alter historical metrics.
