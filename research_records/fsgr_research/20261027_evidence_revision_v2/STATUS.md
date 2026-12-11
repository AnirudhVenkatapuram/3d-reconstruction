# Evidence-led revision

Submitted 2026-10-27 under ml_at_uva. Canary 22073313; three-arm, one-at-a-time
300-update array 22073314 (requires successful canary); collector 22073315.
No new quality result is available at submission.

Arms: native Splatfacto continuation, normalized multi-layer VGGT feature loss
with a 0.1 RGB-gradient budget, and published WD-R objective adaptation.
All use the same t02 VGGT-pose reconstruction checkpoint at step 29999,
native Adam state, camera sequence and fixed black background. Gaussian
topology remains fixed. This pilot does not validate density control.

Selection: explicit five-image validation set; DreamSim open_clip_vitb32
0.2.1 plus PSNR/SSIM/LPIPS. The reconstruction training set contains all 100
images, including all five validation and all ten reporting-test images by
design. No reporting-test evaluator or reporting-test metric selection is
used. This is reconstruction evidence, not held-out generalization.

The source snapshot, protocol, external WD license and Python compatibility
change are hashed in spec.json. v1 was canceled while pending to improve
overlap reporting and collection audits; its artifacts are preserved.
The original activation-mode implementation remains the default.

Validation before submission: existing full FSGR suite passed after the
production changes; all 17 focused revision tests subsequently passed,
including real gsplat CPU clone/split operations, production-model guidance,
sparse VGGT output handling, gradient-budget invariants and per-view gates.
Python compilation, generated shell syntax and whitespace checks passed.
Pretrained VGG16 weights were downloaded from the official torchvision URL
and verified against the 397923af SHA-256 prefix.

Repository documentation:
github/jhapl-nerf/fsgr/docs/evidence_based_revision.md

Research status is provisional until canary/training/collection artifacts
pass audits. A positive discovery screen requires fresh-scene/base-seed
replication and external comparators before a paper claim.

## Completed single-option screen

All three 300-update arms completed successfully and all 30 matched-control integrity checks pass. Validation DreamSim: frozen=0.06367354, native=0.06854084, normalized/bounded VGGT=0.06870369, WD-R=0.09647716. Both learned options fail the fixed advancement gates. These are negative discovery results; neither is a publishable positive method result. See RESULTS.md, per_view.csv and human_review/index.html.

The user authorized continued option and combination experiments. Combination cohort ../20261027_evidence_combination_v1 reuses these hashed controls and tests WD-R+VGGT once, at the same update budget. GPU canary22076741, pilot22076742, report22076743, all ml_at_uva.
