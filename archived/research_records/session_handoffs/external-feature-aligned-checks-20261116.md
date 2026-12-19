# Master continuation — IN_PROGRESS


> **Continuation16November2026:** All12 native prefix restoration checks pass.
> Train-only four-view context membership audit passes all6 scenes at
> external_feature_check_20261116_v2/CONTEXT_AUDIT.json (no teacher extraction
> claim). External live-Fsgr one-step correctness job23021889 submitted for
> playroom seed42 first; remaining scenes await this check. Scope deliberately
> excludes route adapter and actual attention-map extraction. Budget30min per
> scene,3GPUh for6; source v1 empty interrupted directory preserved.
> Aligned callback equivalence array23021903 (C00,C11,t04seed42) clones actual
> pre-growth parameters/optimizer/state and replays historical vs instrumented
> callback with identical RNG; max4GPUh total. This tests growth-callback identity,
> not all-step accumulation equivalence. No new full fits or B4 outcomes released.

Next: inspect receipts and errors of23021889/23021903. Pass is scoped only; extend scenes after first feature step passes. Need full route/map integration and source/accumulation reconciliation before any confirmation.


> **Diagnostic results16November2026:** Aligned callback equivalence23021903
> passed exactly for C00/C11 at step1100:6 parameter groups,6 optimizer groups,
> 9 strategy entries and ending RNG. Does not prove preceding accumulation or
> complete trajectories equivalent. External feature check23021889 failed in
> AFTER_TRAIN_ITERATION ADC with CPU strategy buffers vs CUDA gradients. This
> narrows all12 prior restore passes to values/first forward, not continuation.
> Versioned v3 recovery23022745 moves only strategy tensors to model device after
> digest checks, separate output root; original failure preserved. No B4 release.


> External live-feature recovery23022745 PASS_LIVE_FEATURE_STEP_ONLY for playroom seed42: actual step1001 including ADC accumulation, frozen teacher, finite feature objective, nonzero gradients in all6 Gaussian groups. Scope excludes route adapter/four-view map/heldout scoring. Remaining five seed42 scenes submitted as23022779 with no array throttle, same frozen v3 worker and existing budget. Full integration and scientific confirmation remain gated.


> **Completion16November2026:** External live-feature checks23022745 and
> 23022779 all6 seed42 scenes PASS_LIVE_FEATURE_STEP_ONLY: finite losses, frozen
> teacher, nonzero gradients in all6 Gaussian groups, actual step1001 continuation.
> Scope still excludes selective route adapter and four-view attention maps.
> Seed43 permuted repeat23010867 both COMPLETED; training/scoring receipts present.
> Preliminary repeated C11-C00: DreamSim+.040909 (original+.006083),
> PSNR-.3147dB,SSIM+.000869,LPIPS+.021704. Original PSNR/LPIPS benefits do not
> repeat. Full repeat endpoint hash audit still required before final validation.
> No independent confirmation outcomes or publication-ready causal mechanism.
