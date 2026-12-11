# Attention research update: five held-out endpoints

Snapshot: 2026-10-28T20:11:13.523665+00:00. This is an unblinded AI review and validation-guided research update. No independent human region ratings or confirmatory crop metric results are claimed.

The snapshot contains30/30 recreation endpoints and5/18 held-out endpoints. All held-out results below are seed42, final30k, WRIVA cameras and85 training RGB images. All15 validation/reporting target RGB images are excluded from student and teacher training. Only the five validation-designated targets are scored.

| Method | DreamSim ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | Train seconds |
|---|---:|---:|---:|---:|---:|---:|
| native | 0.335888 | 14.743 | 0.3528 | 0.5564 | 1,243,514 | 839 |
| disabled | 0.288301 | 15.206 | 0.3624 | 0.5409 | 1,358,886 | 858 |
| attention_adc | 0.262696 | 15.197 | 0.3622 | 0.5367 | 1,490,558 | 1017 |
| error_adc | 0.334202 | 14.148 | 0.3517 | 0.5618 | 1,290,217 | 1142 |
| attention_error_adc | 0.268022 | 15.376 | 0.3660 | 0.5332 | 1,348,354 | 1144 |

## All five validation views

| View | Native | Disabled | Attention | Error only | Attention × error |
|---|---:|---:|---:|---:|---:|
| image_000020 | 0.13802 | 0.16089 | 0.15596 | 0.15232 | 0.12444 |
| image_000050 | 0.42012 | 0.41709 | 0.39021 | 0.39694 | 0.35985 |
| image_000055 | 0.52619 | 0.31364 | 0.21550 | 0.56770 | 0.24912 |
| image_000061 | 0.38037 | 0.36313 | 0.38136 | 0.35858 | 0.40678 |
| image_000076 | 0.21474 | 0.18674 | 0.17044 | 0.19547 | 0.19993 |

## What changed and what the images support

Attention×error is now complete at DreamSim0.268022, better than error-only0.334202, native0.335888 and disabled0.288301 in this seed. Static attention remains slightly better in DreamSim at0.262696. Attention×error improves PSNR/SSIM/LPIPS over disabled in this seed, whereas static attention has small PSNR/SSIM losses against disabled.

The combination is complementary rather than uniformly superior: it improves views020/050 over static attention and worsens055/061/076. Both attention variants leave image055’s entrance far less obscured than native or error-only. The error-only image has a large gray obstruction over the distant entrance. The combination preserves more recognizable car structure than the static-attention example, although blur and streaking remain. This is a qualitative observation; we have not demonstrated physically accurate high-frequency reconstruction.

Attention×error uses1,348,354 primitives, slightly fewer than disabled1,358,886 and more than native1,243,514. Static attention uses1,490,558. Counts and runtime remain part of the result; there is no equal-capacity/equal-compute claim. Image055 still dominates the static-attention mean gain. Additional seeds and shifted/template/uniform controls are needed.

The existing reference-only structural crop definitions are retained verbatim from the earlier snapshot. They were selected by an AI after reading whole-image scores, before opening the first held-out predictions; they are exploratory visual aids. Allfive target views and pending arms remain in the viewer. No favorable crops were substituted for the update.

## New six-arm follow-up submitted

- Static shifted attention0.25: check spatial placement.
- Matched-context magnitude0.25: check whether actual attention helps over activation magnitude.
- Constant0.5 guide with density strength0.25: check generic threshold reduction and growth.
- Mean of the other84 training attention maps, reranked, strength0.25: check a shared spatial template. This excludes the current map, not its RGB from other teacher contexts.
- Genuine attention at density strength0.125 and0.5: halve/double the existing0.25 strength.

Allsix arms × seeds42/43/44 are fixed at30k updates, yielding18 new full runs after six correctness canaries. Jobs use ml_at_uva/A6000. Canary22123408 and all-pass controller22123410 are submitted; one GPU canary passed at this check. The controller releases all18 full fits only after allsix pass. It then collects both new and original reference experiments, retaining missing/failure rows. Native/disabled/attention0.25 references are reused by prespecified experiment/seed identity, not by their quality.

Forty-eight focused tests passed, including eight new placement/strength checks. Preparation also verified all82 inherited frozen source files are unchanged. The existing native initial state is required by the GPU release gate. The new controls use training RGB only; reporting targets remain unscored. No automatic method promotion is configured.

## Remaining evidence

The other original held-out seeds and negative control are still completing or queued. The completed recreation study retains its negative result versus native: three-seed mean DreamSim native0.042889, static attention0.139781, error-only0.108212, attention×error0.076885. Observed-view scores are not held-out evidence.

GPU scheduling was adjusted administratively: the original held-out array now permits6 concurrent jobs and requests onehour per remaining task, based on measured~15–22minute fits. Original receipts and scientific sources are preserved; scheduler events are separately recorded. The new follow-up retains three concurrent full jobs. No iterations, training views, evaluation targets or quality stopping rules changed.

No broad FSGR improvement, statistical significance, or independent important-region benefit is established yet. Any promising validation-selected configuration requires locked-method confirmation on additional data. A literature-grounded dropout/regularization branch is recorded separately as a future possibility; it has not been implemented or run in this follow-up.


## Later status update

2026-10-28T20:22:16.587430+00:00

7/18 original held-out endpoints now complete. The HTML snapshot remains30recreation+5heldout endpoints; additional exact metric records are in LATEST_STATUS.json.

- Seed42 `shifted_attention_error_adc`: DreamSim0.302397.

- Seed43 `native`: DreamSim0.299166.

In seed42, genuine attention×error0.268022 improves on shifted attention×error0.302397 as well as native/disabled/error-only. This is a placement-control result in one seed, not a replicated mechanism claim.


Follow-up release update: allsix GPU canaries passed and the18 full runs are submitted as22123733 under ml_at_uva, with collector22123734. The original held-out study now has8/18 complete endpoints; seed43 disabled DreamSim0.256454. This does not provide a matched-seed attention comparison until that seed's guide runs finish.
