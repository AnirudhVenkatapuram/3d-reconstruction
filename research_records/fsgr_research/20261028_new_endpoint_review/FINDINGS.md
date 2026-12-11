# Paper 2 newly finished endpoint review

Checked 2026-10-28T15:27:51.615203+00:00.

All numbers below use the same five validation-designated t02 views. Reconstruction deliberately trains on these views; heldout excludes validation and reporting views from renderer and teacher. Reporting test scores were not used. All runs use A6000; completed long runs have 30,000 updates.

## Baseline reversal and localized failures

| Seed | Reconstruction native | Reconstruction guidance disabled | Heldout native | Heldout guidance disabled |
|---|---:|---:|---:|---:|
| 42 | 0.062392 | 0.174725 | 0.293438 | 0.284567 |
| 43 | 0.157826 | 0.094591 | 0.347239 | 0.278124 |
| 44 | 0.166190 | 0.042281 | 0.340116 | 0.262037 |

DreamSim lower is better. The native/disabled reconstruction ordering flips after seed42. Native image061 DreamSim is .5960 (seed43) and .6267 (seed44), versus disabled .1702 and .0126. Direct inspection of seed44 PNGs shows near-total blur in native versus a recognizable facade, signage, parking lines and car in disabled. Other views can still regress, such as image055 for reconstruction seed43. No feature guidance is active in either control, so this is not evidence that the proposed guidance improves quality.

All four repeated pairs have equal initial states and camera order. Loss trajectories first differ at steps1–3 by roughly3e-8–6e-8; Gaussian counts diverge after first refinement. Separate same-device native/native controls also diverge. Numerical sensitivity is demonstrated, but the cause of each final collapse remains unresolved and full-training equivalence is not established.

## Reduced-image native baselines

| Protocol | Context budget | Training images | DreamSim | PSNR | SSIM | LPIPS |
|---|---|---:|---:|---:|---:|---:|
| reconstruction | 100% | 100 | 0.062392 | 23.728138 | 0.723370 | 0.340285 |
| reconstruction | 50% | 58 | 0.029561 | 25.821732 | 0.811322 | 0.219941 |
| reconstruction | 25% | 37 | 0.025716 | 27.623991 | 0.870175 | 0.154654 |
| heldout | 100% | 85 | 0.293438 | 15.121523 | 0.364789 | 0.538965 |
| heldout | 50% | 43 | 0.279522 | 14.967918 | 0.332169 | 0.506139 |
| heldout | 25% | 22 | 0.344074 | 14.104260 | 0.304489 | 0.526783 |

Reconstruction includes15 fixed validation/reporting targets in addition to85/43/22 context views. Thus50%/25% denote the context pool, not half/quarter of all training images. With fixed30k updates, each retained target is sampled more often as the pool shrinks (about300/517/811 updates per image on average). Improved recreation scores do not establish improved missing-view generalization, a reduced-image FSGR benefit, or the reason for improvement. Heldout50% slightly improves DreamSim, while25% worsens; image055 is nonmonotonic. These single-seed budget outcomes need replication.

## Completed 3k validation screen

| Arm | DreamSim | Gaussian count |
|---|---:|---:|
| native | 0.365286 | 650172 |
| disabled | 0.373836 | 656515 |
| l1_l025 | 0.377015 | 634028 |
| l1_l05 | 0.372676 | 661009 |
| adc_l025 | 0.387084 | 703997 |
| adc_l1 | 0.398491 | 890955 |

All four completed saliency arms are worse than the matched native3k control (.365286). L1lambda.5 is slightly better than disabled (.373836) but worse than native, so there is no consistent gain. Increasing densitylambda.25→1 increases population703997→890955 and worsens DreamSim .387084→.398491. This is a short validation screen, not a 30k confirmation; early rankings can change. Small-beta feature screens are not yet complete.

## Original perceptual-weight failures

Feature-only beta.1 aborted in both tracks at step3200 under the shared5M resource rule: reconstruction requested5880015 and heldout5271174 Gaussians. Both retained last checkpoint3000. These are resource failures, not completed final-score results and not recorded as DreamSim losses. Finite checks and first-step diagnostics had passed; earlier first-step feature/photo RGB gradient ratios were about2560–12360. Together these motivate testing smaller feature weights and measuring gradient/density behavior, without proving the population growth mechanism. Full FSGR beta.1 remains running as of this snapshot.

Next priorities: finish the prespecified small-beta screen; retain original failures; isolate baseline collapse and repeat promising configurations against both native and disabled controls; keep training-target recreation and heldout conclusions separate. No reliable FSGR method improvement is established by these endpoints.

[Visual comparison](visual_comparison.html) · [Data and source hashes](SNAPSHOT.json)
