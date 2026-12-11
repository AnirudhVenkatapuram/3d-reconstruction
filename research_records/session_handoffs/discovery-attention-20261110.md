# Discovery attention extension

Owner: master; date2026-11-10; statusIN_PROGRESS.

> **Discovery review and user-authorized explanation test, 10 November 2026:**
> Core44 terminal audit 22652190 validated 43 endpoints; row42 failed before
> training with FileExistsError. User explicitly requests that failed row be
> rerun and an attention explanation be tested. Recovery 22766008 uses the
> frozen original worker/inputs/settings with a new output directory; the
> original failure remains in the immutable discovery audit. New evidence is in
> `discovery_recovery_20261110_v1/`; its collector preserves both attempts.
> Discovery supports t04 map-off harm at both seeds, but the map-on reversal
> remains one-seed until recovery. Native/sham repeats and secondary metrics
> remain conflicting. B4 confirmation is not released by this review.
> Eight bounded diagnostic probes (t04 seed42, C00/C11, aligned/permuted/uniform/
> error-only thresholds) are frozen in `attention_explanation_20261110_v1/`.
> New nulls preserve the observed-population mean actual threshold at each event;
> permutation additionally preserves the threshold histogram. No count/capacity
> claim follows. CPU invariants passed; real-trainer 1001..1100 array 22766135
> is submitted at %4, audit 22766138 afterany. New scope ceiling is16 GPU-hours
> for eight2h probes, coordinated with recovery under global16. No full new
> attention-fit batch or B4 outcomes are yet released. Next action: review
> restoration, first-step tensor parity and actual step1100 mask manipulation,
> then freeze/release any eligible endpoint test within a reconciled budget.
> VGGT Table5 is an architecture ablation, not evidence for the utility of an
> extracted attention map as a Gaussian growth policy. The proposed null is
> scoped to that downstream policy; no general attention-uselessness claim.

Root snapshots archived in discovery_recovery_20261110_v1/ROOT_BEFORE_UPDATE.
No subagents or external messages used. Original source/outputs remain immutable.

> **Attention probe audit, 10 November 2026:** All eight 22766135 workers and
> collector 22766138 completed, but PROBE_AUDIT.json is FAIL_OR_GAP: three of
> 120 first-step tensor comparisons fail the frozen max_abs_diff<1e-4 limit.
> They are C00 aligned versus each null, updated log-scales, max1.84536e-4.
> In aligned/permuted, two of358248 scale entries exceed the limit; mean
> difference1.626e-9. All gradient comparisons are below3.54e-8 and C11 updated
> parameters below3.845e-5. These observations do not waive the gate. All eight
> actual step1100 callbacks ran; threshold invariants and candidate manipulations
> passed and split/clone counts changed. CPU diagnostic22767124 replays Adam
> from the original prefix with saved first-step gradients to investigate small
> gradients/optimizer amplification. It is read-only, not a numerical-gate pass.
> Full attention endpoint fits remain unreleased. Recovery22766008 is running.

> **User-authorized attention quality comparison, 10 November 2026:** Frozen
> parity disposition is recorded at `attention_full_20261110_v1/PARITY_DISPOSITION.md`.
> Adam replays the two sparse near-zero-gradient C00 scale differences; the
> independent-run max-abs 1e-4 gate remains FAILED without tolerance change.
> User then directed the three tasks to proceed. Full array 22788243 is staged
> and submitted: t04, seeds42/43, C00/C11, aligned/permuted/uniform/error-only
> threshold policies, 16 fits at throttle15. With the authorized recovery GPU
> 22766008, total concurrency is <=16. The new frozen audit 22788312 checks each
> receipt/checkpoint/sidecar/view/metric and computes per-seed descriptive
> C11-C00 effects and interactions against aligned. Runs use a fresh output root;
> core44 sources, checkpoints and outputs remain immutable. The comparison tests
> growth-priority policy on one campus capture, not VGGT architecture attention.
> No new B4 confirmation fits released. Recovery and quality array are running/
> pending as recorded by Slurm; preserve all failures and the parity limitation.

> **Attention fit launch repair, 12 November 2026:** Original array22788243
> failed all16 rows before training because Slurm retained the pre-edit script
> with cwd at the core worker directory; the Python process could not find
> `full_worker.py`. No endpoint fit from that attempt exists. The derived audit
> `ATTENTION_QUALITY_AUDIT.json` preserves this infrastructure failure. Corrected
> frozen source was submitted as array22913908, throttle16 after core recovery
> freed its GPU; dependent audit22913909 writes separate
> `ATTENTION_QUALITY_AUDIT_RETRY.json`. The fixed script changes cwd to the
> versioned attention study directory before source lock and worker invocation.
> Check logs and receipts before interpreting any quality outputs.
> Core row42 recovery job22766008 and collector22766173 completed: the derived
> audit `discovery_recovery_20261110_v1/RECOVERED_DISCOVERY_AUDIT.json` now has
> all44 validated endpoints with one preserved infrastructure recovery. On t04,
> the C11-C00 mean DreamSim contrast is harmful with Map Off at both seeds
> (+0.0500,+0.0303) and beneficial with Aligned Map at both seeds
> (-0.0465,-0.0293). C11-C10 changes similarly (+0.0344,+0.0529 off;
> -0.0130,-0.0235 aligned). These are two-seed, single-capture discovery signs;
> aligned Map still combines spatial priorities with a historical threshold
> shift. No B4 release follows.

## Parallel continuation — 13 November 2026
User requested all six preparation/diagnostic workstreams in parallel. Missing
attention fit recovery22956570 remains active; recovery audit22956640 depends on
it. Identical-input CPU Adam replay22956641 passed its scoped replay check.
GPU replay22958899 and actual hook nonmutation array22958901 submitted; check
receipts/accounting, do not assume success. Global allocation is below16 GPUs.
History/per-view audit completed: 1845 logged events passed summary invariants;
see parallel_audit_20261113_v1/history/REPORT.md. Prefix/novelty worker active.
publication_revision_20261113_v1/b4_draft contains blocked candidate180-row
superset and analysis specification; not release authority or final budget.
Scientific explanation selection remains blocked on complete endpoints and
correctness review. Preserve old failed parity gate and every infrastructure
attempt. GPU replay is not actual hook isolation; hook nonmutation is not
cross-run backward equivalence. No B4 outcome fit launched.
