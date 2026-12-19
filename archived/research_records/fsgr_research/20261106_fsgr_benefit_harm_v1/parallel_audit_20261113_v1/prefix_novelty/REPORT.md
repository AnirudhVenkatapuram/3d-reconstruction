# Prefix and focused novelty audit

Owner: /root/prefix_novelty. Date: 2026-11-13. Status: CPU file audit complete; independent restoration remains open. No jobs submitted, source modified, or fresh quality outcomes inspected.

## External prefixes

All 12 prefixes (six scenes x seeds42/43) are present and their checkpoint and sidecar SHA-256 hashes match paired_prefix.json. Total checkpoint+sidecar size is 1,323,108,420 bytes (~1.23 GiB). Metadata consistently records step1000, next_step1001, correct scene/seed, and zero grad2d/count. The collector records all 12 original Slurm tasks COMPLETED 0:0. Detailed current checks: PREFIX_AUDIT.json.

Each prefix stores component digests for pipeline, optimizers, schedulers, scaler, strategy, RNG, train cameras, sampler and queue; first-forward records contain RGB, camera, stem and losses. These are sufficient audit targets, not proof of successful reload. The original worker performed a same-process forward followed by restore_sidecar/restore_rng; it did not independently reconstruct and reload a trainer. The collector explicitly reports restoration unverified. This audit hashes files only and does not deserialize tensor buffers or execute a GPU forward.

Evidence: ../.. /b4_native_prefix_execution_20261107_v1/PREFIX_RECEIPT.json, PREFIX_MATRIX.json, collect_prefixes.py, prefix_worker.py (resolve from study base). Actual prefixes: /scratch/qzf7nj/wriva/fsgr_research/20261107_b4_native_prefix_execution_v1/.

Before B4 release: independently load each seed/scene checkpoint + sidecar; compare saved component digests, zero buffer tensors, first camera/order, rendered RGB and photometric losses within prospectively stated tolerances. Verify step1001 continuation, optimizer bindings, and train-only teacher membership separately. Target-assisted supplied SfM and unresolved original pixel-origin provenance must remain disclosed. No prefix/data audit demonstrates a causal held-out effect.

## Focused novelty update

Assessment: CONDITIONAL, not a first-use certification. The generic facts below are already known. A useful new contribution must isolate and independently confirm a narrower interaction beyond them.

- AbsGS identifies cancellation of pixel gradients as a densification failure and changes aggregation to homodirectional gradients. Therefore gradient magnitude/aggregation affecting density is not new. Primary source: https://arxiv.org/abs/2404.10484 .
- CoR-GS attributes reconstruction disagreement to densification randomness and uses it for regularization. Mere seed/run inconsistency is not new. Primary source: https://arxiv.org/abs/2405.12110 .
- Improving Adaptive Density Control reports harmful densification/pruning artifacts and proposes a rising threshold plus other changes. “More growth can harm” and global-threshold remedies are not new. Primary source: https://arxiv.org/abs/2503.14274 .
- AD-GS alternates aggressive growth with pruning/regularization in sparse-view settings. Uncontrolled capacity growth harming quality is already part of the literature. Primary source: https://arxiv.org/abs/2509.11003 .
- AttentionGS combines structural attention with opacity-weighted growth, mainly addressing unreliable initialization. Attention-informed reconstruction is not new, but this is a different intervention from the current strong-SfM VGGT growth-map test. Primary source: https://arxiv.org/abs/2506.23611 .
- Perceptual-GS allocates Gaussians using learned sensitivity. Section4.3 removes sensitivity enhancement or high/medium sensitivity growth and reports quality/count changes; these are not the present mean/histogram-preserving spatial-null interventions. Absence of such controls in the inspected sections is not proof none exist elsewhere or in later work. Primary text: https://arxiv.org/html/2506.12400v1#S4.SS3 .
- Drop-In Perceptual Optimization explicitly states that distortion gradients affect both optimization and densification. It tunes global loss scale to align splat counts and reports perceptual improvements without extra splats. Thus coupling, scalar scale, and count-matched quality are already covered. Its inspected text does not isolate the current selective-route x spatial-policy interaction. Primary text: https://arxiv.org/html/2603.23297v1#S2.SS2 and appendix0.A.2.

Potentially new (inference from these sources, not established finding): a controlled boundary showing when feature-to-growth guidance changes unseen-view quality, and whether this interaction requires spatial targeting beyond policies preserving the threshold mean or histogram. Strong-SfM initialization, selectively routed gradients, identical prefix restoration, and fresh-scene confirmation would make that claim distinguishable from generic sparse-view growth instability.

Required evidence: actual selective-intervention correctness despite sparse Adam amplification; complete two-seed discovery; policy-by-guidance contrasts; full-history manipulation invariants; fresh independent scenes; uncertainty sufficient for directional/equivalence claims; stated objective/implementation transfer. Adaptive nulls use each treated trajectory's observed population, so they estimate policy effects rather than a unique mediated fraction. Final counts are post-treatment outcomes, not a spatial-only causal control.

Publication recommendation: do not claim “attention is meaningless.” A supported scoped result could show that the extracted VGGT growth policy has no practically important spatial benefit within stated margins, or identify a reproducible condition where spatial targeting changes benefit/harm. Neither current two-seed inconsistency nor a single uniform-policy win establishes that claim. An additional novelty audit against the final exact headline remains required before B4 release. This focused search does not establish exhaustive coverage or guarantee conference acceptance.
