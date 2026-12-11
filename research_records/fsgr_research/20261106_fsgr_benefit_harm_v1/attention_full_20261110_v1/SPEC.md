# Attention-priority explanation diagnostic

Owner: master. Frozen before new intervention outcomes, 10 November 2026.
User authorizes discovery review, one failed-row recovery, and an explanation test.
Discovery extension only. No independent B4 outcomes or change to historical sources.

Discovery evidence: t04 Map Off C11-C10 DreamSim penalties are +0.03443 (seed42)
and +0.05286 (seed43). The aligned-map reversal is currently one-seed evidence;
seed43 aligned C11 failed before training and is separately recovering unchanged.
Native/sham execution repeats differ substantially; these effects are not precise
estimates of an underlying population effect. Existing final counts do not measure
capacity, allocate an exogenous population, or prove a count-independent effect.

Hypothesis to diagnose: historical map effects partly reflect global threshold
lowering; useful spatial placement of its attention-times-error priorities remains
unestablished. Competing explanation: correct priority placement is necessary for
the feature-guidance/map interaction. No generic "attention is meaningless" claim.

First gate: eight real restored training probes, t04 seed42, C00 and C11, four
policies each. Run updates1001..1100 including the actual step1100 growth callback.
Frozen worker, prefix, objective, route code, teacher and training-only inputs are
reused; extra error-priority computation and candidate computations run in all arms.
The probe serializes first-step gradients/parameters for within-route parity.

At each refinement use the historical aligned per-Gaussian threshold vector tau_i:
1. aligned: historical values, including its original threshold shift.
2. permuted: a fixed seeded permutation of observed-Gaussian tau_i. Preserve the
   entire threshold histogram and mean, leaving unobserved thresholds unchanged.
3. uniform: all observed Gaussians receive mean(tau_i). Preserve actual threshold
   mean, remove spatial heterogeneity. This does not preserve its histogram.
4. error_only: accumulate the same patch-ranked RGB error alone, form thresholds
   using the historical formula, and multiply by mean(tau_aligned)/mean(tau_error)
   across observed Gaussians at that event. Preserve mean threshold, not histogram.

Permutation is keyed by capture/seed/step with a private CPU generator. It does
not consume training RNG. Selection, counts and quality may differ by treatment.
No population match, inference conditioned on final counts, or pure mediation claim.
Both aligned and counterfactual error accumulators track each branch's own field;
matching means is a within-state policy definition, not cross-history matching.

Gate: source/input checks; restore guard; finite/positive thresholds; exact shuffled
histogram; mean thresholds within rtol1e-5/atol1e-12; same unobserved thresholds;
actual candidate-mask differences; event1100; and max absolute first-step tensor
differences <1e-4 within each route across all policy pairs. Failures are preserved.
Eight probes have a two-hour allocation limit each, at most four simultaneously.
This ceiling is <=16 GPU-hours and coordinated with the one recovery GPU.

If valid, the proposed endpoint test is t04 seeds42/43 x C00/C11 x four policies
=16 discovery fits, once each, updates1001..29999; at most24h each =384 GPU-hours
plus probes. It is staged for a subsequent scientific release after probe audit;
not queued by this document. New aligned rows serve as concurrent controls for
the new instrumentation, not outcome-selected replacement of the old results.
Use all 15 validation views; reporting tests stay closed. Primary outcome is mean
DreamSim; retain tail, per-view, PSNR/SSIM/LPIPS, populations and cost. Compare
within each seed all alternative-aligned differences and guidance interactions
(C11-C00)_policy - (C11-C00)_aligned. Show both seeds without population-level
significance. Differences smaller than .005 are practically small observations,
not equivalence; two seeds cannot establish a useful null with confidence.
Error-only matching aligned would challenge necessity of the extracted attention
cue for this growth policy. Uniform/permuted matching it would challenge necessity
of its targeting. Clear advantage for aligned would contradict the proposed null.
All unclear/mixed outcomes stay uncertain; no thresholds/seeds/maps are searched.

Architecture distinction: VGGT Table5 ablates alternating frame/global attention
versus global-only and cross-attention for ETH3D point maps. It does not evaluate
whether camera-token attention is a calibrated Gaussian-growth importance map.
Reference: https://arxiv.org/html/2503.11651v1#S4.SS5
AVGGT already studies VGGT global-layer roles and redundancy, narrowing novelty:
https://openaccess.thecvf.com/content/CVPR2026/html/Sun_AVGGT_Rethinking_Global_Attention_for_Accelerating_VGGT_CVPR_2026_paper.html
These diagnostics do not ablate VGGT's architecture or identify semantic features.
Regional pixel-error changes can be measured from saved renders, but semantic
feature causation and geometry accuracy require additional specified interventions.
