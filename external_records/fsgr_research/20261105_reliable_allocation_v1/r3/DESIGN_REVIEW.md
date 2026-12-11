# R3 design review — entry passed, method not frozen

Owner: master/root. Date: 5 November 2026. Status: DESIGN_IN_PROGRESS.
Read root PLAN.md, r2/DECISION.md and RELATED_WORK*.md. No new experiment or
method specification is frozen here; no R3 GPU jobs are submitted.

## What the mechanism pilot permits

In four capture/seed cases, prescribing the joint native allocation history
reduces repeated-run loss RMS by61–79%. Exact identity/count/ordering/split RNG
are controlled together. Residual divergence remains; the experiment does not
identify split versus clone versus prune as the sole mediator, or show that a
more stable trajectory has lower held-out DreamSim. Native initialization here
is random; stronger SfM initialization and independent scenes remain necessary.

## Design deliverables before a fit

1. One concrete deployable rule/equation, including its state, eligibility,
   resource accounting and every numerical setting. Native continuous objective
   and extra teacher requirements must be explicit. An oracle history is excluded.
2. Explain how the rule addresses the measured decision-path mechanism rather
   than merely reallocating more points to interesting pixels. State what remains
   unidentifiable from R2; do not claim that reducing variability guarantees quality.
3. Compare at least three closest primary methods at equation/implementation
   level where accessible. Abstract-only comparisons are provisional. In particular:
   VMV2026 variance/displacement consistency, current reliability/scale-anchor work,
   SAD-GS view-consistent frequency control, Unified Loss-Aware Density Control
   (arXiv2611.02044), AD-GS and stochastic-basis construction are material overlaps.
4. Specify one mechanism-removing ablation and the causal contrast it supports.
   Do not add multiple interacting changes whose individual effect is unidentifiable.
5. Correctness probes must verify native limits, zero-strength identity where
   meaningful, no hidden target exposure and total compute/population accounting.
   Pin source/input/recipe identities before any candidate quality score exists.

A pure re-keying of independent random samples may improve coupling between
paired comparisons while leaving the algorithm's marginal sampling law unchanged.
Such a control alone supplies no mathematical reason for improved expected quality.
A generic EMA/variance gate, multiview support score, or per-operation local-loss
surrogate also lacks a sufficient novelty argument given the primary papers above.
These are design constraints, not experimental failures or competing candidates.

## Frozen downstream pilot

Only one remedy formulation in this cycle. Existing t02/t04 validation is discovery.
Two captures × three seeds × five arms =30 final fits: native/native-repeat,
candidate/candidate-repeat, mechanism-removing ablation. At most six short
correctness probes; total36 GPU-hours; at most two A6000 jobs. No teacher cost
excluded from accounting. No candidate sweep or setting changes after outcomes.

PASS: worst20%-view DreamSim mean improves≥5% overall, both captures improve,
and≥4/6 seed/capture means improve; overall mean deterioration≤.005, no capture
worse>.01; time and final count≤1.10 native; mechanism ablation weakens benefit.
See root PLAN for repeat averaging, confirmation and stopping rules.

Next action: complete the rule/equation and full prior-method comparison, then
freeze the single R3 child specification. No further mechanism run or unrelated
sweep can be added using unused R2 budget. No new user approval is needed once
all declared entry/correctness gates are satisfied.
