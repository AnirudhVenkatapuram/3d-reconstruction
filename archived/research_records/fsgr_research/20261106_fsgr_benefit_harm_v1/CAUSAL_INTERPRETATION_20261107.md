# Causal interpretation and user priorities — 7 November 2026

The user values the understanding track significantly more than the improvement
track. Improvement means better held-out renderings for the real t02/t04 campus
captures. Those captures and existing validation were used in discovery: freeze
a candidate and never select using their reporting-test views. Existing
reporting-test exposure/selection history must be audited before treating any
of those views as fresh confirmation. Two captures at one campus are not two
independent sites. External scenes remain an independent transfer/confirmation
requirement for broader claims; they are not a substitute for the user's t02/t04
improvement objective. Preserve the separation between the tracks.

## What can be established

Mathematical identities can establish how a specified computation behaves under
explicit assumptions; finite experiments estimate the causal effect of a
specified intervention in a stated population and training regime. Neither a
statistical interval nor an observational correlation is a universal proof.

For a fixed starting state s and a prespecified random stream u, define
Y_s,u(p,a,m) as the held-out endpoint after applying parameter-feature switch p,
direct ADC-feature switch a, and map policy m for the prescribed training
interval. The paired policy contrast Y_s,u(1,1,m)-Y_s,u(1,0,m) compares two
interventions on the direct ADC input with the same feature parameter objective.
It includes all later effects induced by the intervention. It does not isolate
parent identity, fix population, or establish a natural mediation percentage.
GPU nondeterminism can remain even with RNG restored; estimate this with sham
and repeat controls rather than declaring identical random streams sufficient.

The condition interaction D=[Y(1,1,1)-Y(0,0,1)]-[Y(1,1,0)-Y(0,0,0)] asks
whether the feature policy effect changes when the map policy changes. D alone
does not identify a unique mechanism or prove sign reversal. For reversal,
separately support benefit and harm in their respective contexts with the
predeclared familywise intervals and practical margins. A statistic formed from
adaptive branch states is a policy effect, not an estimate fixing every aspect
of the evolving trajectory.

Use exact paired initialization, optimizer/scheduler/scaler/strategy/RNG and
camera state, code path and extra computation; check first RGB/loss, feature
gradients, actual statistics consumed and mutation guards at the intervention
boundary. Record counts and resources; compare scalar magnitude CS, native,
wrapper and sham. Evaluate held-out quality without teacher or fitting access to
target images. Preserve metrics that disagree. These checks make alternative
explanations testable, but an unmeasured software difference or invalid control
still threatens the claim. Additional parent/count claims need additional
prespecified interventions and cannot be inferred from these contrasts.

## Prior work boundaries

CoR-GS examines disagreement and its association with quality and tests a
co-regularization method. Drop-In Perceptual Optimization experimentally varies
losses and analyzes their growth/scale relationship; AD-GS changes a bundle of
schedule and supervision; Effective Gaussian Management changes rendering and
operation choices for appearance/geometry conflicts. These papers make empirical
causal comparisons of their interventions and may support causal conclusions
within their designs. Do not say they have no causal evidence. Their interventions
do not by themselves isolate the FSGR route contrast specified above. Existing
source and comparator audits remain incomplete; this is not a claim of first use.

Revising Densification provides an example of actual mathematical analysis: in
its simplified center-pixel setting, cloning an identical Gaussian at opacity
alpha changes the transmission weight behind it from 1-alpha to (1-alpha)^2.
That derivation establishes the stated local renderer property under its
assumptions. It does not by itself prove a later held-out quality improvement.

References:
- https://arxiv.org/html/2405.12110v2
- https://arxiv.org/html/2603.23297
- https://arxiv.org/html/2509.11003v1
- https://arxiv.org/html/2509.12742v1
- https://arxiv.org/html/2404.06109v1

## Work and gate

B1 remains IN_PROGRESS; implementation of all route arms, data/teacher locks,
and a frozen improvement protocol are not yet complete. Historical 11.7–12.7 h
feature-process wall times expose a risk to the frozen one-hour-per-fit cap;
the planned recipe requires a representative, correctness-gated timing probe.
No phase release follows from this note.
