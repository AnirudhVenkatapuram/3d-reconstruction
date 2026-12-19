# Training-only Gaussian dropout × attention-error guidance

Declared 29 October 2026 after all 72 held-out endpoints in the original,
placement/strength, quota and t04-transport cohorts completed. This is another
validation-selected hypothesis test, not independent confirmation.

The fixed five AI-defined t02 structural crops give mean DreamSim 0.200496 for
attention×error versus 0.205654 disabled, with improvements in two of three
seeds. Whole-image means are 0.289431 versus 0.280632. Static attention alone
worsens the crop mean to 0.220141. Quota attention also fails to improve over
its uniform control. On t04 static attention worsens whole-image DreamSim in
all three seeds, and shifted attention×error outperforms aligned attention×error.
Consequently neither semantic importance nor reliable generalization is established.

## Research basis and explicit adaptation

[DropoutGS, CVPR2025](https://arxiv.org/abs/2504.09491) motivates training-time
Gaussian dropout together with a separate detail-allocation mechanism. Its RDR
equation deactivates Gaussian opacity with a Bernoulli mask. It also includes
edge-guided splitting; that algorithm is not reproduced here.

The [official DropGaussian renderer](https://github.com/DCVL-3D/DropGaussian_release/blob/main/gaussian_renderer/__init__.py)
was separately inspected. That implementation uses inverse-keep-probability
opacity compensation and an iteration-dependent rate. We deliberately use an
**uncompensated** Bernoulli mask inspired by DropoutGS, keeping opacities within
their native range. This experiment is not a reproduction of DropGaussian.

Dropout is a proposed remedy for occluding primitives and view overfitting,
inferred from rendered artifacts. Those images do not identify correct geometry
or prove that overfitting caused the artifacts. Adding dropout may worsen details.

## Fixed design before new quality outcomes

Five arms, seeds42/43/44, final30,000 updates, fixed WRIVA cameras, A6000,
ml_at_uva, t02 training85/validation5/reporting10:

- zero-rate guidance-disabled FSGR;
- identical zero-rate repeat in a separate process;
- dropout only;
- attention×error ADC0.25 only;
- attention×error ADC0.25 plus dropout.

Dropout starts after step1000, ramps linearly to probability0.1 at step2000,
then stays constant. No sweep or quality-based stopping. Feature loss and
saliency-weighted L1 remain off. All15 targets stay excluded from both student
and teacher RGB. Reporting views remain unscored. Independent optimization
trajectories have matching initial parameters but are not shared-state forks.

For dropout-active training renders, mask only the rasterizer's opacity vector.
Keep primitive arrays, parameter indices, optimizer state, native projected
statistics, split/clone rules and pruning intact. Do not subset the parameter
arrays or rescale kept opacity. Native visibility/count statistics may include
projected dropped primitives; their image gradients are zero. This is a declared
property, not an attribution that counts measure surviving contributions.

A private device generator addressed by seed and step prevents dropout from
consuming camera/clone/split RNG and makes repeated diagnostic renders use the
same mask. Evaluation and probability0 return the original opacity tensor with
no RNG use. Evaluation uses all primitives, including the standard separately
executed validation renderer. The adapter is isolated; existing frozen studies
and core model files remain unchanged.

Five 2201-step GPU canaries must reach full probability, exercise ADC, preserve
initial state/native RGB at step0, verify finite gradients, full primitive order,
unchanged CUDA RNG around sampling, and exact zero-rate/evaluation bypass.
Only an all-pass gate releases all15 full fits. The two zero-rate arms assess
run-to-run numerical variation; they are not an equivalence test.

In the new seed42 correctness canaries, the two zero-rate recipes have identical
initial-state audits and identical camera sequences, but training losses first
diverge at step2 and populations later differ. This confirms that seed matching
alone does not produce identical CUDA optimization trajectories. Canary losses
are not held-out quality outcomes. The full repeated controls and per-seed
results must therefore remain visible when interpreting any apparent gain.

Retain all seeds/views/failures. Compare the combined arm with BOTH single
components and both zero-rate controls; improvement over an older weak arm is
insufficient. Continue the identical fixed-crop diagnostic as exploratory,
without replacing whole-image primary scores. Any candidate needs locked
cross-capture confirmation before a general FSGR improvement claim.
