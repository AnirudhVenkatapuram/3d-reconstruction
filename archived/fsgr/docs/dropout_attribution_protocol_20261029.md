# Attribution controls for the dropout interaction

Declared after six of15 original interaction fits completed. Only seed42 has
all five methods: combined whole-image DreamSim0.259547 vs zero0.270604,
repeat0.269326, attention×error alone0.279918 and dropout alone0.344082.
The combined method improves against each zero control in3/5 views, with a
regression at055. PSNR/SSIM improve but LPIPS worsens. No publication-ready or
cross-seed benefit is established from this partial validation cohort.

A positive interaction alone cannot identify value from the aligned VGGT map:
error-directed growth or generic allocation may suffice. Add exactly two locked
controls, with seeds42/43/44 and the same fixed30k updates:

- current-error ADC0.25 plus opacity dropout;
- spatially shifted attention×error ADC0.25 plus opacity dropout.

Keep probability0.1, warmup1000/ramp1000, the same private seed/step RNG,
uncompensated mask, evaluation with all primitives, native RGB loss, cameras,
initialization, A6000 hardware and ml_at_uva. Use the same85 t02 student/teacher
training images; exclude all15 targets. Feature loss and weighted L1 remain off.
Reporting10 targets remain unscored. The two new2201-step correctness canaries
must pass the same full-schedule/RNG/finite/native-ADC/initial-state checks before
all six fits are released. Generic gate helpers explicitly include the declared
canary length; old immutable studies are not edited.

Analyze jointly with all15 original fits and every view, including failures.
Reusing controls is by fixed study/seed/arm identity, not selecting better scores.
These are validation-selected attribution tests, not independent confirmation.
If combined attention beats its component controls but fails the error/shift
controls, do not attribute the result to semantically meaningful VGGT attention.
If the signal survives replication and attribution, lock the method for t04
transport rather than continuing to tune t02. Human importance and multi-site
generalization remain separate unresolved claims.

## Follow-up research, not yet another full training experiment

The [DropoutGS paper, Section3.3](https://arxiv.org/html/2504.09491v1#S3.SS3)
and [official LLFF training code](https://github.com/xuyx55/DropoutGS/blob/main/train_llff.py)
were inspected directly. The paper adds a loss between full and dropout renders;
the code applies its ordinary GT loss to the full render and a weighted L1/SSIM
consistency term to both differentiable renders. The
[official renderer](https://github.com/xuyx55/DropoutGS/blob/main/gaussian_renderer/__init__.py)
computes both passes. This is more specific than simply supervising a masked
render against GT, as our current simplified dropout adaptation does.

If replication fails, a targeted next hypothesis is to preserve the ordinary
full-render GT objective and unmasked error map, then add a separately weighted
full/dropout consistency term. This could keep allocation from reacting to
dropout-induced residuals. That causal explanation is an inference, not a
measured fact. It requires audits of two render graphs, ADC-info restoration,
background equality, gradient routes and sampler RNG before GPU release. It
would be a separate intervention, not a relabeling of current results or a
complete DropoutGS reproduction. No such full training is launched here.
