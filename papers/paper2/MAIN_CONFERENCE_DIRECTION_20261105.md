# Paper 2: main-conference research direction

Status: design proposal, 5 November 2026. The user wants a main-conference-level
paper; a workshop is not the default target. No specific venue or algorithm is
selected by this note. No new GPU experiments are authorized or submitted here.
Completed protocols, outcomes and reporting boundaries remain unchanged.

## Recommended decision question

Can the existing FSGR evidence reveal a general failure mechanism in Gaussian
capacity allocation, and can a new method correct it across scenes and training
runs? The current approximately1.4% held-out aggregate gains are discovery
evidence, not the complete proposed contribution.

The leading candidate is **reliable Gaussian densification under learned
guidance**. Investigate how spatial priorities and feature gradients affect the
discrete split/clone decisions, whether those changes explain per-view collapse,
and whether a better rule can preserve useful detail with fewer severe failures.
FSGR's name, attention map and three-component combination are not requirements
for the eventual method.

Two mechanisms must be distinguished:

- Growth-only forks have feature loss disabled. Their outcomes can inform the
  effects of allocation policy, spatial weighting and numerical trajectory.
- Feature-loss fits can change both continuous Gaussian optimization and the
  gradients subsequently used for density control. This coupling is a hypothesis
  to inspect, not an established explanation for all growth-study results.

An algorithmic response might separate appearance-feature gradients from the
growth statistic, or estimate the benefit of a proposed allocation using support
from other training views. These are candidate designs, not verified novel
methods. Some geometric/depth gradient-routing controls already exist; audit
their differences before calling a feature-to-ADC intervention untested.

## How the remaining goals can change the paper

| Existing goal | Discovery needed | Possible main-paper contribution |
|---|---|---|
| C94-02: growth attribution | Identify which decisions cause useful coverage versus floaters/blur, and rule out harness-specific artifacts | A demonstrated failure mechanism and a new allocation rule that reduces poor outcomes |
| C94-03: feature interactions | Separate feature information, optimization path and density-statistic effects | A principled way to integrate perceptual guidance with Gaussian capacity control |
| C94-04: visual review | Establish whether meaningful structures or 3D consistency improve despite modest global metrics | A defined structure-preservation objective and method, with independent human/task/geometry evidence |
| Image efficiency | Confirm quality with fewer actual training views on fresh scenes | A useful operating regime for the chosen method; fewer images alone is not algorithmic novelty |
| C94-05: synthesis | Select one supported problem and falsifiable claim | A coherent paper with a specific contribution and appropriate comparisons |

Important-region quality is a credible alternative if independent review finds a
real, repeatable advantage. Current attention-specific human evidence is weak.
New methods must derive guidance from training inputs; held-out evaluation masks
or RGB cannot be fed into training for a generalization claim. Geometry claims
need geometric evidence; attractive fly-throughs alone are insufficient.

## Evidence needed for the main-conference target

1. Complete the existing trace/feature/visual analyses before selecting a new
   algorithm. Demonstrate that any proposed failure mechanism persists beyond
   our wrapper, random-initialization setting or one campus.
2. Develop a specific remedy and distinguish it from the closest published
   algorithms. A generic attention score, confidence mask or smoothed threshold
   is not an adequate novelty argument.
3. Freeze the method and evaluate independent scenes, fresh evaluation views,
   repeated training, strong initialization/native baselines and relevant modern
   methods. Broader claims need broader datasets and implementations.
4. Measure average quality, severe failures, structural/view consistency,
   Gaussian counts, runtime and teacher overhead at matched resources. Reducing
   variation by making all outputs uniformly poor would not satisfy the goal.
5. Choose the main endpoint before fresh confirmation. Preserve all original
   DreamSim outcomes; do not redefine success on the already explored views.

These are research-design targets, not formal venue requirements or a guarantee
of acceptance. A strong general empirical discovery can also support a main
paper, but it needs a reusable explanation and broader evidence than the current
two trajectories.

## Prior-art boundaries checked today

- [Perceptual-GS](https://arxiv.org/abs/2506.12400): perceptual sensitivity and
  Gaussian allocation are already studied.
- [Structure-Aware Densification](https://vcai.mpi-inf.mpg.de/projects/SAD-GS/):
  frequency/extent-based splitting and multiview consistency already address
  limitations of positional-gradient density control.
- [Occlusion-Aware Densification](https://arxiv.org/abs/2610.27108), posted
  19 October 2026: corrects visibility and contribution statistics. Visibility
  weighting alone cannot be presented as a new contribution.
- [The Role of Initialization in 3D Gaussian Splatting](https://arxiv.org/abs/2603.20714):
  distinguishes image quality, geometry and off-trajectory generalization.

This is a targeted related-work check, not an exhaustive novelty clearance.
The immediate deliverable is a short evidence-backed choice of research problem
from C94-02/03/04, followed by one scoped mechanism test rather than another broad
parameter campaign. New experiment assignment remains a separate step.
