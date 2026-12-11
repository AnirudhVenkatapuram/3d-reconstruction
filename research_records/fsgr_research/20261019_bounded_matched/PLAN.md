# Bounded appearance adaptation — exploratory research plan

The user authorized autonomous research and Slurm experiments on `ml_at_uva`.
The goal is a defensible positive contribution, with early stopping of weak
directions. Publication or novelty is not assumed from implementation alone.

## First experiment

Test whether an explicit separation between an immutable Gaussian scene and
a sparse bounded appearance bank can improve perceptual reconstruction
without the geometry corruption and uncontrolled density growth seen in FSGR.
The bank adds degree-1 view-dependent RGB residuals to selected existing
Gaussians. It cannot change positions, rotations, scales, opacity, or count.
Residual RGB is bounded by 0.05 before compositing. With unchanged visibility,
the same bound applies to composited RGB (up to floating-point error).
This bounds color deviation, not DreamSim or ground-truth error.

The feature gradient is projected to remove its component opposing the
photometric image gradient, then capped at 0.25 times that gradient's norm.
This is a local first-order constraint; it is not a global quality guarantee.
Guide supervision uses the existing VGGT targets to isolate the consequences
of controlling its gradient. DreamSim remains an evaluation metric.

All variants start from the exact same completed Splatfacto checkpoint,
not separately initialized models with the same seed. An identity renderer
parity check must pass before any adaptation job runs. Geometry is not trained
in the pilot and no densification is run. Historical results are preserved.

## Matched branches

- No adaptation: the matched renderer/scorer baseline.
- Dense bounded bank, photometric objective only.
- Dense bounded bank, photometric plus routed VGGT gradient.
- Random 10% bounded bank, same routed guidance.
- Utility-selected 10% bounded bank, same routed guidance.
- Utility-selected 10% bounded bank, photometric objective only.

Each adaptation runs 600 steps, with guidance every fifth step. All branches
use the same camera order, epsilon, learning rate, base checkpoint, and metric
implementation. The utility scores use six training views (001, 017, 034,
051, 068, 085); none are the validation/test reporting views. The original
intentional shared train/test protocol is retained for adaptation updates.

Architecture selection uses validation stems 086–090 only. Test stems
091–100 are reported for every branch, without selecting a winner by them.
A guided branch must improve validation DreamSim by at least 2% over both
the no-adaptation baseline and the dense photometric control before this
pilot recommends replication. This is an exploratory engineering gate, not
a significance test. One facade cannot support a general method claim.

## Cost and interpretation

Measure adapter parameters, file bytes, training seconds, peak CUDA memory,
render latency, full-image PSNR/SSIM/LPIPS/DreamSim, and maximum image change.
The frozen base remains stored and rendered. Sparse updates are NOT evidence
of deployment compression; their bytes are additional. Any final efficiency
claim must include base training, allocation, teacher execution, loading,
metric evaluation, and inference overhead.

If the sparse bank is promising, the next stage is replication from other
base checkpoints/scenes/seeds, then explicit interventions on selected
spatial groups to test allocation faithfulness. Architecture changes will
use new snapshots. If guidance provides no validation advantage, do not
expand the same configuration into a large benchmark or tune on test scores.

## Related work and novelty limits

Adaptive SH allocation, feature/geometry separation, perceptual losses,
budgeted Gaussian allocation, and counterfactual rendering utility all have
prior work. This pilot does not claim priority for any of those ingredients.
The candidate contribution is an auditable bounded adaptation interface with
sparse world-attached capacity and explicit gradient authority, subject to
demonstrating a useful quality/cost advantage over simple controls.

Relevant primary sources checked before implementation:

- Perceptual-GS: https://arxiv.org/abs/2506.12400
- Texture-GS: https://arxiv.org/abs/2403.10050
- SPARE-GS: https://arxiv.org/abs/2607.16624
- Drop-In Perceptual Optimization: https://arxiv.org/abs/2603.23297
- Renderable Partial Representations: https://arxiv.org/abs/2606.17212
- Adaptive SH degree allocation: https://doi.org/10.1109/ETAI68332.2026.11485220

## Execution

Source is snapshotted and checked against hashes in `spec.json` at job start.
59 CPU tests pass. Slurm submission and resource adjustments are recorded
alongside this plan. One GPU audit gates five adaptation jobs; a CPU summary
job reports all outcomes and writes `decision.json`. Failed branches remain
visible rather than being substituted with historical scores.

## Target-alignment amendment, before guided pilot results

The v2 audit measured weighted VGGT image gradients 36–84 times the photometric norm and almost orthogonal directions. Its training-GT feature distance to the historical cache was 0.08–0.21, rather than near zero. This motivates a separate matched-target cohort: the GT and rendered branches use the same actual training tensor, resize operator, model, and precision. The audit also compares historical cache targets against both original-resolution and training GT inputs, to test whether preprocessing explains the floor.

All v2 cached-target branches are retained as ablations. Only this matched-target cohort may trigger automatic replication. Neither cohort selected configurations from test results.

## Additional related work checked during the pilot

HarmoGS (https://arxiv.org/abs/2605.13073) already studies orthogonalized cross-view gradients and conflict-aware Gaussian refinement. Gradient projection alone is therefore not a novelty claim. The image-space gradients measured here are almost orthogonal already; magnitude control is a separate issue. NRF-GS (https://arxiv.org/abs/2609.37115) is an additional residual appearance representation comparator to inspect before any claim of novelty.
