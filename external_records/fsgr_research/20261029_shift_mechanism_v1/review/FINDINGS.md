# Shift mechanism diagnosis, 2026-10-29

Completed: exact overlays on all85 training images;15 validation image pairs ×42 scored diagnostic variants; read-only all85-camera replay of all6 final models. Jobs22167488/494/495 and22167512_0–5 succeeded. Parameters unchanged; saved055 outputs reproduce within0.001961. Reporting10 views unscored. No heldout teacher maps, SGD, or new full-fit study.

## Findings

- Guide values are identical before/after a deterministic per-image cyclic shift. Median edge-overlap ratios to uniform: aligned0.99382, shifted1.00021; shifted higher on43/85. No systematic new emphasis on fine detail.
- All15-pair mean DreamSim aligned0.296338, shifted0.276301. View055 aligned0.483722 ->shifted0.336112, while the other4 views average delta+0.011857 (worse). These are validation diagnostics on one capture, not an independent confirmation.
- Sigma4 shifted low frequencies+aligned high frequencies scores0.279089; aligned low+shifted high0.308074. On055:0.380887 vs0.525159. Fine-detail transfer alone does not reproduce the gain. Sigma12 versions0.290883/0.307415 across15, and0.445381/0.511826 on055. Interactions across scales matter.
- Swapping only the fixed structural055 ROI gives0.444517; swapping everything outside gives0.361516. ROI area5.226%, so this is not a semantic-importance or normalized-area attribution. These composites are diagnostic, not reconstructions; nonlinear score, seams and clipping prevent additive causal percentages.
- Visual review all3 seeds055: less dominant veil/streak obstruction, most dramatic43; mixed detail, remaining severe artifacts. Nearby training maps show a broad high-priority horizon/building/car band in the aligned guide that moves largely to sky/pavement when shifted.
- Fixed-field replay, same RGB/error/Gaussian centers: near055 mean sampled priority drops from0.699–0.730 to0.511–0.534 across all6 models. The priority placement changes growth pressure. Final checkpoints do not contain historical priority/gradient/ancestry traces; replay does not establish which growth event created a veil.
- Shifted has MORE total final Gaussians (mean1,298,503 vs1,239,172), so explanation cannot be global sparsification. A spatially altered growth feedback is plausible but unproven.

## Limits and next falsification

Single capture, three seeds, five correlated validation views, posthoc result diagnosis. Ground-truth luminance gradients measure edges/textures, not human importance. Raw camera-token attention is nearly uniform and ranked, so visible map contrast is not calibrated certainty. Pixel high-frequency residual includes sharp artifacts, not only useful details. Composites clip roughly0.8–1.2% of channel values on average, max~4%; no additive tile/frequency attribution. Replay uses final29999 state, fixed gray background and deterministic10% dropout; not exact historical training priorities.

A matched-state training fork with aligned/repeated-aligned/vertical-only/horizontal-only/full-shift arms and logged growth/occluder histories would distinguish horizontal-band movement from generic perturbation. It is a proposed follow-up, not submitted. No positive attention-specific or publication-ready generalization claim is established by these diagnostics.
