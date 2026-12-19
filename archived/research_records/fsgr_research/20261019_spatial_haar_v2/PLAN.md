# Spatially shared bounded appearance pilot

The user authorized autonomous research under Slurm account ml_at_uva. The prior matched VGGT cohort is preserved separately. Spatial sharing addresses a specific observation: a dense photometric adapter improved perceptual reconstruction, whereas restricting updates to 10% of individual Gaussians lost most of that benefit.

All branches start from the same frozen step-29999 Splatfacto checkpoint. Geometry, opacity, visibility, cameras, Gaussian count, and background stay fixed. A residual color bound of 0.05 applies to each Gaussian after evaluating the complete shared field; composited RGB changes obey the same bound. This is not a guarantee of DreamSim or GT-error improvement.

## Architecture and controls

A coarse 8x8x8 world-space field shares degree-1 SH residual coefficients across Gaussians in a cell. Thirty-two eligible cells receive seven orthonormal child Haar detail functions each. Utility uses gradient energy in omitted child directions, accumulated from six photo-only calibration views. This is a first-order capacity-demand proxy, not a measured counterfactual gain. Random refinement samples the same eligible cells with exactly the same parameter budget; empty and single-child cells are excluded from both.

Controls: frozen baseline; dense per-Gaussian photometric adapter; one global shared correction; uniform coarse 8-cubed field; uniform fine 16-cubed field; random 32-cell refinement; utility 32-cell refinement. All learn for 600 steps with identical camera order, learning rate, residual bound, photometric objective and evaluator. VGGT and DreamSim are not training losses. The original intentional reconstruction view overlap remains in place. Validation is a reporting/selection subset of these reconstruction views, not a held-out-view generalization claim.

The adaptive bank has (512+32*7)*12=8,832 trainable parameters versus 36,520,548 for the dense bank. Point-to-cell mappings are deterministically rebuilt from the frozen base and saved bounds. The adapter export saves bounds, selected cell IDs, and coefficients. Include runtime mapping memory and full frozen-base storage in any system-cost claim.

## Prespecified replication gate

Use validation DreamSim only. The adaptive bank must improve base by at least 2%, stay within 1% of dense and uniform-fine quality, beat global/coarse/random by at least 1%, and use at least 100x fewer learned adapter parameters. Every branch must finish both metric splits with finite DreamSim before replication. This exploratory gate is not statistical significance. A pass triggers only five finite replication cohorts: two more adaptation seeds on t02 and three on t04, with all controls retained.

## Limits

Spatial sharing, octrees, Haar bases, sparse updates, bounded residuals and appearance/geometry separation each have prior work. This pilot does not claim architectural novelty or publication readiness. A positive result would motivate a focused quality/capacity and intervention study, then comparison against relevant existing methods. One facade and in-sample reconstruction are insufficient for a general state-of-the-art claim. No model pruning or deployment compression is performed.

Costs must include base training, photo calibration, bank construction, adaptation, scoring, adapter storage, inference overhead and any replication. Saving trainable parameters alone does not establish wall-clock or total compute savings.

## Comparisons required after a positive pilot

A quality/capacity pilot pass does not prove an architectural advantage over existing methods. Before any publication claim, compare against continued full Splatfacto optimization for the same extra steps and against ordinary frozen-geometry SH optimization, then add a compact shared MLP/hash-grid appearance control and relevant published appearance representations. Account for all extra optimization and preprocessing costs. Replication seeds vary adaptation only; the base reconstruction is shared within each scene.

## Equivalent implementation correction before spatial quality results

The first GPU global control exposed many-to-one gradient atomic contention in the shared coefficient gather. That run was cancelled before completion, and the pending spatial branches and their controller were cancelled. Its logs remain in ../20261019_spatial_haar. This source snapshot replaces only the global gather with mathematically equivalent broadcasting, verified for coefficient values and gradients. Architecture, camera order, loss, optimizer, residual bound, nominal capacity and replication gate are unchanged. Completed unaffected calibration and dense-photo artifacts are reused by explicit links and original job/source provenance. No spatial quality score motivated this correction.
