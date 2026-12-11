# B1 prior code and transfer audit — 7 November 2026

Scope: source-only examination, no training or scientific outcomes. This is
not a complete source/environment lock and does not release B5.

## Public closest sources

- Official AD-GS checkout `adgs/`, commit
  `a8d12fc5bc277e19e38fe630f0bb54498d1d8444`, clean at inspection; `train.py`
  SHA-256 `9b6ae1f282cc07e1eb5e7b9d988d89538ecfb4ac08d64ccd6b2e0c8009289709`.
  `train.py:151-169,357-400` couples alternating high/low density thresholds
  with phase-dependent regularization; this is a bundled intervention, not
  evidence about our isolated C10/C11 policy contrast. Pseudo-view inputs and
  two-field co-regularization require separate exposure/cost accounting if ever
  reproduced. No reproduction is part of the released study.
- The paper-associated Drop-In repository `dropin/` at commit
  `b2785a0b9cd467dc57c40b2102856f73221cd151` contains a project page and assets;
  no Python training implementation was found in that checkout. It does not
  establish a faithful WD-R baseline. The pinned paper's loss-scale and growth
  analysis remains relevant. A local WD-R code path is not an official match
  without a separate audit.
- Existing official Perceptual-GS source and its limitations are recorded in
  `../../20261106_understanding_allocation_v1/u1/novelty_worker/SOURCE_AUDIT_ADDENDUM.md`.
  Its training combines sensitivity loss, different growth selections, and
  optional depth reinitialization. It does not alone identify our policy effect.
- A verified official FreGS training repository was not identified in this
  bounded check; paper review is available, but code semantics remain unverified.
  Do not substitute an unattributed repository and label it an official baseline.

## Independent density implementation candidate

The previously pinned standalone gsplat-based trainer commit
`228d1ce3b31a4d1db783a7067767e73200462e8f` has its own
`gs/model.py::densify_and_prune` and optimizer replacement implementation.
Current `gs/model.py` SHA-256:
`f2678a4ca0cf3a6a611644144cfb65dc4c52f6b44d5d25a5dd4e270b691454d6`;
`gs/trainer.py` SHA-256:
`73cdb092dba9fd65f6ed61d133c926681983164f76b4b52e90d6ca676a06bee8`.
It uses the same gsplat renderer family, so it is not renderer independent.
The standalone has not been adapted for the route or map controls, frozen
input splits, state restoration, target exclusion, per-run DreamSim, or the
common 5M resource guard. Data fallback and camera conventions need auditing.
The previous full source caveats remain in the cited addendum. It is a candidate,
not a working or validated transfer engine; B5 cannot be released on this basis.
