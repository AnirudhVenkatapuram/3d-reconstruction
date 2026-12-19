# Master handoff — 15 November 2026

Owner: master. Status: execution repeat running; confirmation gated.

- AUTH-94: all94 endpoints audited. Growth blocks use t02/t04 seeds42/43/44;
  feature/control blocks use t02, with heldout and target-included reconstruction
  kept separate. Three-seed descriptive consistency is not independent confirmation.
- Core44: all44 endpoints validated with one preserved infrastructure recovery.
- Attention16: ALL_16_VALIDATED in publication_revision_20261113_v1/
  RECOVERED_ATTENTION_AUDIT.json. Recovery22956570 and collector22956640 completed.
  Aligned C11-C00 mean DreamSim is +.042349,+.017870 at seeds42/43 (harm),
  contradicting core44 aligned benefits -.04645,-.02935. This contradiction is
  also present in PSNR/SSIM/LPIPS; reconcile sources/execution before mechanism claims.
- Within attention16 C11, permuted-aligned improves all four metrics at both seeds:
  DreamSim -.030918,-.014145; PSNR +.3071,+.6470 dB; SSIM +.0062,+.0064;
  LPIPS -.0207,-.0174. Scoped promising finding, not proof of general attention
  uselessness, native superiority, or fresh-scene reproducibility.
- Permuted C11-C00 DreamSim: seed42 -.023373; seed43 +.006083. PSNR/SSIM/LPIPS
  improve at both seeds, so preserve the metric conflict.
- DreamSim-only ten-pass scoring:23006703 failed before scoring (wrong environment).
  Recovery23010789 completed: all ten passes exactly match original per-image
  scores, zero scoring variation. Use /scratch/qzf7nj/conda/envs/
  fsgr_dreamsim_recovery/bin/python for DreamSim0.2.1 open_clip_vitb32. This is
  scoring repeatability, not training replication or human preference evidence.
- User-requested execution repeat23010867: tasks9(C00) and13(C11), t04 seed43
  permuted, both RUNNING at this update (~6h elapsed). Same frozen prefix/settings,
  new outputs; retain originals regardless of quality. Spec/launch sources:
  permuted_seed43_repeat_20261115_v1/. At most2 GPUs;24h/task ceiling,48 allocated
  GPU-hour maximum. This explicit repeat authorization grants no extra repeats.
- Diagnostics: CPU replay22956641 and GPU replay22958899 pass identical-input
  optimizer checks; actual hook probes22958901 pass nonmutation checks. These
  narrow checks do not waive the original sparse-scale independent-run parity
  failure or prove all-step equivalence. Full-history summary audit passed1845
  events; exact permutation histograms rely on runtime assertions, not saved arrays.
- External12 prefixes exist with matching hashes. Independent restoration
  array22967151 FAILED all12 rows; root cause not yet diagnosed. Initial22967148
  was cancelled for generated cwd error and preserved. B4 restore/teacher gates
  remain open. Prefix metadata alone is not fresh-process restore evidence.
- All heldout campaigns use85% renderer training: t02 85/100, validation5,test10;
  t04 255/300,validation15,test30. Attention16 uses t04 only; core44 uses both.
  AUTH-94 reconstruction fits use100% t02 including evaluation RGB. Supplied
  all-view SfM is target-assisted calibration; distinguish this from renderer
  and teacher RGB exposure. The100 directory label is an image budget, not a
  heldout training percentage. No independent external-scene quality confirmation.

## Next eligible actions and gates

1. Monitor23010867; validate complete training/checkpoint/evaluation receipts for
   both arms. Compare each arm with its original, then compare C11-C00 mean/tail
   and all secondary metrics. Preserve negative outcomes; no favorable-run selection.
2. Reconcile core44/attention aligned differences: source/config/prefix/input/
   route/policy/optimizer audit, plus execution-repeat evidence. Nominally aligned
   policies are not presumed interchangeable. Distinguish optimizer amplification,
   stochastic growth and implementation changes; no post-hoc tolerance waiver.
3. Diagnose failed external restoration logs, version any repair, verify restored
   complete state/camera/first RGB-loss/buffers and continuation; separately validate
   training-only teacher contexts before external causal fits.
4. Freeze one discovery-supported claim, competing explanations, conditions,
   predictions, falsifiers, exact contrast family and uncertainty/precision plan.
   If no defensible explanation survives, route to scoped/inconclusive B6 synthesis.
5. Only then reduce b4_draft/CANDIDATE_MATRIX.json (180-row superset, NOT RELEASED)
   into a claim-specific exact matrix, freeze inputs/source/probes and actual-runtime
   budget, and apply existing B4 scientific release gates. Include spatial nulls
   if claiming targeting beyond scalar thresholds. Aggregate seeds within scenes;
   views are not independent units. No null/equivalence claim from nonsignificance.
6. Eligible B5 transfer follows supported confirmation; final B6 includes all
   metrics/conflicts/failures/costs, novelty review, reproducible analysis and a
   manuscript or explicit gap report. No guaranteed publication or acceptance.


Pre-update roots archived at local_artifacts/fsgr_research/20261106_fsgr_benefit_harm_v1/root_state_update_20261115T232724Z
