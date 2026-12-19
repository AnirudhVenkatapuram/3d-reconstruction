# R3 design handoff

Owner master/root; date5November2026; status DESIGN_IN_PROGRESS.
No assigned worker and no active research jobs. Root AGENTS/GOALS/PLAN own the
priorities and caps. Active stage: local_artifacts/fsgr_research/
20261105_reliable_allocation_v1/.

R0/R1 complete; R2 PASS4/4 with61–79% lower repeated-run training-loss RMS
under exact topology replay. Read r2/DECISION.md, COMPLETION.json and diagnostics/.
All16 forks/A6000 audits passed;0.435GPUh; no repairs. Existing94quality results
remain mixed and unchanged. No new held-out metric has been evaluated in R2.

Read r3/DESIGN_REVIEW.md, RELATED_WORK_PRECHECK.md, RELATED_WORK_ADDENDUM.md,
RELATED_WORK_STOCHASTICITY.md. Full text is inaccessible for some close primary
papers; abstract-level summaries are labeled. Do not call generic variance/EMA,
multiview support, frequency allocation or local-loss benefit scoring novel.
A stateless RNG coupling alone need not improve marginal expected quality.

Owned next deliverable: one actual deployable rule/equation, exact settings,
source/input-pinned child spec, one mechanism-removing ablation, and closest
primary-method comparison. No candidate or child experiment is frozen yet.
Do not launch30fits before this design gate and correctness probes. Pilot cap
30scientific fits+at most6short correctness probes,36GPUh,2concurrent A6000,
ml_at_uva. Tail/mean/resource/ablation gates remain exactly as root PLAN.
Failed scientific gate or exhausted cap ends the cycle at R5. Do not switch to
structural preservation/image efficiency without a new design decision.

## Update: method frozen; DESIGN PASS_TO_CORRECTNESS

Read active r3/METHOD_SPEC_v1.md, METHOD_SETTINGS_v1.json and DESIGN_GATE.json.
Joint refinement trust gate previews the full native clone/split/prune transaction
on two fitting cameras, commits iff max displacement/error<=.25, else exact rollback.
Native optimizer/loss and opacity resets unchanged; unbounded acceptance is the
mechanism ablation. Four arms plus repeats give the frozen five-arm30-fit campaign.
Eight CPU checks pass. Child sources and inputs: r3/campaign_v1/{t02,t04}/PLAN.json.
Next: submit the six frozen GPU canaries, then global correctness gate; final fits
release automatically only if all six pass. No quality outcomes existed at freeze.
Prior design-in-progress paragraphs above are historical; this is current status.

Submission update: canary arrays22527167(t02)/22527168(t04), global gate22527169.
Eight CPU tests passed; complete-state/preview/batch parity still requires GPU proof.
Read campaign_v1/EXPOSURE_LEDGER.json for separate train/teacher/calibration inputs.
