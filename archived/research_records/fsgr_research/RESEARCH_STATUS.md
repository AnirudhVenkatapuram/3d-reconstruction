# Autonomous FSGR research

Latest update: 28 October 2026 UTC. **No reliable positive FSGR method result is established.** Paper2 compares FSGR against Splatfacto using the same WRIVA poses. [CURRENT.json](CURRENT.json) has an authoritative `active_research` section; older compatibility fields may point to completed studies.

The rank, coupled-depth and gradient-routing confirmations are complete and do not establish reliable gains. Initialization improves some held-out DreamSim means but worsens other metrics or dense fidelity. Frozen camera-clearance cleanup passes per-view gates on some held-out fields, while harming the best dense field. These results and their failures are retained in the [working manuscript](../../github/jhapl-nerf/papers/paper2/working_draft.md) and [generated tables](../../github/jhapl-nerf/papers/paper2/results.md).

The unpaired empty-space training screen is complete. Dense DreamSim is 0.147163/0.197022/0.091712 for weights 0/0.0001/0.001; held-out is 0.282016/0.306708/0.301566. Both active settings fail the all-reference gates. The dense improvement is mostly partial recovery of one severely blurred parking view. [All-view panels](20261028_free_space_visual_review/index.html) retain every scored view. Reconstruction arms use A6000, held-out arms A40; cross-protocol effects are confounded with hardware. Same-GPU canaries also diverge before guidance starts. Historical old/fresh controls sometimes differ in GPU model and build metadata, so their quality gaps cannot isolate stochastic variability or a depth-render-channel effect.

The next [paired experiment](20261028_paired_free_space_v1/DECLARATION.json) branches from complete saved native step1000 state. Six canary forks pass component-state and exact first-render/camera/prior-sample checks. The same-source repeat canary22092525 passed and released full array22092589 (four cases: initial seeds42/43 ×both protocols, each weights0/0repeat/0.0001/0.001; A6000; accountml_at_uva; concurrency2). Duplicate zero-guidance forks measure residual CUDA trajectory drift. The first two full cases are running; full quality results remain pending. CPUcollector22092615 records all arms afteranycompletion, including missing/failures. No reporting-test evaluation is invoked for these new branches.

Locked camera-clearance confirmation is complete. The quarter-radius mask lowers both t04 means (0.424391→0.414429,0.390581→0.388935) but worsens both t02seed43 means (0.267722→0.275591,0.281891→0.283997); all four original per-view gates fail. Baseline pixels and DreamSim weights match; no SGD and all Gaussian parameters restored. Job22092568 rendered all fields then failed because root used the wrong scoring interpreter. Recovery22092803 scored saved PNGs only and completed0:0. [Full results](20261028_camera_clearance_confirmation_v1/RESULTS.md). No universal cleanup or geometric-accuracy claim is supported.

The [component coverage audit](../../github/jhapl-nerf/papers/paper2/ABLATION_COVERAGE_AUDIT_20261028.md) found a remaining essential gap: historical original-component runs and sweeps completed on older TEST-scored packs; they do not complete the current canonical validation-only five-arm matrix. Current saliency evidence is continuation-based. Canonical native/disabled/L1/ADC/feature/Full canaries22092881 are running (t02seed42,bothprotocols,601steps,A6000,12tasks%2). Both native controls passed. CPUgate22092882 releases eight cheap30k runs only after all12 canaries pass. Four feature-heavy full tasks remain prepared/unsubmitted pending measured resource review. [Frozen plan/execution](20261028_wriva_original_components_v2/execution.json). Do not present newer depth/routing/free-space controls as the original FSGR ablation.

Paper1 now has216/216 completed mixed-hardware cells, three true initial seeds, and complete metric/control collection. A separate GPU-only-selected A6000 cohort preserves111 existing A6000 results and reruns105other-GPU cells (array22092492%3, collector22092493; ml_at_uva). Pending tasks haveNice1000 to prioritize FSGR short checks. All original outputs are preserved. t04COLMAP scores only3/30targets, unlikeWRIVA/VGGT30/30. Calibration sees evaluation RGB even in renderer-heldout tracks; two captures remain one site. [Audit](../../github/jhapl-nerf/papers/paper1/COMPLETION_HARDWARE_AUDIT_20261028.md).

The new [19-page Paper1 workingPDF](../paper1_publication/manuscript_working_20261028/manuscript_working.pdf) compiles all216 current results with hardware/coverage limitations and historical pilots in appendix; previousPDF,manifests,metrics,exports preserved by hash. [Canonical humanreview](../paper1_publication/human_review_canonical_20261028/index.html) has80panels,364predictions/116explicitmissingof480slots,0waiting, no ratings fabricated. Authors and human ratings remain pending. Agent visual inspection is not human verification. Teacher self-consistency and camera tours have no ground-truth geometry. Preserve reporting/validation distinctions, all failed views, historical exposures and hardware limitations.

The material below records the earlier October 19 studies and their limits. t02 and t04 are different captures of the same campus, not independent sites.

Updated 2026-10-19T19:37:07.830354+00:00

## Results so far

| Experiment | Validation DreamSim (lower is better) | Decision |
|---|---:|---|
| Frozen Splatfacto checkpoint | 0.0777647 | Reference |
| Dense bounded photo adapter | 0.0746198 | Loses to ordinary continuation |
| Matched-target VGGT adapter | 0.0745705 | Only0.07% better than matched photo control,5.7x loop time; stop |
| Adaptive shared spatial field | 0.0779879 | Worse than dense photo and slow; stop |
| Ordinary SH-only appearance fit | 0.0736957 | Loses to full continuation |
| Full native continuation, original background | 0.0619797 | Strongest validation control |
| Full native continuation, fixed background | 0.0623639 | Background-matched reference |
| Post-hoc colors-only replacement | 0.0760128 | Diagnostic hybrid |
| Post-hoc geometry-only replacement | 0.06510 | Diagnostic hybrid; motivates retraining controls |

The confirmed FSGR preprocessing mismatch is fixed: feature targets now use the actual training GT and matching resize. Original cache targets differed by0.0801–0.2096; aligned preprocessing reproduces cache targets at~2.5e-7. Matching alone did not make the guided adapter competitive; weighted VGGT image gradients are28–89x photo gradients on six audit views. Feature-gradient projection and shared spatial appearance have failed their predeclared gates.

Native continuation preserves loaded Adam moments and counters after repairing optimizer references to replacement checkpoint Parameters. Six groups advance30000→30600, geometry changes, and sampled training camera order matches the adapter. All controls use600 extra updates. See [completion audit](20261019_appearance_controls/completion_audit.json). Native full continuation explains away the apparent quality advance from the tested appearance adapters.

Six post-hoc attribute replacements completed successfully. Full replacement reproduces the native reference within~9.2e-6 per-view DreamSim. Colors alone retain little of the validation gain, while combined geometry/opacity retains much of it. However,94.9% of the full-native summed validation improvement comes from image90 (only3/5 views improve); see [per-view sensitivity](20261019_attribute_interventions/VALIDATION_SENSITIVITY.md). These are jointly trained values and are not independently retrained ablations. Both splits and parity tolerances are in the [intervention audit](20261019_attribute_interventions/completion_audit.json).

## Completed attribute retraining and current work

Native attribute controls completed and passed frozen-hash/Adam/camera audits. Strongest current validation reference is position-fixed full-color native0.0616927; ordinary full fixed-background native0.0623639.

The [corrected footprint pilot](20261019_footprint_v2/CONCLUSION.md) passed integrity but failed its unchanged quality gate: two variables0.0656231, four0.0640916, eight0.0650438. Initial native render/loss parity is exact, gradient discrepancies<2.6e-5, export/base hashes pass. No replication or allocation expansion. Scale covariance is not near-rank-one (~51% leading energy);~80.4% of Gaussians receive changes.

The [optimizer-history study](20261019_footprint_history/CONCLUSION.md) is complete. Four-variable loaded-state adapter0.0623794 and native0.0623742 agree; native restart0.0640444. All91 tests and native/adapter integrity checks pass. The warm adapter retains95.73% of strongest-reference improvement with14.75x fewer active variables, but misses the original1% quality gate (gap1.113%). This claim is closed; no threshold relaxation, replication or architecture-quality claim. Different hardware and retained inactive native optimizer states prevent an intrinsic speed/memory claim.

[Diffuse-footprint capacity oracle](20261019_diffuse_footprint_oracle/PLAN.md): test7 active variables (DC color3+opacity1+scales3), with11-variable rotation fallback. Positions and all45 angular SH coefficients stay fixed. Preserve native Adam and the original600-view sequence. These are native capacity controls before engineering a new efficient head, not new architecture claims. Same original quality criteria and validation-only selection. All93 tests passed in21590138; GPU jobs21590273–21590274 submitted under ml_at_uva. Summary21590275 and dependent integrity audit follow. The pending CPU launcher was canceled after tests and the identical pinned submitter was run locally to avoid queue delay; metadata records this. Both capacity controls completed and passed integrity. Seven variables qualify: validation0.0614743/test0.0487256; eleven variables0.0617201/test0.0490385 fail the4/5-view criterion. Seven-variable native refinement uses8.43x fewer optimized variables than full native, but is not yet a novel adapter architecture or a speedup/compression result. Its validation advantage over the strongest reference is~0.35% on one scene, with82.8% of baseline improvement from image90. See [capacity-oracle conclusion](20261019_diffuse_footprint_oracle/CONCLUSION.md).

## Artifacts and limits

- [Completed footprint conclusion](20261019_footprint_v2/CONCLUSION.md)
- [Footprint quality/capacity figure](20261019_footprint_v2/quality_capacity.png)
- [Completed optimizer-history study](20261019_footprint_history/CONCLUSION.md)
- [Active diffuse-footprint oracle](20261019_diffuse_footprint_oracle/STATUS.md)
- [Continuation controls](20261019_appearance_controls/RESULTS.md)
- [Continuation figure](20261019_appearance_controls/continuation_controls.png)
- [Attribute interventions](20261019_attribute_interventions/RESULTS.md)
- [Spatial comparison](20261019_spatial_haar_v2/RESULTS.md)
- [Guide comparison](20261019_bounded_matched/RESULTS.md)
- [Active study](20261019_attribute_training/STATUS.md)

No publishable positive architecture is established. Validation is a reconstruction selection subset; original view overlap is intentional. Test is reporting-only. Residual bytes add to the frozen base and do not establish compression. Hardware and timing scopes differ, so no system-speedup claim is established. Generic low-rank SH representations, learned coefficient bases and gradient conflict handling already have close prior art; coefficient low-rank structure alone is not an original contribution. Further claims require stronger-control, multi-scene and seed evidence. Keep failed directions visible.

## Active paired replication

The user authorized continued testing after asking whether post-training refinement is new. That broad novelty premise was corrected: 3DGS-Enhancer and other prior work already refine existing Gaussian scenes. See [novelty assessment](NOVELTY_NOTES.md).

[Fixed replication protocol](20261019_diffuse_replication/PLAN.md): t02 and independent t04, seeds42/17/43,600 updates, native7 versus full59 and position-fixed56. These seeds vary continuation camera order, not initial scene training. Reuse the completed t02 seed42 discovery cell;15 new GPU training jobs plus one t04 provenance/base audit. All account ml_at_uva, A6000/A40,10min caps. Native training/rendering code is unchanged from the93-test implementation. The new collector was checked against all three completed discovery branches, with missing legacy metadata handled using recorded loaded-Adam counters; all discovery integrity checks pass.

GPU jobs21602221–21602236 and dependent report21602237 are queued. t04 branches require afterok of baseline21602221, which checks saved camera transform/scale, original image lists/counts, checkpoint path, six native/render parity views and both split scores. Historical Slurm19829002_3 establishes the original training cd into the t04 pack; only the separate evaluation config resolves its saved relative data path. Original saved config/checkpoint remain untouched. Queue estimates at submission were around16:17–16:24 EDT, not guaranteed. No new outcomes yet. [Live artifacts](20261019_diffuse_replication/STATUS.md).

## Replication outcome review

All jobs21602221–21602237 completed0:0; all288 recorded integrity checks pass. t04 dataparser transform/scale match exactly and render parity max is1.20e-6. [Replication conclusion](20261019_diffuse_replication/CONCLUSION.md) records every outcome and the failed gate.

Candidate7 mean validation DreamSim: t02=0.0621043 versus position-fixed56=0.0623495 and full59=0.0629785; t04=0.2115880 versus0.2127794 and0.2144474. Candidate wins all6 paired comparisons against full native and5/6 against position-fixed56, with8.43x fewer optimized variables than full59. The mean signal repeats, but the combined robustness gate fails: t02 seeds17/43 improve only3/5 views and seed43 regresses image89~17% (+0.0020691). Both larger controls regress this view more. t04 passes all gates. Leave-one-view-out removes the small advantage if image88(t02) or image267(t04) is removed; original means and thresholds are retained.

No execution failures to rerun and no additional training submitted in this review. Efficient-head development remains unqualified under the fixed combined gate; preserving already-good views during continued optimization is the next unresolved question. No architecture novelty, significance, end-to-end speed or compression claim. Seeds vary continuation order, not initial base training. Test remains reporting only.
