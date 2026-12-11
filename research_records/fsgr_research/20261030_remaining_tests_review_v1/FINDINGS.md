# 30 October2026: completed jobs and human review

66 of78 final30k fits have completed:33 matched-state attention forks,21 t04 replications,4 zero-feature combination controls,8 of20 feature/budget fits. Four heldout100 feature fits are running; eight reduced-budget fits remain queued. Canonical final-report job22176358 still waits for feature collector22176286. This dated snapshot does not replace the final collector. All66 scored endpoints pass final-step, PNG-hash and DreamSim-weight checks. No reserved reporting scores used.

## Matched-state attention: the large original shift gain is not robust

Whole DreamSim means: disabled.271870/repeat.275521, dropout-only.271126, error+drop.282069, aligned.288915/repeat.288538, vertical.285246, horizontal.282693, shifted.282985, residual.280962, template.292588. Shift beats aligned in only1/3 seeds (2/3 against repeated aligned), and worsens both disabled controls and dropout-only means. Original independent-start shift advantage~.0200 becomes~.00593 here. Mean absolute aligned-versus-repeat seed difference~.0203 is larger than that mean shift gap. This is a sensitivity diagnostic, not a formal uncertainty interval or evidence that all attention mechanisms are useless. Row-profile subtraction does not establish a gain over the simpler controls. SSIM can improve while DreamSim/LPIPS worsen; all metrics are retained.

## t04: no transfer advantage

Zero.406502/repeat.370207, dropout-only.401049, attention alone.426647, aligned+drop.432346, error+drop.419464, shifted+drop.419139. Neither combined arm beats the repeated zero in any seed. Shift beats aligned in2/3 seeds but remains worse than zero means. t04 is the same campus, not an independent site.

## Feature block: a lower dense mean hides a strong view tradeoff

Only completed seed42 dense/reconstruction: native.148918, disabled.159878, feature1e-6.186851, feature1e-5.131483, Full1e-6.204712, Full1e-5.228897, Full beta0.304077. Feature1e-5 lowers the mean against native, but061 improves.48907→.03788 while055 worsens.09656→.42716, and ALL other4 views worsen. Thus this is an exploratory view tradeoff, not a broadly better reconstruction or heldout gain. Full small-beta improves against its beta0 combination control but remains worse than native/disabled. Heldout100 native.267265/disabled.310038 are finished; its feature fits and the reduced-image comparisons are pending. Never merge dense target-included and heldout scores.

## Human review received and validated

One review,60/60 whole ratings,134/144 region ratings. Five references with12 building boxes; references/panel manifests/source hashes match. No region edits occurred after ratings began; last rating-history region boxes match final boxes. Prior result exposure explicitly marked seen. Missing values remain missing. Primary local summary uses32 region units rated for all4 methods (128ratings), means within each seed/view then equal weight over15 panels. Native clarity1.9944, disabled2.1611, aligned1.8722, shifted2.1056 (0–3 higher better). Whole severity native1.400, disabled1.400, aligned1.4667, shifted1.2667 (lower better). Shift versus disabled local clarity:1panel better,12ties,2worse; no attention-specific human advantage. Shift versus native:4better,10ties,1worse. These are ordinal descriptive summaries from one exposed reviewer, not significance or independent-study evidence.

Crucially, the human images are the EARLIER independent-start models, not the new paired or t04 models. Ratings cannot be transferred to different predictions. They support measuring building preservation separately from whole-image artifacts, but do not establish that aligned attention preserves buildings better than an unguided control.

Missing region entries: p001_D regions1/2; p008_A/B/C/D region1; p009_A/B/C/D region4. Full details in HUMAN_REVIEW_ANALYSIS.json. No raw submission was changed and no score was imputed. Reference-only selection order is documented, but prior exposure prevents a confirmatory importance claim.
