# Paper 1 publication plan

Prepared **19 October 2026**. This document specifies the revised study and manuscript completion criteria; it contains no new experimental results. Existing results retain their historical protocols and pilot status until harmonized reruns finish. See [literature_review.md](literature_review.md) for verified overlap and [protocol_audit.md](protocol_audit.md) for the historical evidence audit.

## Scientific question and contribution

The primary task, following the author's clarification, is **scene recreation**: recover an image-conditioned scene representation that reproduces observed site appearance. Scoring images that also contribute to renderer fitting is valid for that task. It measures fitting/recreation fidelity. NeRF and Gaussian Splatting are commonly optimized separately for each scene, but that fact does not make trained-image fidelity a measurement of unseen-view quality. Camera estimation also consumes imagery for a different purpose; an image can participate in calibration while remaining excluded from renderer fitting. State each exposure separately.

Retain WRIVA/COLMAP/VGGT × Nerfacto/Splatfacto as the core matrix, DreamSim as the prespecified endpoint, and other image metrics as complementary measurements. FSGR remains a separate extension. The paper should contribute a demonstrated answer to: **When do calibration-dependent representation differences reflect successful observed-view fitting, and when do they persist as failures of scene transfer under reduced geometric support?** This is narrower and more useful than a universal winner. The answer may be a robust interaction, an absence of the pilot interaction after harmonization, or a conditional finding confined to specific captures.

The practical output should be a diagnostic decision map: given a capture regime and required coverage, how do fitting fidelity, held-out fidelity, and failure appearance differ? Do not promise an improved estimator or renderer, a new dataset, or a first-of-its-kind factorial protocol.

## Tracks and denominators

Freeze one manifest per capture with image IDs, independent-site identity, camera reference parameters, candidate support pool, diagnostic target pool, and validation pool. Generate one deterministic spatial ordering of the candidate support pool; take nested 100%, 90%, and 75% subsets from that ordering. Geometry for subset construction must use the same WRIVA reference for all calibration methods. Do not let each estimator select its own easy images.

| Track | Renderer input | Scored images | Interpretation |
|---|---|---|---|
| Recreation, primary | Selected support plus fixed diagnostic targets | The fixed diagnostic targets | Observed-view fitting at known target exposure |
| Renderer-held-out, supporting | Selected support only | The same diagnostic targets | Generalization conditional on the stated calibration exposure |
| Strict calibration holdout, optional | Selected support only; geometry calibrated without target images | Same targets, localized against frozen geometry or transformed reference cameras | End-to-end target-image exclusion, if supported by a defensible target-camera procedure |

Report nominal support count, realized registered support count, extra target images included for recreation, and total renderer-fitting count. “75%” means 75% of the candidate support pool; it does not mean 75% of recreation's total fitting images. Targets fixed inside recreation training impose an exposure floor and can geometrically support the scene. Report nearest-support distances both including and excluding these targets so the effect is visible.

To pair recreation with renderer-held-out fidelity, reuse the identical calibration solution and target camera definitions in both tracks, then change renderer exposure only. If targets were included in calibration, label the held-out track **renderer-held-out, target-assisted calibration**. Comparing support-only calibration in one track against target-assisted calibration in another would confound their difference.

Adding target images changes training-set size as well as their identities. Call this difference the **target-inclusion effect**, rather than pure memorization. A focused matched-count control can replace an equal number of support images with diagnostic targets, using a prespecified replacement rule. Do not silently remove support images from the main nested design to manufacture equal counts.

## Prespecified hypotheses and contrasts

Let `D[s,k,p,r,b,t,i]` be per-target DreamSim for scene/capture `s`, training seed `k`, calibration `p`, renderer `r`, support budget `b`, track `t`, and target `i`. Lower is better. Contrasts below first average paired targets inside a capture and seed on declared common support. Report the same contrasts descriptively for secondary metrics.

1. **Calibration-by-renderer contrast.** Define `Delta[p,b,t] = mean(D[Splatfacto] - D[Nerfacto])`. Report pairwise differences `Delta[COLMAP]-Delta[WRIVA]` and `Delta[VGGT]-Delta[WRIVA]`, with all scenes/captures and seeds visible. A sign reversal is an interpretable outcome, not a required result.
2. **Support sensitivity.** For each pipeline, estimate `D[75%]-D[100%]` and `D[90%]-D[100%]` on identical target IDs. Report how the renderer contrast changes between budgets. Nominal percentages are secondary to measured center/orientation/altitude coverage.
3. **Target inclusion.** Define `G[p,r,b] = D[held-out] - D[recreation]` on exactly the same targets. Test whether its magnitude and renderer difference depend on calibration and support. It measures the effect of exposing the target images during fitting, including their added observations.
4. **Coverage and conditional fidelity.** Report registration success, training success, evaluation success, and conditional DreamSim separately. Test whether an apparently favorable score is confined to an easier registered subset.
5. **Failure transfer.** On prespecified matched panels, measure the rate and severity of diffuse detail loss, intruding/streaked structure, haze, transient-object mismatch, and reflection mismatch. Test whether patterns change between recreation and renderer-held-out tracks; do not assign a unique cause from RGB alone.

With few independent sites, prioritize paired scene/capture summaries and seed ranges over a high-parameter omnibus ANOVA. A mixed model may be exploratory once the actual number of independent sites and repeated captures is known. Adjacent frames, multiple captures of the same site, and repeated training seeds are different replication levels. Three captures from one site do not become three independent scenes. If confidence intervals are used, resample the independent site/capture unit consistently with the claim, keeping targets and paired pipeline outputs together; label intervals unstable with very few units. Seed repetitions quantify optimization variability conditional on calibration and split, not calibration or sampling uncertainty.

## One focused mechanistic ablation

The budget ladder changes the observations used by the renderer and, if cameras are re-estimated, the conditioning of calibration. On one or more prespecified stress captures, compare:

| Calibration arm | Camera solution used by reduced-budget renderer | What it diagnoses |
|---|---|---|
| Frozen full-pool calibration | Restrict the 100% solution to the selected 90%/75% support and common targets | Effect of losing fitting observations conditional on the full-pool calibration |
| Recalibrated subset | Re-estimate using the selected support and declared target exposure | Total pipeline response to reduced available observations |

Hold reference pixels, target camera convention, common renderer parameters, and initialization policy fixed. The difference between arms indicates the consequence of recalibration under reduced support; it is not an isolated mathematical pose-error effect when intrinsics or initialization also change. Use a shared initialization or explicitly call it a calibration-pipeline intervention. This ablation is more specific than repeating a now-established contiguous/interleaved comparison.

An additional equal-count altitude/azimuth exclusion experiment would directly intervene on geometry, but is optional. Comparing different existing captures without an intervention supports an association with capture geometry, not causal attribution to altitude alone.

## Coverage-aware reporting

For designated target set `T` and scored subset `S`, report `c = |S|/|T|` and conditional mean `mean(D_i, i in S)`. Include reasons for every missing target. Report paired contrasts on the intersection of scored targets and print that intersection's size. Common-target quality answers a conditional question and does not erase the operational cost of missing views.

Use a coverage–quality plot and per-scene coverage table as primary displays. A secondary sensitivity plot can show `L(lambda) = c * mean(D) + (1-c) * lambda` for explicitly chosen missing-target costs `lambda`. This is a decision cost, not measured DreamSim on nonexistent images; do not assume a universal maximum without verifying the actual metric implementation. Quality-threshold coverage curves, `count(scored and D<=tau)/|T|`, show how much of the designated capture is both served and sufficiently faithful without assigning missing images a perceptual score.

## Figures and tables to finish

| Display | Required content |
|---|---|
| Protocol/geometry figure | Same diagnostic targets in both exposure tracks; nested support at 100/90/75; center and viewing-direction plots, altitude, count and coverage summary |
| Main factorial table | All six pipelines; recreation DreamSim first; secondary metrics, seed variability, scored/designated counts; scene macro-average with per-scene supplement |
| Interaction figure | Paired Splatfacto-minus-Nerfacto contrasts by calibration, budget, and exposure track, with scene/seed points |
| Coverage–quality figure | Conditional fidelity versus served fraction, with missing-target reasons and optional quality-threshold coverage |
| Human verification panels | Reference plus all six cells on identical full images/crops; successes and failures; blinded method keys; exact run/checkpoint/image provenance |
| Transfer panels | Same target in recreation and renderer-held-out tracks at matched settings; highlight observations needing human confirmation |
| Mechanism figure, if run | Frozen versus recalibrated budget curves on the same targets and renderer support |

Choose taxonomy prevalence panels independently of metrics using a reproducible stratified sample across site/capture, geometry, budget and track. Metric-ranked extreme panels can supplement them but must carry selection labels. Keep pilot panels separate from corrected-run panels. Human raters should annotate observable symptoms and severity before seeing method identities or metric rankings; store raw rater records and adjudications. Two raters and agreement measurements strengthen the evidence but are research design choices, not arXiv requirements.

## Practical execution order and stopping conditions

First finish the configuration and pixel-grid controls, determine actual point initialization, and preflight one scene with all six cells. Then complete the primary recreation grid across the available independent sites/captures, repeated seeds, and spatial budgets. Add the paired renderer-held-out grid, prioritizing scene diversity if compute is constrained. Run the focused frozen/recalibrated control before adding more ancillary methods. Keep seeds, subsets, target IDs, convergence budgets, and missing-view policy fixed before inspecting new rankings.

The frozen recoverable-data matrix now contains **216 renderer trainings**: two captures × three seeds × three calibration sources × two renderers × three budgets × two exposure tracks, before calibration jobs and focused ablations. These are two captures of one site, not independent sites. The production manifest and collector distinguish planned, running, completed and failed cells; a listed combination is not a completed experiment. If another independent capture is restored, three captures with both full tracks would require 324 trainings. Estimate runtime from completed controlled runs rather than treating a nominal scene/seed count as an arXiv threshold.

A scientifically complete version requires completed controlled measurements, reproducible provenance, human-verified qualitative evidence, an explicit relation to close precedents, and conclusions supported by the independent units available. If only a few captures of the same site can be completed, frame it as a controlled diagnostic case study and limit generalization. ArXiv does not mandate a number of scenes, seeds, algorithms, or statistically significant findings.

## Manuscript and submission source

Replace pilot statements only when their corrected evidence exists. Main abstract claims must name the task, the actual number of independent sites/captures, seeds, support design, principal paired effect with uncertainty appropriate to that replication, and verified qualitative finding. Remove manuscript-facing TODOs once resolved. The paper can report corrected null results and identify why the pilot ordering changed.

Use formal in-text citations and a rendered reference list. The existing generic `draft.tex` export links sources in prose but does not by itself render `references.bib`. Add the new spatial-holdout precedent to the bibliography. Human authors must supply their names, affiliations and acknowledgments; these cannot be inferred from a workspace username.

Current arXiv source guidance allows `.bib` processing or a matching pre-generated `.bbl`; compile and inspect all citations, tables, equations and figures. Package required TeX/style/figure dependencies with relative paths, include actual qualitative figures, and exclude working logs, unused assets and local scratch paths. PDFLaTeX figures should already be PDF/PNG/JPEG; arXiv does not convert figures during compilation. Inspect the PDF generated by arXiv as well as the local PDF. [arXiv TeX guidance](https://info.arxiv.org/help/submit_tex.html)

The submission needs a topical, refereeable scientific contribution, author registration and possibly endorsement, a distribution license, and author review of title/abstract and compiled files. The author should complete the final submission. [arXiv submission guidance](https://info.arxiv.org/help/submit/index.html)

Disclose significant generative-AI assistance in drafting/code/analysis and distinguish exploratory assistant annotations from human ratings. Each named human author remains responsible for the paper's claims and references. These are explicit arXiv policy points, separate from the optional experimental recommendations above. [arXiv policy](https://info.arxiv.org/help/moderation/index.html#policy-for-authors-use-of-generative-ai-language-tools)

Suggested disclosure, subject to author verification: “The authors used a generative AI coding assistant to help inspect experiment provenance, develop evaluation tooling and prepare manuscript drafts. Exploratory machine-assisted image observations were kept separate from human verification. The authors reviewed the analyses, references and final text and take responsibility for the work.” Change this to reflect actual final use.
