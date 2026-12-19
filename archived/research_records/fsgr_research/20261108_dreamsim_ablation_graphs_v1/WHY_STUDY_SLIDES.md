# Slide guide: from mixed FSGR results to the current “why” study

This short deck explains the motivation and design of the current controlled study. **It contains no new causal-study quality results.** Do not present the running discovery campaign as if it had already confirmed the hypothesis.

## Slide 1 — What was the problem?

**Visual:** Optional. Use a simple pair of renderings or no visual. The key is the question.

- We want a 3D scene model to render views it was not trained on.
- FSGR adds guidance from a frozen image model to Gaussian Splatting training.
- Earlier tests found that some FSGR settings helped in some comparisons, while other settings hurt or changed direction.
- The practical question is not only “Did one variant score better?” It is “What part of training made it help in that setting and hurt in another?”

**Plain terms:** A *held-out view* is a target photo excluded from renderer training. A *Gaussian* is one small 3D colored blob used to represent the scene.

## Slide 2 — What did the earlier evidence leave unanswered?

**Visual:** Optional simple “mixed results → unanswered cause” flow.

- The 94-fit AUTH-94 campaign and other ablations tested feature losses, attention maps, image-error maps, shifted maps, dropout, and combinations.
- Some shifted-map and combination variants had lower held-out DreamSim means on t02.
- Feature-only guidance lowered DreamSim on dense training-view reconstruction in one result, but did not consistently improve held-out views.
- The full FSGR combinations did not show a consistent improvement over native training.
- Results varied by capture, seed, view, and training protocol. Native and disabled repeats also differed.
- These results are useful clues, but they do not identify which training change caused the effect.

**Plain terms:** DreamSim compares a rendered image with its reference; lower is better. *Native* means standard Splatfacto training. A *repeat* reruns a control to estimate ordinary training variation.

## Slide 3 — The research goal

**Visual:** Put the research question in a large text box.

> Under what conditions does feature guidance change from helping to harming held-out view quality, and which interaction in training causes that change?

- The goal is to understand a controlled training effect, not just to find one best score.
- “Condition” first means a training setup—such as whether the growth map is off or on—not a universal type of scene.
- “Help” and “harm” are defined by changes in held-out image quality under specified training policies.
- A better method would be useful, but a new method is not required if the study establishes new, controlled, independently confirmed knowledge.

## Slide 4 — What does “map off” versus “map on” mean?

**Visual:** Recommended small diagram: three panels showing a training photo → an attention heatmap → Gaussian growth, with the “off” path bypassing the heatmap.

- Gaussian Splatting uses *Adaptive Density Control (ADC)* to decide which 3D blobs to copy, split, or remove during training.
- **Map off:** ADC uses its ordinary native growth rule. No attention map changes the growth threshold.
- **Map on:** A frozen image model produces attention priorities over training-image regions. Those priorities are projected into the growth process so some visible Gaussians receive different growth scores.
- In the current design, the map also changes the threshold: `base threshold / (1 + 0.25 × mean priority)`. This can make growth easier overall as well as steer it toward certain regions.
- Therefore map-on tests two effects together: *where* growth is favored and *how much growth pressure* is applied. It is not a pure test of spatial targeting alone.
- The map is based on training views. Held-out target images are not supplied to the feature teacher or renderer during training.

**Plain terms:** A *growth threshold* is the cutoff a Gaussian’s growth score must pass before ADC considers it for cloning or splitting. Lowering that cutoff makes growth easier.

## Slide 5 — What feature-gradient routes are being separated?

**Visual:** Recommended two-lane diagram: “change blob parameters” and “change blob growth scores,” with feature-gradient arrows switched on/off.

- Feature guidance creates a gradient: a signal saying how model values should change to reduce feature mismatch.
- One route sends this signal to the optimizer, which changes Gaussian positions and appearance.
- A second route sends a direct feature contribution to ADC’s growth statistics, which influences which Gaussians are considered for growth.
- **C00 sham:** Runs the feature computation but applies no feature gradient to either route.
- **C10:** Applies feature gradients to parameter updates, but not directly to ADC statistics. Later growth may still change indirectly when the updated scene changes ordinary RGB gradients.
- **C11:** Applies feature gradients to both parameter updates and direct ADC statistics.
- **CS:** Keeps the parameter update but gives ADC a global gradient-magnitude control. It tests whether overall signal size explains the result without the feature map’s spatial pattern.
- **N and Z controls:** N is actual native Splatfacto. Z is the guidance-disabled FSGR wrapper. They help distinguish the native model from effects of the wrapper path.

## Slide 6 — What is the current discovery experiment?

**Visual:** A simple matrix: rows “map off / aligned map on,” columns “t02 / t04,” annotated “44 fits total.”

- The current core contains 44 training fits: 24 map-off, 16 aligned-map, and four extra map-off repeats for native and sham controls.
- It compares t02 and t04, two real capture sequences from one campus, with seeds 42 and 43.
- All arms use the same planned extra computation and start from a shared restored training prefix. Correctness checks compare gradients and training signals at the same state.
- The four repeats estimate execution sensitivity only for selected controls. They do not estimate repeat variability for every feature arm.
- The study is exploratory discovery. The small matrix cannot alone establish broad generalization or guarantee precise estimates.

**Plain terms:** A *seed* changes the randomized training choices. An *execution repeat* reruns a nominally identical case; it measures variation that can occur even without intentionally changing the seed or treatment.

## Slide 7 — What would count as an answer?

**Visual:** A three-step flow: “route effect” → “map changes route effect?” → “independent scene check.”

- The main comparison asks whether changing the feature-gradient route changes held-out quality.
- The interaction asks whether that route effect differs between map-off and aligned-map conditions.
- An interaction alone is not sign reversal. To say “helps here, harms there,” benefit and harm must each be supported separately in their stated conditions.
- A numerical result must survive native, wrapper, sham, repeat, and gradient-magnitude controls.
- The intended confirmation uses six fixed external scenes with strong camera initialization, after their image, camera, teacher, and exposure checks pass.
- The exact claim and analysis must be frozen before the confirmation outcomes are viewed.

**Plain terms:** An *interaction* means the effect of one change depends on whether another change is present. *Independent confirmation* means testing the frozen claim on scenes that did not choose or tune it.

## Slide 8 — Current status and honest limits

**Visual:** Simple status board with “Discovery running,” “External prefixes ready,” and “Confirmation gated.”

- The 44-fit discovery array is running; its terminal audit is pending. No quality result from that array is reported here.
- Twelve short native prefixes for the fixed external scenes have completed. They prepare starting checkpoints; they are not outcome fits or proof of confirmation.
- External-scene confirmation remains gated on discovery audit, a frozen claim, and detailed input/camera/teacher/exposure checks.
- t02 and t04 come from one campus, so they are not independent sites.
- Reporting images have historical exposure that must be disclosed and audited before they can be described as fresh.
- DreamSim is an image-similarity metric; it does not establish human preference or geometric accuracy.
- If the estimates stay too uncertain, report that as inconclusive precision. Nonsignificance does not prove no effect or equivalence.

## Optional closing statement

“The earlier ablations showed that feature guidance can change results, but not why. The current study separately controls whether feature gradients update the scene parameters, directly influence Gaussian growth, and interact with an aligned growth map. It is designed to test that explanation; results are not available yet.”
