# Why the research moved from ablations to a controlled causal study

**Current research direction:** Explain when feature guidance changes from helping to harming unseen-view rendering, and identify which interaction in training changes its effect.

**In one sentence:** The old tests found that some FSGR settings helped and others hurt, but could not tell which part of training caused the difference; the new study changes specific feature-gradient routes and the growth-map condition while holding the rest of training as steady as possible.

**Status snapshot:** 8 November 2026. The user-directed 44-fit discovery array (Slurm 22644544) is running. Twelve short, unguided native prefixes for the fixed external scenes (22651369) have completed. A terminal audit of the discovery array is pending (22652190). No discovery-quality conclusion or independent confirmation is available yet. The study design is documented in the root `GOALS.md` and `PLAN.md`; this note explains the logic in presentation-friendly terms.

## Motivation: what the earlier FSGR results showed

Earlier FSGR tests included feature-matching losses, attention-based growth guidance, RGB-error guidance, shifted-map controls, dropout, and combinations of these components. The AUTH-94 campaign completed 94 fits. Other campaigns tested three-seed attention and dropout variants, plus one-seed feature-weight and component studies.

These experiments produced useful clues. For example, shifted attention/error quota and shifted attention×error with dropout had lower held-out DreamSim means in selected t02 comparisons. Feature-only β=1e-5 lowered the mean on dense training-view reconstruction. But the pattern changed across held-out versus reconstruction protocols, t02 versus t04, and feature combinations. Full FSGR did not give a consistent native-relative improvement; aligned attention often lost to simpler controls; and some gains came with regressions on other views. Ordinary native and disabled repeats also differed.

So the old results establish that **the outcome depends on the tested configuration**. They do not establish why. A lower score for one FSGR variant can come from feature information, a changed growth rule, a change in gradient scale, a different training trajectory, run-to-run sensitivity, or several of these together.

## Main question

> Under what training conditions does feature guidance help or harm held-out view quality, and which interaction in training changes its effect?

“Help” and “harm” refer to changes in a predeclared held-out image-quality outcome under specific training policies. The first condition is a training configuration—not a rule that classifies every scene as safe or unsafe for feature guidance.

A *causal study* here means that the team deliberately changes one specified route by which feature gradients enter training, while matching the starting state and controls as closely as possible. It does not mean that a finite experiment proves a universal mechanism.

## Plain-language model of the proposed mechanism

The scene is represented by many small 3D colored blobs called **Gaussians**. During training, the model adjusts their positions and appearance. It can also add, split, or remove Gaussians to represent the scene better. This adjustment process is **Adaptive Density Control (ADC)**.

Training has two relevant routes for feature gradients. A **gradient** is a training signal that indicates how changing a model value would change its error.

1. **Parameter-update route:** Feature gradients can change the Gaussian parameters—such as position, color, opacity (how transparent a blob is), scale, and rotation—through the optimizer. The optimizer is the training rule that applies gradients to model values.
2. **Direct growth-statistic route:** Feature gradients can contribute directly to the scores ADC uses to decide which Gaussians to clone or split. A clone copies a Gaussian; a split replaces one Gaussian with smaller ones.

The study independently changes these routes. It also tests whether the **growth map is off or on**. This helps separate several possibilities:

- Feature guidance may help when it changes the rendered scene through parameter updates.
- It may help or harm when it also changes which Gaussians receive growth.
- A growth map may change the feature effect.
- Apparent gains may instead be explained by general gradient size or ordinary numerical/run variation.

### What “map off” and “map on” mean in this study

- **Map off:** ADC uses its ordinary native rule to decide which visible Gaussians are candidates for growth. There is no attention-based spatial map changing the growth threshold.
- **Map on:** A map made from attention in the frozen VGGT image model gives different image regions different growth priorities. The map is made from training views, then projected into the scene's Gaussian-growth process. It does not inspect held-out target images.
- **Important detail:** In the current study, map-on uses the historical threshold rule `threshold = base threshold / (1 + 0.25 × mean priority)`. A larger average map priority lowers the threshold, making growth easier overall; the spatial pattern also changes where growth is favored. Therefore map-on tests a **combined change in location and growth pressure**. It does not isolate location-only targeting.
- The primary map comparison is **native thresholding versus this aligned attention-map threshold policy**. “Aligned” means the map stays over the image locations from which its attention was computed. Shifted maps appeared in older discovery ablations, but are not the primary map-on condition and cannot be promoted because a shifted result happens to look favorable.

In simple terms: map-off asks “where would the normal growth rule add detail?” Map-on asks “what changes if attention both steers growth toward particular training-image regions and makes growth easier according to the map's average strength?” The study must report it as that combined policy.

Turning off the **direct** feature-to-ADC route does not freeze the scene’s later population. Feature-updated parameters can still change RGB gradients and therefore indirectly affect later growth. The causal result is a comparison of complete training policies, not a percentage of quality change uniquely “mediated” by one route.

## Current 44-fit discovery core

The current core has four types of cases:

- **24 map-off fits:** t02 and t04 × seeds 42 and 43 × six route/control arms.
- **16 aligned-map fits:** t02 and t04 × seeds 42 and 43 × four route/control arms.
- **4 additional execution repeats:** map-off native and live-sham cases for t02 and t04 at seed 42.

The route arms in the current amended core are:

- **N:** Actual native Splatfacto. It has the ordinary photo loss and native adaptive-density control, with no feature teacher.
- **Z:** FSGR wrapper with feature guidance disabled. This checks the wrapper and matched execution path separately from actual native Splatfacto.
- **C00:** Live-graph sham. It calculates the feature signal and runs the extra feature computations, but applies no feature gradient to parameter updates or direct ADC statistics. It controls for the cost and side effects of running the feature machinery itself.
- **C10:** Feature gradients affect Gaussian parameter updates, but are blocked from the direct ADC statistic. The scene can still grow differently later because its changed parameters can change ordinary RGB gradients.
- **C11:** Feature gradients affect both Gaussian parameter updates and the direct ADC statistic used to choose growth candidates.
- **CS:** A global visible absolute-gradient-magnitude control. It matches an overall gradient-size signal without using the feature map's spatial pattern. It tests whether a result could come from broadly increasing or decreasing growth pressure rather than from which image regions the feature signal highlights.

The core matrix removes C01 from the earlier design. Do not include it in descriptions of the current 44-fit core. The current 44-fit core also omits CS from the map-off discovery cells; CS is present in the aligned-map cells. Later confirmation includes CS in both map contexts as prescribed by the plan. Exact rows, implementation and pairings are in `user_override_20261107_v1/discovery_core44_v1/CORE_MATRIX.json` and the frozen worker/source locks; the short labels should always be interpreted with those records.

The four additional repeats help estimate execution sensitivity for native and sham controls. They do **not** estimate repeat variability for every feature arm. There is one fit per core row; the two seeds and two campus captures provide limited discovery replication, not broad population-level evidence.

The 44-fit core is a user-directed amendment to the earlier B2/B3 design. It is not the former 32-fit draft and not the old 94-fit AUTH-94 campaign. The active root plan says the claim and analysis must account for that reduced matrix before drawing conclusions. In particular, do not treat completion of 44 tasks as equivalent to confirmation or sufficient statistical precision.

## Controls and practical meaning

- **Native:** The actual standard Splatfacto model and its normal training process. This gives practical renderer context.
- **Feature-free/wrapper control:** Runs the relevant FSGR-capable path with no applied feature guidance. It is separate from native because the wrapper or extra computation can affect numerical trajectories.
- **Live sham:** Executes the feature computation and graph but applies zero feature gradient. This checks whether simply running the feature path changes results.
- **Route controls:** Assign the same feature gradient to different destinations—parameter updates, direct ADC statistics, both, or neither.
- **Global magnitude control (CS):** Applies a global scaling/energy alternative to test whether a result comes from broadly changing gradient size rather than spatially meaningful feature information.
- **Growth map off/on:** Off retains native growth thresholding. On uses the frozen aligned attention-based policy. Under the current historical policy, this changes both the spatial target and overall growth pressure; it is not a spatial-only intervention. See the plain-language definition above.
- **Execution repeats:** Re-run a control from the restored setup to estimate some ordinary run-to-run variation. Repeats are distinct from changing the random seed.

All arms are intended to use the same additional computation. A diagram of these routes is not evidence that the effect actually occurred; the study checks the gradients and statistics at the real training callbacks.

## What the study measures

The primary outcome is **held-out mean DreamSim**, using the frozen metric setup. Lower DreamSim means the rendered held-out images are more similar to their references under this image metric. The analysis must retain per-view tails and also report PSNR, SSIM, LPIPS, Gaussian counts and resource costs, including conflicts between metrics.

A **condition interaction** asks whether the effect of a feature-routing policy changes when the growth map is on rather than off. An interaction alone is not proof of sign reversal. To say that guidance changes from helping to harming, benefit and harm must each be supported separately in the predeclared contexts with uncertainty intervals and practical margins.

A contrast that turns the direct feature-to-ADC input off while keeping the feature parameter route active estimates the effect of that policy change over the subsequent training trajectory. It does not keep all later Gaussian populations equal and does not identify a unique “percentage due to ADC.”

## Study sequence and gates

The intended sequence is:

1. **Correctness and source/data checks:** Verify restored training state, first rendered RGB and loss, gradient-route parity at the same state, teacher/input locks, callback behavior, checkpointing, fresh-process evaluation and metrics.
2. **Discovery:** Run the frozen t02/t04 route and map conditions. Preserve all seeds, repeats, negative results, failures and resource outcomes.
3. **Freeze the claim:** Before looking at fresh external-scene outcomes, choose the exact headline, contrast family, direction and falsifier from the discovery evidence. Do not promote a favorable shifted-map null into the primary aligned-map condition.
4. **Independent confirmation:** Use the six fixed external scenes—bicycle, garden, room, train, truck and playroom—with strong SfM initialization and the frozen training arms. Detailed input/teacher/camera/exposure checks must pass before this stage opens.
5. **Transfer checks:** Separately test an implementation change and a feature-objective change. These panels ask whether the explanation survives those changes; they are not a leaderboard.
6. **Synthesis:** Report supported explanation, scoped finding, no new explanation, imprecise result, or infrastructure/data gap. State whether the main-conference objective remains unmet.

Passing a correctness check allows the next specified gate to be considered. It does not establish a scientific effect or independently authorize an unopened phase.

## Current execution state and limits

As of 8 November, Slurm array **22644544** is still running. Several array tasks have completed, several remain running/pending, and the dependent terminal audit **22652190** is pending. The task outcomes have not yet been fully collected and audited, so this README reports no 44-fit quality finding. The 12 external native prefixes completed, but they are initialization checkpoints only; they are not confirmation outcome fits.

The project permits at most 16 concurrent project GPUs globally under the latest user override. The core array is throttled at 14 while the external prefix lane used 2. The core worker is frozen to A6000. Preserve every failure and allocated GPU time.

Other limits:

- t02 and t04 are two captures from the same campus, not two independent sites.
- AUTH-94's 94 fits are not 94 independent replications.
- Historical reporting images had prior exposure in separate target-included training/evaluation work. Any later evaluation must disclose and audit that history before calling it fresh.
- External scenes use supplied SfM cameras that were estimated with target images. This calibration exposure must be disclosed separately from renderer training and teacher context.
- For train/truck, the selected proportional camera-resize convention is documented, but original upstream crop/pixel-origin provenance is not fully known.
- Six confirmation scenes do not guarantee narrow uncertainty intervals or sufficient statistical power.
- No human-preference or geometry claim follows from DreamSim alone.
- The study disables the historical saliency-weighted RGB loss and dropout; it is a controlled route study, not a reproduction of every historical FSGR combination.
- A main-conference contribution requires a new explanation beyond known loss/growth coupling, gradient scaling, densification stochasticity and generic decoupling, plus valid controls and independent held-out support.

## What would count as an informative outcome

- **Supported explanation:** A frozen route-by-condition effect passes controls, has separately supported benefit and harm if sign reversal is claimed, matters in held-out quality, and is confirmed on fixed external scenes. The wording remains limited to tested training policies and contexts.
- **Scoped finding:** A valid effect appears in a narrow context but lacks the prescribed breadth or transfer for the general claim.
- **No new explanation:** The observed effects are explained by controls, known mechanisms, numerical variation or no meaningful route interaction.
- **Inconclusive precision:** The estimates remain too wide to distinguish a meaningful effect from no meaningful effect; this is not evidence of equivalence.
- **Infrastructure or data gap:** Required trainer, restore, teacher, exposure, camera, scoring or input gates fail.

The scientific aim is understanding. A better-performing method is welcome but optional. A result that only says “some runs vary” is not enough; the work must establish what controlled intervention changes held-out quality, under which tested condition, with independent support.

## Primary records

- Workspace instructions: root `AGENTS.md`, `GOALS.md`, and `PLAN.md`.
- Causal estimands and interpretation limits: `CAUSAL_INTERPRETATION_20261107.md`.
- Latest sequencing and external-scene gates: `b1_master_20261107_v2/USER_APPROVED_SEQUENCING.md`.
- Frozen 44-fit matrix and worker: `user_override_20261107_v1/discovery_core44_v1/CORE_MATRIX.json` and `merged_candidate_v2/`.
- Discovery audit: `discovery_completion_audit_20261107_v1/`.
- External native prefix checks: `b4_native_prefix_execution_20261107_v1/`.
- Earlier discovery evidence: `local_artifacts/fsgr_research/20261101_component_attribution_v1/` and the dated attention/dropout result directories.
