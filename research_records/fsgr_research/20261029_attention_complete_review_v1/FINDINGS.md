# Completed attention, quota and transport review

Built 2026-10-29T13:48:02.516655+00:00. All72 held-out fits and270 fixed-crop pairs completed.

All quota count invariants pass across18 runs,136 growth events each; uniform changes zero native selections.
Quota attention mean0.293287 versus quota uniform0.280036. Shifted quota attention0.271641 is better than aligned0.293287 in all three seeds. Quota steering does not rescue the aligned-attention hypothesis.
On t04, native0.406395, disabled0.415200, attention0.434901, error0.409522, attention×error0.411316, shifted product0.396632. Aligned static attention is worse than native in all three seeds; shifted product is better than aligned product in all three.
t02 attention×error crop mean0.200496 vs disabled0.205654; LPIPS0.334196 vs0.342182. Whole-image DreamSim0.289431 vs0.280632. Crop DS improves in two of three seeds, with small aggregate gain and no statistical significance claim.
The fixed crop comparison was declared before crop scoring, after earlier whole-image results and qualitative review. It is exploratory, not preregistered independent importance evidence.
The original native/disabled controls remain separate because their optimization trajectories differ numerically. No claim that the entire difference is an architectural benefit.
Both captures share one campus. Held-out teacher/student RGB isolation is enforced; reporting images remain unscored.

## Per-seed local/global deltas against disabled

- Seed42: whole -0.020279; crop +0.009889.
- Seed43: whole +0.050717; crop -0.001440.
- Seed44: whole -0.004041; crop -0.023922.

## Same-view checks and AI visual assessment

Four of15 seed/view comparisons have better crop DreamSim and worse whole-image DreamSim for attention×error versus disabled: seed42/076, seed43/061, seed44/020 and050. These examples were selected after crop scoring; they are not independent confirmation. All15 pairs remain in RESULTS.json.

- t02_s42_image_000076: Facade and doorway remain recognizable across methods. Lettering is distorted in all predictions; the crop improvement is subtle and does not establish better legibility. Plants/foreground remain smeared.
- t02_s43_image_000061: Attention-error has a less obstructed central doorway than disabled. Whole-image foreground and sky still show severe shards and incorrect appearance. This is the clearest qualitative local/global example among the four same-view metric tradeoffs.
- t02_s44_image_000020: All methods preserve facade organization. Small differences in window frames/bicycle silhouettes are visible, but no decisive readability improvement is apparent at contact-panel resolution.
- t02_s44_image_000050: Window frames remain blurred and partly doubled across methods. Attention-error has slightly more coherent divisions in places, with substantial residual distortion; it does not restore the missing person.

The clearest inspected case is seed43/061: a less obstructed doorway alongside severe global artifacts. The other three tradeoffs are subtler; metric gains should not be described as proven sharper text or better readability. Full notes are in AI_VISUAL_REVIEW.json.
