# P1-VISUAL — Paper 1 offline visual explainer

Owner: /root, this Paper 1 explainer conversation. Date: 5 November 2026.
Status: COMPLETE; local artifact only. User requested the HTML and all companion
items together under local_artifacts/downloads. No hosting or publication.

## Deliverables

- Folder: local_artifacts/downloads/paper1_visual_explainer_20261105/
- Entry: index.html, a self-contained offline HTML with embedded CSS, JavaScript,
  quantitative data and 404 unique image previews.
- Archive: local_artifacts/downloads/paper1_visual_explainer_20261105.zip
- Working manuscript PDF, original summary/common-support CSV snapshots,
  manuscript/reference context, README, provenance.json and FILES.json accompany it.
- source/ contains the builder, HTML/CSS/JS and browser QA source; qa/ retains
  browser/artifact checks and seven desktop/mobile screenshots.

## Scope and evidence

Fourteen detailed chapters explain the research question, calibration/rendering
pipeline, image exposure, spatial sampling, 216-fit matrix, coverage, metrics,
interactive results, paired contrasts, all 80 target panels, failure definitions,
controls, claim boundaries and source context. Scored predictions are visibly
separate from unavailable camera targets. The labeled educational image lab is
not a blinded rating instrument; existing review forms/keys/ratings are unchanged.

Evidence is the 28 October 2026 all-A6000 cohort. Canonical summary identity:
034376f6a3cc6fc7c59ef65cb93d7d8ca4aca620da0437cc2e19d9dc6ddf6ee5.
There are 216 conditional rows, 216 common-support rows, 108 matched renderer
contrasts, 80 full-support seed42 panels, 364 predictions and 116 unavailable slots.
All 404 unique original PNG hashes were checked before making resized WebP display
previews; all scores remain original scored-image metrics. The 100/108 descriptive
DreamSim result and localization of eight reversals to t04 holdout are checked.

## Validation

- Chromium file:// execution with offline network emulation; zero HTTP requests
  or JavaScript exceptions.
- All 96 result filter combinations, 18 camera-map combinations, 12 exposure
  combinations, all 80 panels and all 364 available predictions exercised.
- Explicit unavailable-target UI and prediction/reference wipe checked.
- No document-level horizontal overflow at 390/768/1440px.
- Mobile results use dedicated readable labels; desktop/mobile screenshots
  inspected. The final subsequent change only aligned chapter-navigation numbers;
  source hashes/anchors were rechecked and final screenshots regenerated.
- All retained source-input hashes and companion CSV hashes checked. ZIP integrity
  and its contained HTML identity checked at packaging.

## Boundaries and continuation

No experiment, raw image/metric, manuscript, root GOALS/PLAN, or existing review
artifact was modified. No GPU/CPU research jobs were submitted or canceled; active
Paper 2 jobs are outside this task and remain owned by the master conversation.
No external messages, Git push, hosting, publication or submission occurred.
An initially created new builder in papers/paper1 was moved to the downloads
folder before delivery; no explainer files remain in the repository.

Next eligible action: user reviews the local HTML; make requested presentation
changes in a new dated artifact version while preserving this delivered package.
The guide remains a one-site diagnostic case study; authors and human verification
are pending per the frozen manuscript snapshot. No new experiment is authorized
by this explainer task.
