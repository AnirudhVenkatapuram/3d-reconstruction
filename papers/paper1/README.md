# Paper 1

**[Current paper, supplement, and reproducibility package](publication/README.md)**

The records below describe the earlier 216-fit benchmark and pilot studies. The publication directory contains the current manuscript and build instructions.


The [CVPR 2027 workshop assessment](CVPR2027_WORKSHOP_ASSESSMENT_20261028.md)
recommends a focused diagnostic case study, identifies the remaining manuscript
and human-review work, and distinguishes workshop proposal dates from paper
deadlines. A specific 2027 workshop has not been selected.

## Current controlled study (v2)

The current cohort is complete: **216/216 renderer fits on NVIDIA RTX A6000**, seeds 42/43/44, preserving 111 prior A6000 fits and replacing 105 other-GPU fits. All 216 per-cell source/metric identities and executed control checks pass. The historical mixed-GPU matrix, its manifests, pilot exports and prior working PDF/source/review remain unchanged; their identities are recorded in the new package's `preserved_prior_artifacts.json`.

Read the [current manuscript source](manuscript.tex), [all-A6000 working PDF](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_harmonized_20261028/manuscript_working.pdf), [readiness and scientific limits](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_harmonized_20261028/readiness.json), and [execution status](RESEARCH_STATUS.md). The [portable working source](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_harmonized_20261028/working_source_NOT_FOR_SUBMISSION.tar.gz) is not a release or submission. The [prior mixed-hardware PDF](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_working_20261028/manuscript_working.pdf) remains historical.

The [new blinded canonical review](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_harmonized_20261028/index.html) covers all 80 full-budget/seed42 targets across captures and tracks: 364 available predictions and 116 explicit unavailable slots. Exact scored PNGs, references, checkpoints and the current summary SHA are recorded. Forms begin blank; historical ratings are not transferred. The [previous canonical review](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_canonical_20261028/index.html) and [historical pilot review](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_pilot/index.html) remain separate.

The separate [blinded AI review](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/ai_review_harmonized_20261028/index.html), [review report](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/ai_review_harmonized_20261028/REVIEW.md), and [filled CSV template](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/ai_review_harmonized_20261028/ratings_ai.csv) cover all 80 panels and 364 available predictions; 116 unavailable slots remain unrated. These exploratory AI annotations preserve the blank human forms and do not satisfy human verification. Method identities remain blinded.

Splatfacto has lower DreamSim in 100/108 matched renderer pairs on six-method common targets; all eight reversals occur in t04 renderer holdout. This is a descriptive result for two trajectories of one campus, not independent-site replication or a representation-family law. COLMAP scores 8/10 t02 and 3/30 t04 targets; full-target WRIVA/VGGT results are shown beside common-support results. Renderer-held-out targets remain visible to calibration. Training GPU balance does not imply calibration hardware balance or deterministic native CUDA training. Human ratings and author information remain pending.

Rebuild the current working package with:

```bash
python papers/paper1/build_publication.py --compile \
  --summary /scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/collection_recovery_v1/results/summary.csv \
  --experiment-manifest /scratch/qzf7nj/wriva/paper1_v2/hardware/20261028_a6000_harmonization_v1/effective_manifest.json \
  --canonical-review-package /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/human_review_harmonized_20261028 \
  --output /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_harmonized_20261028
```

The canonical figure package must match the exact summary SHA. No author identity or human rating is inferred, and nothing is externally published.

## Historical pilot package

**Calibration and Rendering in Outdoor View Synthesis: A Fixed-View Factorial Study**

- [Paper draft](draft.md), with results, protocol, related work, exploratory taxonomy, limitations and appendices.
- [Editable Word draft](draft.docx) and [LaTeX export](draft.tex), generated from the Markdown source.
- [Literature overlap review](literature_review.md), searched 19 October 2026.
- [Evidence/protocol audit](protocol_audit.md), including remaining controls and provenance issues.
- [Machine-readable evidence snapshot](evidence_audit.json), with raw metric/configuration hashes and source paths.
- [Paired renderer contrasts](paired_contrasts.md), derived from the same ten test images.
- [Fresh qualitative observation manifest](qualitative_observations.json), covering one corrected target view across all six cells.
- [Bibliography](references.bib) and [exportable figure](figures/renderer_contrasts.pdf).

The original split-budget issue is resolved for `t02`: training 85/77/64, validation 5, test 10, with byte-identical validation/test transforms and disjoint renderer training. All 18 core runs score the same test stems. The 3×2 table excludes FSGR. Interleaved holdout and `train_incl` reconstruction are separate protocols.

This is a **paper draft backed by pilot results**, not a submission-ready causal benchmark. Existing configurations differ in collider, camera refinement, Gaussian culling and densification. The draft reports these facts, held-out-assisted calibration, and the limited number of captures/seeds. It does not claim the factorial design is new: NVS-HO and Meza et al. are close precedents.

## Rebuild

From the repository root:

```bash
python papers/paper1/audit_evidence.py
# Requires an environment with matplotlib:
python papers/paper1/build_draft.py
# Optional raw-composite audit; requires Pillow and scratch access:
python papers/paper1/audit_reference_pixels.py
```

The audit requires raw scratch artifacts referenced in the CSVs. The table/figure builder uses checked-in CSVs; the stored audit snapshot remains readable without scratch access. The audit never launches training or changes experiment packs.

For the current machine, matplotlib is available in `/home/qzf7nj/.conda/envs/ns2/bin/python`. Export from the paper directory:

```bash
pandoc draft.md --standalone --resource-path=. -o draft.docx
pandoc draft.md --standalone --resource-path=. -o draft.tex
```

The Word file is editable; the LaTeX file is a generic export, not a venue template. No TeX engine is available in the current shell, so no full manuscript PDF has been compiled. The standalone figure PDF is available. Update the source Markdown, rebuild the tables/figure if needed, then regenerate exports. The bibliography is supplied separately; prose currently uses direct source links.

No source experiment results or historical taxonomy labels were overwritten. Existing unrelated FSGR work was left in place. The initial draft preparation launched no GPU jobs; the later authorized v2 execution is tracked in `RESEARCH_STATUS.md` and the submission receipts. No remote repository changes were made.
