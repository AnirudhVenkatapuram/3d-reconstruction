# Manuscript source and local arXiv package

`manuscript.tex` is the academic working source. It is separate from the existing editable `draft.md` and its export pipeline. It uses numbered `natbib` citations and a rendered `references.bib` bibliography, real tables, the spatial-support figure, and an unrated pilot contact sheet. It explicitly distinguishes the revised controlled protocol from historical pilot results. No corrected result is manufactured to complete a table.

## Authoritative inputs

| Input | Role |
|---|---|
| `manuscript.tex` | Scientific prose and interpretation; human authors must revise this when corrected findings exist |
| `references.bib` | Bibliographic metadata; rendered by BibTeX |
| `evidence_audit.json` plus each referenced raw metric JSON and SHA-256 | Historical pilot tables; these sources retain their original targets, configurations and limitations |
| `spatial_split_protocol_v2.md`, `splits_v2/`, `spatial_splits_t02_audit.json`, `spatial_splits_t04_audit.json` | Revised FPS membership, exposure/count rules and reference-geometry provenance |
| `figures/spatial_splits_v2.pdf` | Camera-support figure, not a renderer result |
| `experiment_manifest_v2.json` | Frozen production experiment inventory; required by the release gate |
| `results_v2/summary.csv` | Corrected results only, when collected; never populated by copying pilot means |
| Local `human_review_pilot/` package | Native pilot image pairs, blind keys and checkpoint hashes; never canonical human evidence |
| `publication_metadata.json` and canonical human-rating JSON | Author names/affiliations and human evidence; authors are deliberately pending and ratings remain blank until actually completed |

The current frozen matrix is **216 renderer cells**: captures `t02,t04`, tracks `reconstruction,heldout`, budgets `100,90,75`, sources `wriva,colmap,vggt`, renderers `nerfacto,splatfacto`, and seeds `42,43,44`. The builder uses those exact dimensions and reports missing combinations. Both captures are from site A01; the count does not establish independent-site replication. If the approved experiment scope changes, update the manifest, builder dimensions, and manuscript together.

Canonical CSV columns are `scene,budget,track,pose_source,renderer,seed,n_scored,n_designated,psnr,ssim,lpips,dreamsim`, plus `status,metric_path,metric_sha256` (aliases `source,source_sha256` accepted). Target denominators are 10 for t02 and 30 for t04. Scores must be finite when `n_scored>0`, and the builder independently checks their raw counts/means. A documented calibration failure may be represented with `status=calibration_failed,n_scored=0`, no invented metrics, an explicit `failure_reason` and accessible `output/cell_failed.json`. Pending, interrupted and runtime-failed cells remain unresolved and block release; they do not become method outcomes by being attempted. Missing rows are not failures automatically. Duplicate combinations, unexpected combinations, incorrect denominators and raw metric hash mismatches also block final release.

## Build the working PDF

From the repository root:

```bash
python papers/paper1/build_publication.py --compile
```

Default output is outside git:

```text
/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/manuscript_working/
  manuscript_working.pdf
  readiness.json
  build_provenance.json
  compilation_output.txt
  working_source/
  working_source_NOT_FOR_SUBMISSION.tar.gz
```

The local engine is Tectonic 0.17.0, downloaded from its [official release](https://github.com/tectonic-typesetting/tectonic/releases/tag/tectonic%400.17.0) into `local_artifacts/paper1_publication/tools/tectonic-0.17.0/`. Its archive SHA-256 was checked against GitHub's published asset digest; `install_provenance.json` records the release URL, archive hash and executable hash. No system packages were modified. The first compile fetches normal TeX support files into Tectonic's cache. Pass `--engine /path/to/tectonic` to use another local installation.

The builder verifies pilot metric hashes, derives all pilot tables, reads any available canonical summary, copies only necessary figures, compiles citations and records input/source/engine hashes. It checks relative `input`, figure and bibliography dependencies. Dataset imagery remains outside the repository. The build does not train, evaluate, deploy, upload, or submit a paper.

For source-only staging, omit `--compile`. The resulting archive is still explicitly a working package. To reproduce the PDF from a staged package alone, extract the archive to a clean directory and run:

```bash
tectonic --keep-intermediates --keep-logs manuscript.tex
```

Ordinary PDFLaTeX/BibTeX also supports these source packages. If using `.bbl`, retain the matching `manuscript.bbl`; otherwise compile the included `references.bib`. Review the compiled PDF after either engine, since line breaks can differ.

## Final-release gate

Generate corrected human panels after collecting canonical results:

```bash
/home/qzf7nj/.conda/envs/ns2/bin/python papers/paper1/build_canonical_review.py
```

Defaults select budget 100, seed 42, both captures/tracks, and first/middle/last designated targets. Pass `--budgets 100 90 75` or other `--seeds` explicitly to expand the prespecified diagnostic sample. The output is `local_artifacts/paper1_publication/human_review_canonical_v2/index.html`. Only groups whose six method cells are complete or documented calibration failures receive panels. Pending/interrupted/runtime-failed groups remain waiting in `review_status.json`; a fully pending matrix produces no panels and disables rating exports. Missing registered targets have explicit unavailable tiles and disabled ratings. Ground-truth pixel equality, source pair hashes, raw metric hashes and exact checkpoint hashes are recorded/verified. The same browser UI used for pilots exports blank-start human ratings tied to the canonical summary SHA-256; no AI labels are inserted. JSON exports, rather than standalone CSVs, carry the summary identity needed by the release gate.

Both publication builders write `machine_failure.json` on unexpected failure; compilation also retains `compilation_output.txt`. This supports a scheduler finalizer without silently presenting a stale PDF as a successful new build.

Author information remains pending at the author's request. When names are supplied, `publication_metadata.json` uses an `authors` list of objects, for example `{"name":"Full name","affiliation":"Institution"}`. Never infer names from a machine username. There is no additional author-approval checkbox workflow in the build tooling.

Canonical human evidence must use the rating structure from the review tooling, have `evidence_status: "canonical_v2"`, include the SHA-256 of the exact current summary as `summary_sha256`, and contain completed human records (`reviewer`, `reviewed: true`, severity 0–3). Preserve sample-selection/provenance records with those ratings. Pilot ratings cannot satisfy this requirement, even if the frame number appears in a future split. The machine check only verifies that completed canonical evidence exists; human authors must assess whether the sample and labels support each manuscript claim.

```bash
python papers/paper1/build_publication.py \
  --human-ratings /path/to/completed_canonical_human_ratings.json \
  --release \
  --output /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/paper1_publication/release_candidate
```

An incomplete release exits with code 2 and writes the concrete blockers to `readiness.json`. A complete release compiles and packages `arxiv_release_source.tar.gz`; it still does not upload anything or guarantee scientific validity/arXiv acceptance. The 216-cell completion check reflects this study's frozen scope, not an arXiv requirement. Replace working/pending scientific statements with completed findings and verify new tables/figures against their exact raw evidence. The builder will not invent a narrative from newly appearing CSV rows. Human authors retain responsibility for the paper's content, without an invented machine approval checklist.

## arXiv portability

The archive contains top-level `manuscript.tex`, its matching bibliography files, relative `generated/*.tex`, required PNG/PDF figures and a source README. Compilation logs, checkpoints, raw dataset files, unused figures and other local working material stay out of the archive. Local image files are not public release authorization; authors must verify the actual dataset figure-use and redistribution terms before submission.

Current arXiv guidance accepts `.bib` processing or a matching pre-generated `.bbl`. All figures must be included in a supported format; arXiv does not convert them during compilation. Verify the PDF generated by arXiv itself, including metadata and references. [Official TeX guidance](https://info.arxiv.org/help/submit_tex.html)

Registration/possible endorsement, the chosen license, author review and the final submission are separate from successful local compilation. The work must be a topical, refereeable scientific contribution. [Official submission guidance](https://info.arxiv.org/help/submit/index.html)

The manuscript discloses substantial AI assistance and separates machine observations from human verification. Human authors remain responsible for all content. [Official AI-use policy](https://info.arxiv.org/help/moderation/index.html#policy-for-authors-use-of-generative-ai-language-tools)
