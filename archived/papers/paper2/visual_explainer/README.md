# Paper 2 visual explainer

An offline, illustrated walkthrough for readers new to reconstruction. It explains Gaussian splatting, the original three FSGR components, observed-view recreation versus held-out prediction, image metrics, baseline variability, ablations, budget pilots, geometric extensions, and resource failures.

The current artifact is [index.html](/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/paper2_visual_explainer_20261028/index.html). It is a dated snapshot, not a live dashboard or a submission-ready paper. The source manuscript and experiments are not modified by this builder.

From the repository root:

```bash
python3 papers/paper2/visual_explainer/build.py \
  --output /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/paper2_visual_explainer_20261028
```

`build.py` uses the Python standard library and Slurm's `sacct`. It reads the frozen scratch artifacts, checks matching reference-image identities, A6000 assignments and successful audits for completed arms, and copies exact scored PNGs into a deduplicated asset directory. Concept diagrams use inline SVG and are clearly labeled illustrations. No external scripts, libraries, fonts or services are required to view the generated page.

The output retains all four image metrics, actual training counts, resource failures, pending endpoints, raw-data downloads, recorded job states and source/image hashes. Historical cohorts are presented separately; their scores are not pooled with new ablations. In the shared-prefix image gallery, captions explicitly identify case means rather than claiming per-image scores.

`verify_browser.py` exercises the offline page in Chromium through its debugging protocol. The existing `ns2` environment supplies its optional `websocket-client` dependency. Start a disposable local Chromium profile with debugging enabled, then:

```bash
/home/qzf7nj/.conda/envs/ns2/bin/python \
  papers/paper2/visual_explainer/verify_browser.py \
  /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/paper2_visual_explainer_20261028
```

Browser QA records JavaScript exceptions, image loading, interactive controls, desktop/mobile overflow and screenshots in the artifact's `qa` folder. Review the screenshots visually as well.
