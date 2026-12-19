# Are Successfully Registered Views Good Training Views?

**Diagnosing Registration-Induced Selection in Novel View Synthesis**

This repository is the canonical source for Paper 1. The paper studies which observations survive structure from motion and what that choice costs a renderer at fixed training image count and reference calibration. Across four captures from WRIVA and Princeton365, all 36 tested subset–renderer–seed comparisons favor uniformly drawn alternatives on all four capture-mean metrics.

- [Manuscript PDF](paper.pdf) and [editable manuscript](paper.md)
- [Supplement PDF](supplement.pdf) and [editable supplement](supplement.md)
- [Primary DreamSim figure](figures/primary_dreamsim.pdf) and [pose alignment audit](figures/pose_audit.pdf)
- [Absolute scores](evidence/absolute_scores.csv), [paired contrasts](evidence/paired_summary.csv), and [technical screening](evidence/technical_screen.csv)

The checked-in PDFs use the workshop review layout. Venue-specific formatting and submission remain pending.

## Reproduce the reported scores

Run `python3 evidence/summarize.py` to reconstruct the statistics from the checked-in per-target scores and check the results against the original collectors. The script uses only the Python standard library. Run `./build_review.sh` with Pandoc and XeLaTeX to rebuild the PDFs and a local HTML copy. The plotting scripts for the main and coverage figures use NumPy and Matplotlib.

The public supplement contains the qualitative sample scores, PNG checksums, and code for regenerating the panel with access to the original scored RGB files. Benchmark imagery and image-bearing review materials are stored separately. The raw-pose audit also requires the original camera models and experiment packs. Recorded training configurations and environment versions are under [evidence/config](evidence/config).

## Archived work

The [previous reconstruction project](archived/README.md) is preserved in `archived/`, including the original benchmark, experiment records, and separate FSGR work.
