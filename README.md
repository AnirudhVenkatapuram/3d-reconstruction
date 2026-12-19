# Are Successfully Registered Views Good Training Views?

**Diagnosing Registration-Induced Selection in Novel View Synthesis**

Structure from motion determines which images a renderer can train on. We measure the rendering cost of that selection by replacing COLMAP-retained images with equally sized random subsets under the same reference calibration. Across four WRIVA and Princeton365 captures, every tested matched-count comparison favored the random subset on all four capture-mean metrics. In an exploratory Princeton365 analysis, the farthest third of targets from retained training cameras had the largest mean gain in all 24 capture–renderer–metric comparisons. The effect of correcting training poses varied across captures.

[Paper](paper/paper.pdf) · [Supplement](paper/supplement.pdf) · [Reproduction guide](docs/reproduction.md) · [Results and data dictionary](docs/results.md)

![Mean DreamSim gains from replacing estimated poses or replacing training views. Marks and ranges describe observed fits.](figures/primary_dreamsim.png)

## Quick start

Rebuild the reported numerical tables and verify the camera packs using **Python 3.11 or newer**. This check needs no GPU, dataset download, or Python packages.

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/AnirudhVenkatapuram/3d-reconstruction.git
cd 3d-reconstruction
git sparse-checkout set evidence figures paper reproduction docs
python3 reproduction/check.py
```

A successful check reconciles **144 capture-mean metric contrasts** with the original collectors and validates **25 frozen camera packs**. The contrasts are grouped by subset, renderer and seed within four captures. For figure regeneration, rebuilding the PDFs, or rerunning GPU training from the published splits, follow the [reproduction guide](docs/reproduction.md).

## Find the material you need

| Path | Contents |
|---|---|
| [`paper/`](paper/) | Manuscript and supplement, editable sources, and PDF build script |
| [`figures/`](figures/) | Plots, plot inputs, and scripts |
| [`evidence/`](evidence/) | Exported target scores, paired effects, absolute scores and audit tables |
| [`reproduction/`](reproduction/) | Camera packs, image hashes, preprocessing code and renderer replay |
| [`docs/`](docs/) | Setup, reproduction steps, and an index from paper claims to files |
| [`archived/`](archived/) | Earlier reconstruction benchmark, execution history and separate FSGR work |

The score-level reproduction is self-contained. Rerunning the models requires the upstream WRIVA and Princeton365 imagery and the CUDA environment described in the guide. The supplement includes the rendered comparison panel. See the [source-image notices](figures/IMAGE_CREDITS.md) and the [scored example ledger](evidence/qualitative_samples.csv).
