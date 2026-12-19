# CAFe-GS: Compactness-Aware Frequency-Guided Densification for 3D Gaussian Splatting

<p align="center">
  <img src="assets/InterDigital%20Logo.svg" width="48%" style="margin: 10px;"/>
  <img src="assets/RF-Inria_Logo_RVB.svg" width="48%" style="margin: 10px;"/>
  <img src="assets/logo_nemoai.png" width="48%" style="margin: 10px;"/>
  <img src="assets/Logo%20Nisk.png" width="48%" style="margin: 10px;"/>
</p>

[[PAPER (pre-print)](https://hal.science/hal-05583323)]

> Leo-Paul Huar, Gustavo Sandri, Neus Sabater, Christine Guillemot, Pierre Hellier. CAFe-GS: Compactness-Aware Frequency-Guided Densification for 3D Gaussian Splatting. ICPR 2026 - 28th International Conference on Pattern Recognition, International Association for Pattern Recognition (IAPR), Aug 2026, Lyon, France.

Official implementation of **CAFe-GS**, a compactness-aware densification strategy for **3D Gaussian Splatting (3DGS)**.

CAFe-GS replaces the standard gradient-based densification criterion with a **per-Gaussian score** derived from image-space reconstruction error and **frequency guidance**. This steers densification toward under-reconstructed, detail-rich regions while reducing redundancy in already well-covered areas.

![Main figure](assets/banner_v3.svg)

CAFe-GS provides a simple and interpretable way to control the **quality–compactness trade-off** during 3DGS training through a single threshold parameter `tau`.

---

## Overview

In standard 3D Gaussian Splatting, densification is typically driven by positional gradients. In practice, this often leads to over-expansion of the representation, as Gaussians may be duplicated in regions that are already sufficiently well reconstructed.

CAFe-GS addresses this limitation by introducing a densification score computed for each Gaussian. This score is derived by measuring reconstruction error in image space, redistributing this error to contributing Gaussians according to their effective opacity, and modulating it using local high-frequency cues extracted with a Laplacian-of-Gaussian filter. As a result, densification is guided toward under-reconstructed, detail-rich regions, while redundant growth in smooth or already accurate areas is suppressed.

The method is designed as a drop-in densification strategy for `gsplat`-based pipelines and provides a simple, interpretable control over the quality–compactness trade-off through a single threshold parameter `tau`. CAFe-GS can match the reconstruction quality of gradient-based densification while using significantly fewer Gaussians, and can produce more compact representations under stronger compression settings with a controlled degradation in quality.

---

## Repository contents

This repository provides the core CAFe-GS densification strategy:

- `cafe_densification_strategy.py`

This module is designed to be integrated into an existing 3D Gaussian Splatting training pipeline based on `gsplat`.

---

## Installation

### Requirements

- Python 3.12+
- PyTorch 2.9.1+
- [`gsplat`](https://github.com/nerfstudio-project/gsplat) 1.5.2+ (Apache License Version 2.0)
- `fused_ssim` (MIT)

If you are using the `gsplat` simple trainer, `fused_ssim` is already installed. Otherwise, you can install it manually:

```bash
git clone https://github.com/rahul-goel/fused-ssim.git --recursive
cd fused-ssim
git checkout 328dc9836f513d00c4b5bc38fe30478b4435cbb5
pip install .
```

This repository does not provide a full standalone training pipeline.
It only provides the CAFe-GS densification module to plug into an existing `gsplat`-based codebase.

---

## How to use

Replace your default densification strategy with `CAFeDensification` in your training pipeline.

> Note: compared to the default `gsplat` strategies, `CAFeDensification`
> requires additional inputs (e.g. rendered images and ground truth) in
> `step_post_backward`.

### Basic usage

```python
from cafe_densification_strategy import CAFeDensification

strategy = CAFeDensification(
    densification_score_threshold=50.0,  # tau
)
```

### Example training loop integration

```python
from cafe_densification_strategy import CAFeDensification

strategy = CAFeDensification(
    densification_score_threshold=25.0,  # tau
)

strategy.check_sanity(params, optimizers)

state = strategy.initialize_state(
    params=params,
    optimizers=optimizers,
    scene_scale=scene_scale,
)

for step in range(num_steps):
    render_color, render_alpha, info = rasterization(...)

    strategy.step_pre_backward(
        params=params,
        optimizers=optimizers,
        state=state,
        step=step,
        info=info,
    )

    loss = ...
    loss.backward()

    strategy.step_post_backward(
        params=params,
        optimizers=optimizers,
        state=state,
        step=step,
        info=info,
        render_color=render_color,  # output of rasterization(...)
        pixels_gt=pixels_gt,        # ground-truth image
        camtoworlds=camtoworlds,    # same camera poses as rasterization(...)
        Ks=Ks,                      # same intrinsics as rasterization(...)
        width=width,                # same image width as rasterization(...)
        height=height,              # same image height as rasterization(...)
    )
```

---

## Key parameters

### Main CAFe-GS parameters

- `densification_score_threshold` (default: 50.0)  
  Main threshold `τ` controlling the compactness–quality trade-off.  
  Lower values favor quality (more Gaussians), higher values favor compactness.

- `use_high_frequency_info` (default: True)  
  Enables frequency-guided densification.

- `use_high_frequency_compare` (default: True)  
  Uses both ground-truth and rendered-image frequency responses to compute a frequency gap.  
  Requires `use_high_frequency_info=True`.

- `high_frequency_weight` (default: 0.1)  
  Controls the strength of the frequency modulation.

---

### Standard densification / pruning parameters

These parameters follow the standard Gaussian Splatting densification behavior:

- `split_scale_threshold` — threshold to decide between cloning and splitting
- `prune_opa_threshold` — opacity threshold for pruning
- `prune_scale_threshold` — scale threshold for pruning large Gaussians
- `refine_start_iter` — iteration at which densification starts
- `refine_stop_iter` — iteration at which densification stops
- `densify_every` — frequency (in steps) of densification

These parameters behave identically to the default gradient-based densification strategy.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{huar2026cafegs,
  TITLE = {{CAFe-GS: Compactness-Aware Frequency-Guided Densification for 3D Gaussian Splatting}},
  AUTHOR = {Huar, Leo-Paul and Sandri, Gustavo and Sabater, Neus and Guillemot, Christine and Hellier, Pierre},
  BOOKTITLE = {{28th - International Conference on Pattern Recognition}},
  ADDRESS = {Lyon, France},
  ORGANIZATION = {{International Association for Pattern Recognition (IAPR)}},
  YEAR = {2026},
  MONTH = Aug,
  KEYWORDS = {Densification ; Compactness ; 3D Gaussian Splatting},
}
```

---

## Acknowledgments

This work was partly supported by Inria and InterDigital through the Nemo.AI/Nisk.ai project, and by a CIFRE PhD fellowship (No. 2024/1188) funded by ANRT in partnership with InterDigital.

---

## License

This repository is released under the BSD 3-Clause license included in the source file header.

Please keep the original copyright and license notice when redistributing or modifying the code.
