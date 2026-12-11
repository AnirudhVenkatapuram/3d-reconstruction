# Implementation Plan: Spatio-Semantic Anchor Splatting (SSAS)

This development blueprint breaks down the engineering requirements for **Spatio-Semantic Anchor Splatting (SSAS)**. By synthesizing feed-forward geometric foundation fields, decoupled appearance modeling, and hierarchical cross-view consistency constraints, this system is architected to surpass traditional optimization-based 3DGS frameworks on unconstrained, multi-altitude datasets like IARPA WRIVA.

The core objective is to maximize performance profiles across four multi-tier metrics: **PSNR, SSIM, LPIPS, and DreamSim**.

---

## Phase 1: High-Performance Multi-Modal Environment & Data Ingestion
**Objective:** Establish an isolated, CUDA-accelerated environment and implement a robust data ingestion layer capable of parsing cross-altitude imagery alongside disparate intrinsic and extrinsic parameters.

- [ ] **1.1. Deterministic Workspace Initialization**
  - **Conda envs (Rivanna):** keep existing **`ns2`** for baselines; add **`ssas-pre`** (DINOv3 + export/splits/cache), **`mast3r`** (MASt3R inference only), **`ssas`** (`ns-train ssas` = nerfstudio + gsplat + editable `ssas` package). See code build plan: `ssas/env/setup_ssas_envs.sh`.
  - Configure **CUDA 12.1+** / **Python 3.10+**; `module load gcc/11.4.0 cuda/12.4.1` in Slurm (same as splatfacto/FSGR).
  - Model weights on scratch: `/scratch/qzf7nj/models/{dinov3,mast3r,dreamsim}/`.
  - Clone upstream: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3), [naver/mast3r](https://github.com/naver/mast3r); DreamSim for eval only.

- [ ] **1.2. Cross-Altitude Dataset Ingestion Engine (`wriva_loader.py`)**
  - Implement an asynchronous data streaming interface to handle disparate data modalities: *Ground-level Handheld*, *Fixed Surveillance Cameras*, and *Airborne UAV/Satellite Imagery*.
  - Implement an ingestion pipeline that normalizes non-linear image aspect ratios, color spaces, and sensor capture variances into standardized floating-point tensors.
  - Formulate rigorous validation splits to isolate model testing:
    - `split_overlap`: Highly intersecting viewing frustums to evaluate high-frequency reconstruction capability.
    - `split_cross_altitude`: Zero-shot cross-altitude testing blocks (e.g., training exclusively on ground views, validating on airborne views).

---

## Phase 2: Feed-Forward Geometric Anchor Pipeline (Bypassing COLMAP)
**Objective:** Replace fragile, handcrafted feature matching algorithms (e.g., SIFT-based SfM) with a dense feed-forward geometric foundation model to robustly align wide-baseline, cross-altitude perspective gaps.

- [ ] **2.0. Intelligent Pair Selection Layer (`pair_selector.py`)**
  - **Risk:** All-to-all MASt3R matching is $O(V^2)$ and poisons Procrustes with low-confidence pairs (e.g., orthogonal ground vs distant aerial).
  - Precompute **global DINOv3 image embeddings** (CLS or pooled patch tokens) for all $V$ views; build a cosine-similarity matrix.
  - Emit a sparse pair graph: for each view, keep top-$k$ neighbors ($k=5$–$10$ by default) **and/or** pairs within GPS proximity when `extrinsics.lat/lon/alt` exist; optionally **block** cross-modality pairs below a similarity floor.
  - Log pair list + scores to `pair_graph.json` before any MASt3R call.

- [ ] **2.1. MASt3R Pairwise Correspondence Field Extractor**
  - Develop a parallel inference wrapper over the **MASt3R** foundation model.
  - Process **prioritized image pairs only** (from §2.0: DINOv3 similarity and/or GPS proximity)—not all-to-all—to regress continuous 3D coordinate pointmaps and dense point-to-point matching confidence weight fields ($W_{ij}$).
  - Drop or down-weight pairs with mean confidence below a threshold before fusion.

- [ ] **2.2. Global Coordinate Field Fusion Engine (`procrustes_alignment.py`)**
  - Construct a global synchronization layer utilizing a robust, weighted Procrustes transformation.
  - Solve for camera extrinsics and absolute spatial scaling factors across conflicting altitude frames without requiring structural initialization constants.
  - Output a clean, globally aligned anchor point cloud ($\mathbf{P} \in \mathbb{R}^{N \times 3}$) and optimized camera parameters to a structured manifest (`scene_geometry.json`).

---

## Phase 3: High-Dimensional Semantic Descriptor Fields
**Objective:** Embed scale-invariant, self-supervised semantic descriptors directly into the explicit 3D Gaussian state space to maintain structural layout accuracy in sparse or single-view regions.

- [ ] **3.1. Foundation Model Feature Extractor (`feature_extractor.py`)**
  - Build a feature extraction network utilizing **`DINOv3`** (default: `ViT-B/16` or `ViT-S/16` from [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)) with a **learned linear projector** to $d=32$. Prefer v3 over v2: stronger dense maps (Gram anchoring), better cross-domain behavior (including aerial), and same integration pattern (frozen backbone + offline cache).
  - **Fallback / ablation:** `DINOv2-ViT-B/14` if Rivanna env pins block v3; **`DreamSim`** only for eval (Phase 6) or a small ablation—not as the primary 3D semantic teacher (different objective, heavier).
  - Cache **token-grid** features at native ViT patch stride ($14\times14$ or $16\times16$): $F_{\text{tok}} \in \mathbb{R}^{H_p \times W_p \times D}$ (optionally projected to $d=32$ per token).
  - **Do not** upsample DINO tokens to full resolution for the training loss (blurs semantic supervision and fights LPIPS/SSIM sharpness).

- [ ] **3.2. Extended Gaussian Parameterization Layer**
  - Modify the primitive Gaussian explicit state array.
  - **Geometric/Radiometric Attributes:** Position ($\mathbf{\mu}$), Scale ($\mathbf{s}$), Rotation ($\mathbf{q}$), Opacity ($\alpha$), Base Color ($\text{SH}$).
  - **Semantic Attribute Vector:** Inject a $d$-dimensional continuous semantic descriptor field ($\mathbf{f}_{\text{sem}}$) assigned tracking invariants to each primitive Gaussian.

---

## Phase 4: Decoupled Intrinsic & Illumination Modeling
**Objective:** Eliminate blurring artifacts caused by non-linear auto-exposure, changing lighting conditions, and shadow shifts across sensor arrays by decoupling static scene geometry from transient environmental factors.

- [ ] **4.1. Per-View Latent Transformation Network (`illumination_network.py`)**
  - Instantiate a learnable latent dictionary $\mathbf{L} \in \mathbb{R}^{V \times 32}$, where $V$ represents the unique training image index.
  - Implement a shallow, performance-optimized Multi-Layer Perceptron (2 hidden layers, 64 channels, ReLU activations).

- [ ] **4.2. Differentiable Dual-Field Rendering Loop**
  - Rewrite the forward rendering pass to accept view-dependent ray direction ($\mathbf{d}$) and viewpoint latent ($\ell_v$).
  - **Illumination (constrained):** Pass SH base color through an **affine illumination MLP**—per-channel scale $\gamma_v$ and shift $\beta_v$ (global per view or low-res patch grid), **not** an unconstrained per-pixel additive residual:
    $$\text{RGB}_{\text{final}} = \gamma_v(\ell_v, \mathbf{d}) \odot \text{RGB}_{\text{base}} + \beta_v(\ell_v, \mathbf{d})$$
    with $\gamma$ bounded (e.g., sigmoid to $[0.5, 2]$) to prevent the MLP from painting over bad geometry on sparse wide-baseline WRIVA views.
  - **Semantic branch:** Rasterize $\mathbf{f}_{\text{sem}}$ at image resolution, then **pool/sample to the DINOv3 token grid** ($H_p \times W_p$) to match cached $F_{\text{tok}}$; apply $\mathcal{L}_{\text{semantic}}$ in token space only (see §5.1).

---

## Phase 5: Hierarchical Cross-View Consistency Loss Optimization
**Objective:** Formulate a multi-tier cascade loss loop that balances dense pixel reconstruction, texture fidelity, and semantic layout logic.

- [ ] **5.1. Multi-Objective Cascade Loss Module (`losses.py`)**
  - **Photometric Fidelity:** Combine $L_1$ and Structural Similarity index:
    $$\mathcal{L}_{\text{photo}} = (1 - \lambda_{\text{ssim}})\mathcal{L}_1 + \lambda_{\text{ssim}}\mathcal{L}_{\text{SSIM}}$$
  - **Perceptual Texture Alignment:** Integrate a standardized **VGG-LPIPS** loss to penalize blurry boundaries and edge distortions.
  - **Semantic Cross-View Consistency (token space):** Pool rendered semantics to the DINOv3 patch grid; minimize MSE against cached token features:
    $$\mathcal{L}_{\text{semantic}} = \frac{1}{H_p W_p} \sum_{i,j} \|F_{\text{rendered}}^{(i,j)} - F_{\text{tok}}^{(i,j)}\|^2_2$$

- [ ] **5.2. Core Adaptive Optimization Engine (`train.py`)**
  - Set up exponential decay schedules for spatial learning parameters.
  - Enforce spatial structural regularization: execute adaptive Gaussian densification and spatial pruning based on positional geometric gradients.
  - **Validation inference logic:** For unobserved test views (especially `split_cross_altitude`), **do not** rely on $k$-NN latent interpolation across disparate modalities—nearest ground cameras yield junk $\ell_v$ for airborne tests.
  - **Test-time optimization (TTO):** Freeze Gaussian position, SH, opacity, scale, rotation, and $\mathbf{f}_{\text{sem}}$; optimize **only** $\ell_{\text{test}}$ for 50–100 steps with downscaled $L_1$ (and optional SSIM) against the held-out GT image so metrics reflect reconstruction quality, not a bad illumination prior.
  - Use $k$-NN latent **initialization** for TTO only when train/test share modality and similarity $>$ threshold; otherwise initialize $\ell_{\text{test}}$ to zero or the train-set mean.

---

## Phase 6: Automated Multi-Tier Industry Benchmarking
**Objective:** Automate evaluation matrices to verify performance improvements across the decoupled evaluation tiers.

- [ ] **6.1. Metrics Validation Framework (`eval.py`)**
  - Code an automated evaluator processing standard pixel metrics (**PSNR**, **SSIM**).
  - Integrate TorchMetrics LPIPS and the official DreamSim reference repositories to score high-level pose and spatial layout structural alignments.

- [ ] **6.2. Structured Benchmarking Reporting Compiler**
  - Program a logging script to export stratified, multi-tier execution reports divided by baseline difficulty profiles:
    - *Pixel-Fidelity Metric Track* (High overlapping imagery bounds).
    - *Perceptual Texture Track* (Intermediate perspective shift evaluations).
    - *Semantic Robustness Track* (Zero-shot, cross-altitude viewpoint generation).
  - Output production-ready metrics manifests directly to an organized structure file (`wriva_benchmark_results.json`).