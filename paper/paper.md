---
title: "Are Successfully Registered Views Good Training Views?"
geometry: margin=0.74in
fontsize: 10pt
header-includes:
  - \usepackage{needspace}
---

## Abstract

Structure from motion (SfM) retains images that support camera registration. How useful are those same images for training a renderer? We measure the downstream cost of registration-induced training-view selection with two interventions. We replace estimated extrinsics at fixed image identities, then replace retained images at fixed count and reference calibration. Across four WRIVA and Princeton365 captures, uniformly drawn alternatives improve mean DreamSim, PSNR, SSIM, and LPIPS in all 36 tested draw–renderer–seed comparisons. On the severely fragmented WRIVA capture, changing support helps more than replacing estimated poses. Under the archived center alignment, pose replacement has the larger effect in five of six Princeton365 capture–renderer comparisons. In an exploratory analysis of Princeton365, the farthest third of targets from retained training cameras had the largest mean gains for every capture, renderer, and metric. Gains could concentrate in a few viewpoints even when the median target did not improve. These findings motivate measuring the rendering utility of registered views alongside pose agreement and registration completeness.

![**Same view budget, different training support.** Nerfacto renders the farthest sequence 98 target from two 257-view subsets with reference calibration. The random draw gives a lower DreamSim score at this target. The example was selected after scoring. Reference frame from Princeton365 [9].](../figures/render_teaser.png){width=98%}

## 1. Introduction

Camera registration with COLMAP [1] determines which observations enter a renderer’s training set. If feature matching and geometric verification recover poses only for a subset of a capture, two properties change together. The retained observations carry estimated poses, and the renderer receives a specific subset of the available imagery. Reporting registered image count and pose disagreement leaves open whether the retained images themselves form effective training support.

We use two interventions to answer that question. First, we replace actual estimated training extrinsics with reference extrinsics for exactly the same retained images. Second, we replace those training images with reference-calibrated images drawn from the original training pool, holding image count fixed. All fitted models render the same reference cameras within a capture, including evaluation cameras the original SfM solution omitted.

The contributions are a controlled protocol for measuring the two effects, cross-capture evidence of a matched-count selection cost, and a geometric analysis of where the resulting rendering differences occur. The protocol uses reference calibration as an oracle to measure the cost of retaining particular views. It can evaluate a practical mitigation separately when estimated poses are available for previously omitted observations.

## 2. Related work

**Camera estimation and incomplete registration.** NAVI [2] documents incomplete COLMAP reconstruction, sensitivity to pose perturbations, and the bias introduced by scoring only registered validation views. Meza et al. [3] benchmark pose estimators and penalize unavailable scoring views. NVS-HO [4] evaluates classical and feed-forward pose estimators with NeRF and Gaussian splatting. These evaluations establish the consequences of calibration decisions at the pipeline level. Our fixed reference scoring set lets us compare rendering for the same targets even when SfM omits some of their poses.

**Training-view selection.** NeRF Director [5] selects views to improve coverage. ActiveNeRF [6] uses uncertainty to acquire more observations. Mind the Gap [7] compares spatial and interleaved holdouts at matched image counts and studies camera distance. We measure which observations a naturally incomplete SfM run retains and compare that subset with uniform alternatives at fixed count. Replacing actual estimated poses on the retained images provides a separate measurement of the cost of their extrinsics.

## 3. Diagnostic protocol

Figure 2 shows the interventions. For each capture, we take the training views contained in the largest COLMAP component and draw three frozen uniform subsets of the same size from the planned training pool. Sampling is without replacement within a draw. Draws can overlap each other and the retained support. They can include images for which COLMAP returned no retained pose.

![**Diagnostic protocol.** A and B share training images. B and the random arms share training count and reference calibration. All arms render the same reference scoring views. The camera layout is schematic.](../figures/diagnostic_protocol.png){width=89%}

Condition C uses reference extrinsics for the full training pool and measures the headroom from restoring all planned observations.

For a loss $L$, the pose gain is $L(A)-L(B)$ and the support gain is $L(B)-L(R_i)$. Positive values favor the second model. DreamSim and LPIPS are losses. For PSNR and SSIM we reverse the sign. The full-support comparison contextualizes the selection contrast. The effects are conditional on this sequence of interventions, and the pose and support effects may interact.

**Capture eligibility.** t04 is a high-fragmentation WRIVA capture [8]. The cross-dataset experiment uses all three of the six Princeton365 [9] novel view synthesis sequences meeting the frozen thresholds of at least 15 retained training views, at least five omitted training views, and at least eight reference scoring views. The supplement lists all 19 technical-screen outcomes across Princeton365 and NAVI. Princeton365 sequences are distinct captures. Their physical-site independence is unverified.

\Needspace{10\baselineskip}

**Table 1. Training and scoring image counts.**

| Capture | Planned training | Retained | Omitted | Scoring views |
|---|---:|---:|---:|---:|
| WRIVA t04 | 255 | 44 | 211 | 30 |
| Princeton365 35 | 184 | 138 | 46 | 21 |
| Princeton365 131 | 221 | 198 | 23 | 25 |
| Princeton365 98 | 271 | 257 | 14 | 31 |

**Training and evaluation.** We use Nerfacto and Splatfacto from Nerfstudio [10, 11] as implementations of NeRF [12] and 3D Gaussian Splatting [13], with 30,000 updates on RTX A6000 GPUs, and the fixed terminal checkpoint. Within each capture, arms share intrinsics, image preprocessing, normalization and scoring cameras. The renderer never fits scoring RGB. Archived COLMAP calibration has access to those images, so the protocol is renderer holdout with target-assisted calibration. The similarity transform for A uses only retained training camera centers. A uses fixed-intrinsics COLMAP extrinsics on t04 and archived jointly estimated extrinsics on Princeton365. Renderer intrinsics are canonical in both cases. Camera optimization is disabled, and Splatfacto uses seeded random initialization without an SfM point cloud. We use three optimizer seeds on t04 and one on Princeton365. Within a capture, random subset identities stay fixed across renderers and seeds.

**Reporting.** DreamSim [14] is primary. We also report PSNR, SSIM [15], and LPIPS [16]. For every metric and comparison, we compute the per-target paired change and report its mean, median, and fraction strictly favoring the second model. Draw and seed ranges are descriptive. Targets, metrics, and fits within a capture share inputs and do not provide independent scene-level replications.

## 4. Results

### Matched-count support replacement

![**Primary DreamSim contrasts.** Pose replacement uses fixed view identities. Support replacement uses fixed view count and reference calibration. Dots show individual measured draw or seed contrasts, and lines span their observed ranges. Horizontal scales differ. Positive values indicate lower DreamSim.](../figures/primary_dreamsim.png){width=82%}

All 36 draw-by-renderer-by-seed comparisons improve every capture-mean metric relative to retained support with reference extrinsics. Selection remains measurable even on Princeton365 98, where 94.8% of planned training images were retained and random draws share 244–245 of their 257 images with the retained set. On t04 the draws have much larger mean gains, ranging from 0.0644 to 0.1360 for Nerfacto and 0.1492 to 0.2187 for Splatfacto in DreamSim. The screened captures represent different registration losses and acquisition conditions. Their results do not establish a completeness scaling law.

The matched-count draws recover 65–97% of the full-support DreamSim gain in seven of eight capture–renderer groups and 107% for Nerfacto on sequence 98. In that case the mean support gain is 0.0239 versus 0.0223 for full support. These fractions compare observed gains against B and depend on the baseline and draw. The supplement reports absolute scores for every metric.

\Needspace{10\baselineskip}

**Table 2. Paired DreamSim changes and target counts.** Ranges summarize tested draws and seeds. Median changes are computed over targets for each contrast. Target counts use strictly positive gains.

| Capture | Renderer | Pose mean | Support mean | Support median | Targets improved |
|---|---|---:|---:|---:|---:|
| t04 | Nerfacto | +.0015 to +.0082 | +.0644 to +.1360 | +.0648 to +.1369 | 23–28/30 |
| t04 | Splatfacto | −.0077 to +.0010 | +.1492 to +.2187 | +.1150 to +.1789 | 25–28/30 |
| 35 | Nerfacto | +.0441 | +.0650 to +.0735 | +.0006 to +.0092 | 11–16/21 |
| 35 | Splatfacto | +.0796 | +.0474 to +.0542 | +.0004 to +.0023 | 11–12/21 |
| 131 | Nerfacto | +.5884 | +.0417 to +.0446 | +.0027 to +.0069 | 15–18/25 |
| 131 | Splatfacto | +.5560 | +.0451 to +.0559 | −.0007 to +.0030 | 10–17/25 |
| 98 | Nerfacto | +.4663 | +.0176 to +.0310 | −.00571 to $-1.8\times 10^{-7}$ | 7–15/31 |
| 98 | Splatfacto | +.3190 | +.0125 to +.0469 | −.0032 to +.0104 | 13–18/31 |

### Support replacement benefits distant targets

On t04, the retained subset has 609 verified image pairs with at least 15 inliers among 946 possible pairs. The matched draws have 28–33 such pairs. Median pairwise reference camera-center distance is 14.4 m for retained support and 69.2–72.6 m for the draws. In all three Princeton365 sequences, retained support likewise has denser verified matching and narrower camera dispersion than every matched draw.

Within each Princeton365 sequence we rank scoring cameras by 3D distance to their nearest retained training camera and split them into thirds. We average the three paired changes per target, then take the mean within each third. The farthest third gains the most in all 24 capture–renderer–metric comparisons, including all six for DreamSim. DreamSim gains in that third range from 0.092 to 0.203. The nearest third ranges from −0.008 to +0.004. The contrasts share targets and fitted models. The analysis is exploratory, and the alternative subsets also differ in scene visibility and image content.

![**Improvement by distance to COLMAP-retained support.** The farthest third gains the most in each Princeton365 sequence and renderer. Points average the three matched-count draws at seed 42. The supplement reports all four metrics.](../figures/distance_effects.png){width=90%}

Sequence 98 illustrates why mean and typical target behavior can diverge. For Nerfacto draw R2, mean DreamSim improves by 0.0176, median improvement is −0.0057, and 7 of 31 targets improve. The two largest gains occur on the two targets farthest from retained cameras. All three Nerfacto draws have a positive mean and negative median on this sequence. An evaluation intended to characterize local rendering reliability can report target-level distributions and camera support alongside global averages.

The supplement includes the camera map and representative renderings, including a target harmed by support replacement.

### Pose replacement

Replacing training extrinsics on t04 changes mean DreamSim by less than 0.009 in absolute value at every seed. Under the archived center-based alignment, pose replacement yields larger improvements than support replacement in five of six Princeton365 capture–renderer combinations. We traced both sparse models to the saved packs and reproduced the camera conventions and transforms. An orientation-based global fit reduces median rotation disagreement from 41.16° to 8.71° on sequence 131 and from 84.79° to 1.39° on sequence 98, with larger median center residuals. We rerendered the existing A checkpoints with reference queries mapped through the alternative fit. On 98 this improved DreamSim by 0.063 for Nerfacto and worsened it by 0.058 for Splatfacto. On 131 the changes were within 0.012. The resulting gaps to B on 98 and 131 still span 0.377–0.590. The query-only test isolates sensitivity to this global alignment choice. It cannot correct relative camera geometry or change the learned scene.

## 5. Limitations and conclusion

The reference-calibrated comparison is an oracle diagnostic. It does not measure whether a learned calibrator can supply usable poses for omitted observations. t04 uses three frozen random subsets and three optimizer seeds, and Princeton365 uses three subsets at one optimizer seed. Capture eligibility required partial registration and usable reference views. The observed gains do not estimate how often random draws beat retained support outside this screen. Scoring RGB is absent from renderer fitting but present during archived calibration. Viewpoint distribution is associated with the observed gains. The experiments vary image identities as a whole. We report appearance fidelity under fixed reference queries.

Registration determines which training observations are available as well as how those observations are posed. A fixed-count, fixed-calibration intervention demonstrates a measurable effect of the first in all four tested captures, while the relative size of the pose effect varies. Reporting rendering and registration as separate outcomes can reveal costs that a pose accuracy score alone would miss.

## References

1. Johannes L. Schönberger and Jan-Michael Frahm. Structure-from-motion revisited. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 4104–4113, 2016. [CVF](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html).
2. V. Jampani, K.-K. Maninis, A. Engelhardt, A. Karpur, K. Truong, K. Sargent, S. Popov, A. Araujo, R. Martin-Brualla, K. Patel, D. Vlasic, V. Ferrari, A. Makadia, C. Liu, Y. Li, and H. Zhou. NAVI: Category-agnostic image collections with high-quality 3D shape and pose annotations. In *Advances in Neural Information Processing Systems*, 36, 2023. [arXiv:2306.09109](https://arxiv.org/abs/2306.09109).
3. Jhacson Meza, Martin R. Oswald, and Torsten Sattler. Benchmarking efficient & effective camera pose estimation strategies for novel view synthesis. *arXiv preprint arXiv:2603.20428*, 2026. [arXiv](https://arxiv.org/abs/2603.20428).
4. Musawar Ali, Manuel Carranza-García, Nicola Fioraio, Samuele Salti, and Luigi Di Stefano. NVS-HO: A benchmark for novel view synthesis of handheld objects. *arXiv preprint arXiv:2602.05822*, 2026. [arXiv](https://arxiv.org/abs/2602.05822).
5. Wenhui Xiao, Rodrigo Santa Cruz, David Ahmedt-Aristizabal, Olivier Salvado, Clinton Fookes, and Leo Lebrat. NeRF Director: Revisiting view selection in neural volume rendering. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2024. [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Xiao_NeRF_Director_Revisiting_View_Selection_in_Neural_Volume_Rendering_CVPR_2024_paper.html).
6. Xuran Pan, Zihang Lai, Shiji Song, and Gao Huang. ActiveNeRF: Learning where to see with uncertainty estimation. In *European Conference on Computer Vision*, 2022. [arXiv:2209.08546](https://arxiv.org/abs/2209.08546).
7. Gaoxiang Jia and Vikram Appia. Mind the gap: Standard 3DGS evaluation primarily measures near-trajectory interpolation. *arXiv preprint arXiv:2607.01556*, 2026. [arXiv](https://arxiv.org/abs/2607.01556).
8. Myron Brown and Michael Chan. *WRIVA Public Data*. IEEE DataPort, 2024. [DOI:10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33).
9. Karhan Kayan, Stamatis Alexandropoulos, Rishabh Jain, Yiming Zuo, Erich Liang, and Jia Deng. Princeton365: A diverse dataset with accurate camera pose. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2025. [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Kayan_Princeton365_A_Diverse_Dataset_with_Accurate_Camera_Pose_ICCV_2025_paper.html).
10. M. Tancik, E. Weber, E. Ng, R. Li, B. Yi, J. Kerr, T. Wang, A. Kristoffersen, J. Austin, K. Salahi, A. Ahuja, D. McAllister, and A. Kanazawa. Nerfstudio: A modular framework for neural radiance field development. In *ACM SIGGRAPH Conference Proceedings*, 2023. [arXiv:2302.04264](https://arxiv.org/abs/2302.04264).
11. Nerfstudio Contributors. *Splatfacto*. Nerfstudio method documentation. [Method notes](https://docs.nerf.studio/nerfology/methods/splat).
12. Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. NeRF: Representing scenes as neural radiance fields for view synthesis. In *European Conference on Computer Vision*, pages 405–421, 2020. [arXiv:2003.08934](https://arxiv.org/abs/2003.08934).
13. Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 3D Gaussian splatting for real-time radiance field rendering. *ACM Transactions on Graphics*, 42(4), 2023. [Project and paper](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).
14. Stephanie Fu, Netanel Tamir, Shobhita Sundaram, Lucy Chai, Richard Zhang, Tali Dekel, and Phillip Isola. DreamSim: Learning new dimensions of human visual similarity using synthetic data. In *Advances in Neural Information Processing Systems*, 36, 2023. [arXiv:2306.09344](https://arxiv.org/abs/2306.09344).
15. Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4):600–612, 2004. [DOI:10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861).
16. Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 586–595, 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924).
