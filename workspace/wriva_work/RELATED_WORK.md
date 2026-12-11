# Related work (WRIVA paper — with citations)

Use this as the basis for the paper’s Related Work section. Shorten for venue; keep **differentiation** sentences at the end of each subsection.

**How we differ (one paragraph):** Unlike work that introduces a **new** NVS **architecture** or surveys **methods** in the abstract, we provide a **frozen, end-to-end** comparison of **mainstream** Nerfacto and **VGGT + COLMAP + splatfacto** on **one** public **real-world** slice (WRIVA), with a **comparative failure taxonomy** and explicit **evaluation** caveats (aggregate vs paired stems). We do **not** claim SOTA; we characterize **operating regimes** for **practitioners**.

---

## Neural radiance fields and neural rendering

**NeRF** ([Mildenhall et al., ECCV 2020](https://arxiv.org/abs/2003.08934)) established implicit radiance fields for novel view synthesis. Surveys on **neural rendering** ([Tewari et al., CGF 2020](https://arxiv.org/abs/2004.03805); [Tewari et al., CGF 2022](https://arxiv.org/abs/2111.05849)) organize progress across representations and applications. Follow-on work addressed **unbounded** scenes, **anti-aliasing**, and **efficiency**. We use **Nerfacto** in Nerfstudio as a **standard** baseline—not a new NeRF—on **real** processed data under a **fixed** protocol ([PAPER_PROTOCOL.md](PAPER_PROTOCOL.md)).

---

## 3D Gaussian Splatting

**3DGS** ([Kerbl et al., SIGGRAPH 2023; arXiv:2308.04079](https://arxiv.org/abs/2308.04079)) represents scenes with explicit Gaussians and real-time rendering. **Surveys** consolidate extensions (e.g. [Chen & Wang, ACM Computing Surveys 2024](https://dl.acm.org/doi/10.1145/3653687) — use the publisher’s canonical link in your bibliography). We cite **3DGS** as the dominant **explicit** NVS path and use **splatfacto** (Nerfstudio) with **COLMAP** geometry as a **representative** pipeline—not a new splatting method.

---

## Sparse views, few-shot, and in-the-wild 3DGS

Recent work targets **few-shot** or **sparse-view** 3DGS (e.g. [FewViewGS, arXiv:2411.02229](https://arxiv.org/abs/2411.02229); self-ensembling and sparse in-the-wild methods at ICCV/CVPR). These papers **propose algorithms** to reduce overfitting when views are scarce. Our work is **orthogonal**: we **characterize** a **standard** VGGT + COLMAP + splatfacto stack under **fixed** 100% and 75% **bundles**, with **documented** failure modes—not a new sparse-view trainer. **Few-shot 3DGS** remains **future work** ([PAPER_SCOPE.md](PAPER_SCOPE.md)).

---

## Robustness and evaluation

**Robustness** studies show NeRF-style models can degrade under **corruptions** differently from classifiers ([Wang et al., “Benchmarking Robustness in Neural Radiance Fields,” CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/AdvML/html/Wang_Benchmarking_Robustness_in_Neural_Radiance_Fields_CVPRW_2024_paper.html); see also arXiv versions). **Task-aware** evaluation frameworks for NVS stress that **scalar** metrics can **mis-rank** perceptual quality (e.g. recent “Appreciate the View”–style work—add if you cite it). We align with the spirit of **careful evaluation**: we report **per-view** metrics, **worst-k** summaries, and **qualitative** taxonomy rather than headline PSNR alone.

**Perceptual metrics:** Learned distances (e.g. **DreamSim**, [NeurIPS 2023](https://arxiv.org/abs/2306.09344)) are optional add-ons—only with a **stated hypothesis** ([PAPER_SCOPE.md](PAPER_SCOPE.md)).

---

## Datasets (real-world)

We evaluate on **WRIVA Public Data** ([IEEE DataPort](https://ieee-dataport.org/open-access/wriva-public-data), DOI [10.21227/cjk5-gf33](https://doi.org/10.21227/cjk5-gf33)), subset **APL building**, processed Nerfstudio packs. Other real-world or benchmark datasets may appear in Related Work **only** to position difficulty—we do **not** claim coverage beyond our **frozen** subset.

---

## Gap paragraph (template for the paper)

> Prior work advances **novel** NVS **methods** and surveys **families** of representations. Less commonly, papers combine (i) **public real-world** data, (ii) **two** widely used **training stacks** with **documented** configs, (iii) **aligned** image metrics and **released** composites, and (iv) a **comparative qualitative taxonomy** with **explicit** limits on cross-budget comparison. We provide that package for the WRIVA APL scene to support **practitioner** judgment under **real** capture constraints.

---

## Bibliography checklist (BibTeX keys to add)

- `mildenhall2020nerf` — NeRF  
- `kerbl2023gaussian` — 3D Gaussian Splatting  
- `tewari2020state` / `tewari2022advances` — neural rendering surveys (pick one if space)  
- `chen2024survey3dgs` — 3DGS survey (verify BibTeX from ACM)  
- `wang2024benchmarking` — robustness NeRF (CVPRW)  
- `fewviewgs2024` — if discussing sparse-view (optional)  
- `dreamsim2023` — optional DreamSim  

---

## Optional experiments (future work)

- Few-shot / sparse 3DGS on WRIVA; additional capture fractions; DreamSim on a **small** subset.
