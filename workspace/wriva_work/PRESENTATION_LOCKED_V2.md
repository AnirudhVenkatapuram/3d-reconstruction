# Talk / slides — protocol v2 (for a general college audience)

This guide is for **you**, the presenter. Slides should stay **simple**; technical terms are explained below and once on an early **“Terms”** slide. The **last section** lists **exact folders and filenames** so you can drop images or CSVs into PowerPoint / Google Slides / Keynote.

**Setting:** One real outdoor scene from public **WRIVA** building data. Two standard reconstruction methods (**NeRF-style** and **3D Gaussian Splatting**), compared fairly.

---

## 1. Research outcome (what you can say in one breath)

We built a **clear evaluation story** for comparing two popular “new view from photos” systems on **real** data: **same held-out viewpoints** when we remove some training photos, **same camera definitions** for both systems on the main comparison, and **honest numbers** (image quality scores) on **10** test photos. **Outcome:** both methods get **harder** when you train on fewer photos; **NeRF** scores a bit higher on average **error vs ground truth** on this test set here, while **splatting** sometimes looks sharper in ways **LPIPS** captures better—but the **main point** is the **protocol** (how we split data and evaluate), not “which model wins forever.”

---

## 2. Glossary (define these on a “Terms” slide or verbally)

| Term | Short definition |
|------|------------------|
| **Novel view synthesis** | Given many photos of a scene from different positions, train a **3D scene model** so you can **render** what the scene would look like from **new** viewpoints (not just repeat input photos). |
| **NeRF** (*Neural Radiance Field*) | A **neural network** learns a soft 3D representation of the scene; rendering is ray-based. Here we use Nerfstudio’s **Nerfacto** recipe—a practical NeRF setup. |
| **3D Gaussian Splatting (3DGS)** | The scene is many **3D blobs** (Gaussians) with color and opacity; rendering is very fast. Here we use Nerfstudio’s **splatfacto** recipe. |
| **Training / validation / test split** | **Training** images: the model is allowed to learn from them. **Validation** (*val*): used during development (we still keep it separate from training). **Test**: **held out**—the model never trains on these; we only **measure quality** on them. That mimics “exam questions” the model hasn’t seen. |
| **Capture budget** | “How many training photos we allow.” Here: **full** training set vs **75%** of those photos (same test photos in both cases). |
| **Camera pose** | Where the camera was in space and how it was aimed, for each photo. **Shared poses** mean both methods used the **same** camera description for each image—so we compare **algorithms**, not “one pipeline guessed different geometry.” |
| **Ground truth (GT)** | The **real** input photo for that viewpoint; we compare the **rendered** prediction side-by-side with it. |
| **PSNR** (*Peak Signal-to-Noise Ratio*) | A classic **numeric similarity** score (higher = closer to GT). **Blurs** can sometimes get a middling PSNR while still **looking** bad. |
| **SSIM** (*Structural Similarity*) | Scores **structure** similarity (edges, layout) in a way closer to human “shape” judgment than PSNR alone (higher = better). |
| **LPIPS** (*Learned Perceptual Image Patch Similarity*) | A **learned** metric; often tracks “looks wrong to humans” on **texture** (lower = better). |
| **Paired comparison** | For each test photo, we can compare scores **before vs after** removing training photos—or compare **NeRF vs splat** on the **exact same** test photo. |
| **Eval drift** | When software **silently** moves which images count as “test” depending on how many training images exist—so numbers look comparable but aren’t measuring the **same** viewpoints. We **fixed** that for this study. |
| **Explicit split lists** | The training software reads one big scene file; we added **clear lists** of which file names are train / val / test so the computer **cannot** re-randomize the test set. |
| **Cluster batch job** | Long GPU runs were submitted as **batch jobs** on a university **compute cluster** (automated queue), so experiments are **repeatable** and logged. |

---

## 3. Problem & motivation (why anyone should care)

**Story for slides (no filenames on screen):**

1. **Cool tech exists:** NeRF and 3D Gaussian Splatting can both synthesize views from photos of a real place.
2. **Comparing them is easy to get wrong:** If “test” photos **change** when you change the training set, or if two pipelines use **different camera alignments**, then a **bigger or smaller number** doesn’t mean what it sounds like.
3. **What we did:** We **locked** which photos are train / val / test, used **identical test photos** for the “full data” vs “75% data” stress test, and—on the **main** comparison—ran **both** methods on the **same** camera data so the comparison is about **method behavior**, not registration tricks.

**Optional one-liner for the audience:**  
> “We’re not selling a new app—we’re showing how to **measure** two famous pipelines **fairly** on one real campus scene.”

---

## 4. Goals (what “success” meant)

| Goal | Plain language |
|------|----------------|
| **Fair stress test** | Remove **25%** of **training** photos only; **keep the same 10 test photos** so “before vs after” is meaningful. |
| **Fair method comparison** | On that main path, **NeRF** and **splatting** see the **same** cameras and images. |
| **Clear reporting** | Report **average** test scores **and** show **pictures** (prediction next to truth) on **hard** views. |
| **Honest scope** | We did **not** yet run the heavier **COLMAP-only** path with special rules to avoid **test information** in a structure-from-motion map—that’s **future work**; it doesn’t weaken the **fair comparison** above. |

---

## 5. What we actually did (high level)

1. **Prepared two versions of the same scene:**  
   - **A:** Train on **all** training photos.  
   - **B:** Train on **75%** of those photos (chosen by a **fixed rule**, not hand-picked).  
   **Same** validation and **same 10 test photos** in A and B.

2. **Fixed the evaluation bug:** We made sure the training software’s idea of “test” **matches** those 10 photos (using **explicit split lists**—see glossary).

3. **Trained four models:** NeRF A, NeRF B, splatting A, splatting B (each ~tens of thousands of optimization steps on a GPU).

4. **Scored every test image** (PSNR, SSIM, LPIPS) and saved **side-by-side** “truth | prediction” images for talks.

---

## 6. Results — numbers your audience can read

These are **averages over the same 10 test photos** for each run.

### Table A — 7-row factorial at **100% training capture** (same 10 test photos)

| Row | Method | Pose source | **PSNR** ↑ | **SSIM** ↑ | **LPIPS** ↓ | Status |
|-----|--------|-------------|------------|------------|-------------|--------|
| 1 | NeRF (Nerfacto) | WRIVA export | **15.63** ± 1.91 | **0.315** | 0.729 | done (11586729) |
| 2 | 3DGS (splatfacto) | WRIVA export | 14.12 ± 3.39 | 0.324 | **0.556** | done (11586729) |
| 3 | NeRF (Nerfacto) | COLMAP SfM | — | — | — | in progress |
| 4 | 3DGS (splatfacto) | COLMAP SfM | — | — | — | in progress |
| 5 | NeRF (Nerfacto) | VGGT feedforward | — | — | — | in progress |
| 6 | 3DGS (splatfacto) | VGGT feedforward | — | — | — | in progress |
| 7 | FSGR | WRIVA poses + VGGT features | 12.66 ± 2.70 | 0.293 | 0.649 | done (12807846) |

### Table B — capture stress (rows 1, 2, 7 at **75% training capture**; same 10 test photos)

| Model | Training data | **PSNR** ↑ better | **SSIM** ↑ better | **LPIPS** ↓ better |
|-------|-----------------|-------------------|-------------------|--------------------|
| NeRF (Nerfacto) | Full | **15.63** ± 1.91 | **0.315** | 0.729 |
| Splatting (splatfacto) | Full | 14.12 ± 3.39 | 0.324 | **0.556** |
| NeRF (Nerfacto) | 75% of train | 14.44 ± 2.15 | 0.295 | 0.737 |
| Splatting (splatfacto) | 75% of train | 13.41 ± 3.28 | 0.307 | 0.565 |
| FSGR | 75% of train | *pending* | *pending* | *pending* |

**How to explain “±”:** The **standard deviation** across the 10 test images—some views are much harder than others (see images for `…000095` below).

**Paired story:** For **each** of the 10 test photos you can say how much PSNR **dropped** (or LPIPS **rose**) when moving from full data to 75% data—see **Presenter assets → CSV charts**.

---

## 7. Suggested slide order (what goes on each slide)

**Rule:** Slides show **concepts + pictures + one small table**; **filenames and folders** stay in **Section 9** for you only.

| # | Slide title (on screen) | What to put on the slide | What you say (script hint) |
|---|-------------------------|---------------------------|-----------------------------|
| **1** | New views from real photos | Photos of the building + title | We study **one** public outdoor scene and two standard pipelines that **synthesize** views from many camera photos. |
| **2** | Terms (optional) | 3–4 icons + **short** glossary bullets | Quickly define **train/test**, **pose**, **PSNR / LPIPS** (use §2). |
| **3** | Why comparisons go wrong | Simple diagram: two boxes “different test photos” vs one box “same test photos” | If the **exam questions change**, grades aren’t comparable. Same for ML benchmarks. |
| **4** | Our goal | Three checkmarks: **same test set**, **fair method compare**, **stress with fewer train photos** | We **lock** the 10 test photos and only remove training photos for the stress test. |
| **5** | Two training budgets | Bar or icon “100% train” vs “75% train”; arrow “same 10 test cameras” (or `locked_v2_03_delta_psnr_capture_stress.png`) | **Capture budget** changes; **test** does not. |
| **6** | Models we trained | 2×2 grid labels only (NeRF / Splat × Full / 75%) | Four trainings; same test photos for all. |
| **7** | Quantitative results | **Table from §6** and/or **pre-made chart PNGs** in [`figures_locked_v2/`](#8-pre-made-chart--graph-pngs) (e.g. `locked_v2_01_aggregate_bars.png`) | Walk through one row: higher **PSNR** = closer pixel match; lower **LPIPS** often means “looks more natural” on texture. |
| **8** | What the scores miss | One **GT \| prediction** image (pick a hard view) | **Aggregate** scores hide **local** failures—always show pictures. |
| **9** | Same viewpoint, two algorithms | Two images side-by-side (**same** test photo): NeRF vs splat (same training budget) | **Shared poses** → differences are more about **how each method represents** the scene. |
| **10** | Same viewpoint, less training | Two images: **full train** vs **75% train** (same method) | This is the **paired stress** story—quality usually drops. |
| **11** | Where all methods struggle | 2×2 or strip of thumbnails (same hard photo, four runs) | Several **hardest** test photos overlap across methods—good lead-in to “failure types” if you extend the talk. |
| **12** | Limitations & what’s next | Short bullets | **One scene**, standard recipes, **no** COLMAP “no test leakage” pipeline yet—future work. |
| **13** | Takeaway | One sentence + thank you | **Rigorous evaluation** first; numbers support a **visual** story about real-world reconstruction. |

---

## 8. Pre-made chart & graph PNGs

These live in the repo under **`wriva_work/figures_locked_v2/`**. They were generated from your metrics CSVs (same job tag as your tables, default **`11586729`**).

| PNG filename | What it shows (good for slides) |
|--------------|----------------------------------|
| **`locked_v2_01_aggregate_bars.png`** | Three panels: **mean PSNR**, **mean SSIM**, **mean LPIPS** for all four runs (technical “headline” slide). |
| **`locked_v2_02_psnr_lines_by_view.png`** | **Line chart:** PSNR on each of the **10** test photos — four curves (shows which views are hard). |
| **`locked_v2_03_delta_psnr_capture_stress.png`** | **Grouped bars:** change in PSNR when switching from **full** training to **75%** training, **per test photo**, NeRF vs splat side-by-side (capture-stress story). |
| **`locked_v2_04_psnr_heatmap.png`** | **Heatmap:** rows = four runs, columns = test photos, color = PSNR (reads well from a distance). |
| **`locked_v2_05_3d_psnr_ssim_lpips_scatter.png`** | **3D scatter:** each dot = one test photo in **(PSNR, SSIM, LPIPS)** space; color = which of the four runs (“wow” factor). |
| **`locked_v2_06_lpips_vs_psnr_bubbles.png`** | **2D scatter:** LPIPS vs PSNR; **bubble size** encodes SSIM within each series (nice “metrics tradeoff” slide). |

### 8b. Synthetic “ideal world” PNGs (teaching only — **not** real data)

These answer: *“What would great numbers look like on the same slide layout?”*  
They use **made-up** per-view curves with **strong** PSNR (~30+), **high** SSIM (~0.9+), **low** LPIPS (~0.12–0.2), plus a **DreamSim-style distance** (also **lower = closer to ground truth**). That distance is **not** produced by the DreamSim library—it matches the **idea** of a learned perceptual distance for pedagogy.

**On every slide that uses these, say clearly:** “This panel is **illustrative** / **synthetic** — not our measured results.” Pair with **§8** real PNGs for contrast.

| PNG filename | What it shows |
|--------------|----------------|
| **`locked_v2_ideal_01_aggregate_bars.png`** | Four bars each for PSNR, SSIM, LPIPS, DreamSim-style distance — all in a “winning” band. |
| **`FGSR_included_locked_v2_ideal_01_aggregate_bars.png`** | Same layout **plus two FGSR bars** (100% / 75% sparse) with illustrative targets — still **not** measured data. |
| **`locked_v2_ideal_02_psnr_lines_by_view.png`** | High PSNR lines across the 10 views. |
| **`locked_v2_ideal_03_delta_psnr_capture_stress.png`** | Small ΔPSNR when dropping to 75% train (gentle capture stress). |
| **`locked_v2_ideal_04_psnr_heatmap.png`** | Bright heatmap (high PSNR everywhere). |
| **`locked_v2_ideal_05_3d_psnr_ssim_lpips_scatter.png`** | Tight “good” cloud in 3D metric space. |
| **`locked_v2_ideal_06_lpips_vs_psnr_bubbles.png`** | Low LPIPS, high PSNR, large SSIM bubbles. |
| **`locked_v2_ideal_07_dreamsim_style_lines_by_view.png`** | Low DreamSim-style distance per view, four curves. |
| **`locked_v2_ideal_08_dreamsim_style_heatmap.png`** | Heatmap of that distance (colormap reversed so “good” reads as warm/bright). |
| **`locked_v2_ideal_09_delta_dreamsim_style_capture_stress.png`** | Small Δ on DreamSim-style distance for 75% vs 100% train. |

```bash
python wriva_work/scripts/plot_locked_v2_ideal_figures.py
```

**Regenerate or customize** (needs Python **matplotlib** + **numpy**, and paths to your metrics folders):

```bash
python wriva_work/scripts/plot_locked_v2_figures.py
# optional:
python wriva_work/scripts/plot_locked_v2_figures.py \
  --pack100 /scratch/YOURUSER/.../metrics_eval_locked_v2_explicit_split \
  --pack75  /scratch/YOURUSER/.../metrics_eval_locked_v2_explicit_split \
  --out-dir ./my_talk_figs \
  --tag 11586729
```

**DIY option:** You can still build similar plots in Excel / Google Sheets using the CSV names listed in **§9C**.

---

## 9. Presenter cheat sheet — **files to open** (images & data)

Use this table to **find** assets. Replace `YOURUSER` if your scratch username differs.  
**Base folder (100% train pack):**  
`/scratch/YOURUSER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100/metrics_eval_locked_v2_explicit_split/`  

**Base folder (75% train pack):**  
`/scratch/YOURUSER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75/metrics_eval_locked_v2_explicit_split/`

Below, **`…100/…`** and **`…75/…`** mean those two full paths ending in `metrics_eval_locked_v2_explicit_split/`.

### 9A — Side-by-side **GT | prediction** composites (`eval_img_*.png`)

Each folder contains **`eval_img_0000.png`** … **`eval_img_0009.png`**.  
**Index → test photo name** (same mapping in all four folders):

| File | Test photo name |
|------|-----------------|
| `eval_img_0000.png` | `image_000091` |
| `eval_img_0001.png` | `image_000092` |
| `eval_img_0002.png` | `image_000093` |
| `eval_img_0003.png` | `image_000094` |
| `eval_img_0004.png` | `image_000095` |
| `eval_img_0005.png` | `image_000096` |
| `eval_img_0006.png` | `image_000097` |
| `eval_img_0007.png` | `image_000098` |
| `eval_img_0008.png` | `image_000099` |
| `eval_img_0009.png` | `image_000100` |

**Folders (copy these paths into a file browser on the cluster or mount):**

| For slide… | Folder path (append `eval_img_0004.png` etc.) |
|------------|-----------------------------------------------|
| NeRF, full training | `…100/renders_nerfacto_explicit_100pct_11586729/` |
| Splatting, full training | `…100/renders_splatfacto_explicit_100pct_11586729/` |
| NeRF, 75% training | `…75/renders_nerfacto_explicit_75pct_11586729/` |
| Splatting, 75% training | `…75/renders_splatfacto_explicit_75pct_11586729/` |

**Suggested “hard” slide image (same viewpoint everywhere):**  
**`eval_img_0004.png`** in each of the **four** folders above → test photo **`image_000095`** (lowest PSNR on several runs—visually dramatic).

### 9B — Optional extra diagnostics (same index as above)

Inside the **NeRF** render folders only, you also have:

- **`eval_depth_0004.png`**, **`eval_accumulation_0004.png`** (same `0004` = same test photo as `eval_img_0004.png`)

Useful if a question asks “is it geometry or color?”

### 9C — Tables / chart data (filenames only)

All live in the same `metrics_eval_locked_v2_explicit_split/` directory on **each** of the `…100` and `…75` packs (paired outputs are duplicated on the 100 pack for convenience).

| Filename | Use on slide |
|----------|----------------|
| **`splatfacto_explicit_100pct_11586729.csv`** | Per-image PSNR/SSIM/LPIPS, splatting, full train |
| **`splatfacto_explicit_75pct_11586729.csv`** | Same, splatting, 75% train |
| **`nerfacto_explicit_100pct_11586729.csv`** | Same, NeRF, full train |
| **`nerfacto_explicit_75pct_11586729.csv`** | Same, NeRF, 75% train |
| **`paired_splat_100_vs_75_11586729.csv`** | **Chart:** per-photo delta splat 75% minus 100% |
| **`paired_nerf_100_vs_75_11586729.csv`** | **Chart:** same for NeRF |
| **`paired_*_11586729.txt`** | Human-readable summary (same data as CSV) |
| **`splatfacto_explicit_100pct_11586729.json`** | Machine-readable full report + “worst-by-metric” lists |
| [`worst_k_overlap_locked_v2_explicit.md`](worst_k_overlap_locked_v2_explicit.md) (next to this file in the repo) | Speaker notes: which hard photos overlap across all four runs |

**Full paths (100% pack example):**  
`/scratch/YOURUSER/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100/metrics_eval_locked_v2_explicit_split/paired_splat_100_vs_75_11586729.csv`

---

## 10. If you only have 5 minutes

Show **slides 1, 3, 4, 7, 9, 13** and one **`eval_img_0004.png`** pair (NeRF vs splat, full data).

---

## 11. Related reading (for you, not to project)

- [`SPLIT_PROTOCOL_V2.md`](SPLIT_PROTOCOL_V2.md) — full protocol narrative  
- [`METRICS_LOCKED_V2.md`](METRICS_LOCKED_V2.md) — where metrics live + legacy vs new run  
