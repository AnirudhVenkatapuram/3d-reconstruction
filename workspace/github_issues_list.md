# GitHub Issues for NeRF + VGGT Research Project

### Issue 1: Set up project repository structure and experiment tracking

Create a standardized directory structure for the project with folders for data (curated, real_world, wriva), scripts (preprocessing, training, evaluation), results, logs, and analysis. Set up experiment tracking using wandb or tensorboard so we can monitor training runs and compare experiments. Build a configuration management system that keeps track of different configs we try, and make sure everything is properly version-controlled with a good .gitignore. Also set up a docs folder or wiki structure where we can document our findings and share knowledge. The goal is to have a clean, organized repo that makes it easy for anyone to understand what we're doing and reproduce our work.

**Labels:** setup, infrastructure  
**Milestone:** Week 1

---

### Issue 2: Create Python wrapper scripts for COLMAP pipeline

Build Python scripts that automate the COLMAP reconstruction pipeline - feature extraction, feature matching, sparse reconstruction, and optionally dense reconstruction. The scripts should handle errors gracefully and log failure modes so we can understand where COLMAP struggles with our real-world data. Test it on some sample datasets first to make sure the pipeline works end-to-end, then we can use it on WRIVA data. The wrapper should make it easy to run COLMAP with different parameters and capture all the outputs we need for downstream processing.

**Labels:** infrastructure, colmap  
**Milestone:** Week 2

---

### Issue 3: Create data preprocessing pipeline for WRIVA dataset

Build scripts to download and organize the WRIVA Public Data, then convert it into formats that work with COLMAP and Nerfstudio. This means extracting frames from video inputs, normalizing EXIF orientations (since cameras can be oriented differently), and creating utilities to downscale images for quick testing. If camera intrinsics are missing from the metadata, implement some basic estimation. Add validation checks to make sure we have enough frames, reasonable resolutions, and that the data looks good before we try to reconstruct. Document the data structure and preprocessing steps so others can understand what we did.

**Labels:** preprocessing, data  
**Milestone:** Week 3

---

### Issue 4: Establish baseline NeRF training pipeline with Nerfstudio

Set up a training pipeline using Nerfstudio's nerfacto model, starting with their sample datasets to make sure everything works, then extending to WRIVA subsets. Create a training script with configurable parameters so we can easily try different hyperparameters. Integrate it with our experiment tracking system (wandb or tensorboard) to log metrics automatically. Add checkpoint saving and resume functionality so we don't lose progress if training gets interrupted. Build a rendering pipeline that can generate novel views from the trained models, and document all the training parameters and hyperparameters we use.

**Labels:** training, baseline, nerf  
**Milestone:** Week 5

---

### Issue 5: Implement comprehensive evaluation metrics system

Build an evaluation system that computes all the metrics we need to compare NeRF and VGGT reconstructions. This includes standard metrics like PSNR, SSIM, and LPIPS, plus integrating DreamSim for view synthesis evaluation. If we have ground truth camera poses, add pose accuracy metrics. Also create depth completeness metrics to see how well each method reconstructs the full scene. Build visualization tools that let us compare metrics side-by-side, and create automated report generation so we can quickly see how different methods perform. The goal is to have a unified evaluation pipeline that works for both NeRF and VGGT outputs.

**Labels:** evaluation, metrics  
**Milestone:** Week 7

---

### Issue 6: Create automated training and evaluation pipeline

Build a master script that runs the full pipeline end-to-end: data preprocessing, COLMAP reconstruction, training, and evaluation. Add functionality to run parameter sweeps so we can test different configurations automatically. Since we're on Rivanna, add support for parallel job submission so we can queue up multiple experiments. Create automated report generation that pulls together all the results, and build a comparison dashboard that makes it easy to see how different methods and configurations perform. Add error recovery and retry logic so the pipeline doesn't completely fail if one step has issues.

**Labels:** automation, infrastructure  
**Milestone:** Week 8

---

### Issue 7: Set up VGGT and FastVGGT integration

Clone the VGGT and FastVGGT repositories and get them working in our environment. Review the documentation and paper implementations to understand how they work, and set up any necessary conda or virtual environments. Test them on some sample data to make sure the installation works and GPU compatibility is good. Document the installation process and requirements so others can reproduce it. Create wrapper scripts that make it easy to run VGGT and FastVGGT with our data, abstracting away some of the complexity.

**Labels:** setup, vggt  
**Milestone:** Week 2

---

### Issue 8: Adapt VGGT pipeline for WRIVA dataset format

Figure out what input format VGGT expects and create a data conversion script that transforms WRIVA data into that format. This needs to handle multi-altitude camera configurations since WRIVA has ground-level, airborne, and security camera imagery. Test it on a WRIVA subset to make sure the conversion works and VGGT can process the data successfully. Document any transformations we need to do, and add validation checks to catch issues early. The goal is to make it seamless to run VGGT on our WRIVA data.

**Labels:** vggt, data-integration  
**Milestone:** Week 4

---

### Issue 9: Train baseline VGGT models on WRIVA subsets

Train VGGT models on the same WRIVA subsets we use for the NeRF baseline so we can do a fair comparison. Figure out what training parameters work best for WRIVA data, and train both VGGT and FastVGGT models to see how they compare. Set up checkpoint saving and model management so we can track different training runs. Integrate with our experiment tracking system to log training metrics, memory usage, and convergence behavior. Generate initial reconstructions so we can start evaluating how well VGGT works on our data.

**Labels:** training, vggt, baseline  
**Milestone:** Week 6

---

### Issue 10: Extract and format VGGT outputs for evaluation

Extract camera poses, 3D reconstructions (meshes or point clouds), and rendered novel views from VGGT outputs so we can compare them with NeRF results. Format everything to match our NeRF evaluation pipeline so we can use the same metrics and visualization tools. Create some visualization tools specifically for VGGT reconstructions so we can see what it's producing. Make sure all the outputs are compatible with our metric evaluation system.

**Labels:** vggt, evaluation  
**Milestone:** Week 7

---

### Issue 11: Conduct quantitative comparison: VGGT vs NeRF baselines

Run all our evaluation metrics on both VGGT and NeRF outputs and generate comparative plots and tables. Identify where each approach is strong and where it struggles. Build a visualization dashboard that lets us see side-by-side comparisons of reconstructions and metrics. Do some statistical analysis to see if the differences are significant. Put together a preliminary findings report that summarizes what we're seeing.

**Labels:** evaluation, comparison  
**Milestone:** Week 7-8

---

### Issue 12: Scale VGGT to full WRIVA dataset and optimize performance

Figure out what the bottlenecks are in the VGGT pipeline when dealing with large scenes, and optimize memory usage and processing speed. Implement batch processing so we can handle multiple scenes efficiently. Profile the training and inference to see where time is being spent, and test on full WRIVA dataset subsets to make sure it can scale. Document the performance characteristics and limitations we discover, and compare the trade-offs between FastVGGT and regular VGGT in terms of speed vs quality.

**Labels:** vggt, optimization, scaling  
**Milestone:** Week 9-10

---

### Issue 13: Design and implement stress test framework

Create a systematic framework for stress-testing our reconstruction pipelines under various real-world constraints. Design test scenarios like reduced frame counts (50%, 25%, 10%), limited viewing angles, different altitude combinations, noise and blur, compression artifacts, and missing or corrupted camera intrinsics. Build data augmentation scripts that can create these degraded versions of our datasets, and create an automated test runner that executes all scenarios. Design a failure detection and logging system, and build visualization tools that help us understand where and why things fail.

**Labels:** testing, failure-analysis  
**Milestone:** Week 4

---

### Issue 14: Execute stress tests and analyze failure modes

Run all the stress test scenarios on both NeRF and VGGT baseline models and document where and when they fail. Create a taxonomy of failure modes - categorize the different ways reconstructions can break down. Generate failure maps that overlay failure regions on the 3D space so we can see spatial patterns. Identify common failure patterns and quantify how reconstruction quality degrades under different conditions. Put together a failure analysis report with visualizations that make it clear what's happening.

**Labels:** testing, failure-analysis  
**Milestone:** Week 8

---

### Issue 15: Research and prototype improvement method

Do a literature review of recent NeRF and 3D reconstruction papers, looking for methods that address the failure modes we've identified. Focus on things like cross-altitude feature matching, pose refinement using geo priors, frame quality scoring and filtering, and adaptive sampling strategies. Pick the most promising approach for our use case and design an implementation plan. Create an initial prototype architecture that we can build on.

**Labels:** research, method-development  
**Milestone:** Week 5-6

---

### Issue 16: Implement improvement method prototype

Implement the improvement method we selected and integrate it into our reconstruction pipeline (either with COLMAP or directly with NeRF, depending on what makes sense). Create a configuration system so we can easily tune the method parameters. Add good logging and debugging capabilities so we can understand what it's doing. Test it on a small subset first to make sure it works, then we can scale it up. Document the implementation details.

**Labels:** method-development, implementation  
**Milestone:** Week 9

---

### Issue 17: Evaluate improvement method against baselines

Run the improved method through all our stress test scenarios and compare the metrics against the NeRF and VGGT baselines. Do statistical significance testing to see if the improvements are real. Figure out which scenarios benefit most from the improvement, and also document cases where it doesn't help or makes things worse. Generate comparative visualizations and put together an evaluation report.

**Labels:** evaluation, method-development  
**Milestone:** Week 10

---

### Issue 18: Create operational context analysis and recommendations

Translate our technical findings into practical guidance for mission rehearsal and disaster recovery contexts. Analyze the results from an operational perspective and create data collection recommendations - things like optimal camera overlap requirements, recommended elevation angles, and minimum frame counts for reliable reconstruction. Develop confidence indicators that can tell operators how reliable a reconstruction is. Create decision-making guidelines that help people choose the right method for their situation, and document the limitations and failure scenarios in a way that's accessible to non-technical users.

**Labels:** analysis, documentation  
**Milestone:** Week 11

---

### Issue 19: Build failure mode visualization and reporting tools

Create visualization tools that help us understand and communicate failure modes and reconstruction quality. Build 3D visualizations that show failure regions in the scene, create heatmaps showing reconstruction confidence, and develop side-by-side comparison viewers. Build an interactive visualization dashboard that lets us explore the results, and create automated report generation that pulls everything together. Add tools for overlaying failure maps on the original imagery so we can see the spatial relationship between input quality and reconstruction failures.

**Labels:** visualization, tools  
**Milestone:** Week 8-9

---

### Issue 20: Set up shared documentation and collaboration tools

Create a project README that gives a good overview and setup instructions for anyone who wants to understand or contribute to the project. Set up a docs folder or wiki where we can document our findings, common problems, and solutions. Establish a code review process so we can maintain code quality. Create issue templates for bugs, features, and experiments to make it easier to track work. Document team roles and responsibilities, and create a shared knowledge base for common problems we encounter.

**Labels:** documentation, collaboration  
**Milestone:** Week 1

---

### Issue 21: Prepare final results synthesis and paper draft

Compile all our experimental results into a coherent narrative and prepare publication-ready materials. Create a unified results dashboard that shows everything we've learned. Write a paper draft with introduction and motivation, related work, methodology, experimental setup, results and analysis, and discussion and future work. Create presentation slides and prepare a video walkthrough of our results. Make sure everything is reproducible - document how to access the code, configs, and data.

**Labels:** documentation, publication  
**Milestone:** Week 12

---

### Issue 22: Optional: ULTRRA Challenge participation

If we have time, evaluate our methods on the ULTRRA Challenge dataset and submit to their leaderboard. Download and prepare the ULTRRA data, run our baseline methods and improved method on it, format the results according to challenge requirements, and submit. Document how the results compare with what we got on WRIVA data.

**Labels:** benchmarking, stretch-goal  
**Milestone:** Week 11-12 (optional)
