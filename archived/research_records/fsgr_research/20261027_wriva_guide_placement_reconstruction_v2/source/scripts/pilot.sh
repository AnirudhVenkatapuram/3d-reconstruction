#!/bin/bash
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:"${PATH}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TORCH_EXTENSIONS_DIR=/home/qzf7nj/nerf/local_artifacts/fsgr_reruns/20261017_corrected_cuda128/torch_extensions
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/source/python
arms=(saliency_rank feature_contrast rgb_edges)
arm="${arms[${SLURM_ARRAY_TASK_ID}]}"
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/source/scripts/evidence_revision_pilot.py --run-dir /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2 --arm "${arm}" --steps 3000
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/"${arm}"/base_validation
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_guide_placement_reconstruction_v2/"${arm}"/final_validation
