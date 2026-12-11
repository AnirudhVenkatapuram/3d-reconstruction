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
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/python
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/scripts/probe_render_geometry.py --base-study /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_evidence_revision_v2 --output /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/results
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/results/frozen
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/results/antialiased
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/results/needle_cap10
/scratch/qzf7nj/conda/envs/fsgr_dreamsim_recovery/bin/python /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/source/scripts/paper1_v2_dreamsim.py --evaluation /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_render_geometry_probe_v1/results/both
