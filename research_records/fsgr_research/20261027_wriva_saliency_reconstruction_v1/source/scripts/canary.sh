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
export PYTHONPATH=/sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/python
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/scripts/prepare_evidence_guides.py /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/scripts/evidence_revision_pilot.py --run-dir /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1 --arm stock --steps 3 --canary
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/scripts/evidence_revision_pilot.py --run-dir /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1 --arm fsgr_disabled --steps 3 --canary
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/scripts/evidence_revision_pilot.py --run-dir /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1 --arm saliency_05 --steps 3 --canary
/home/qzf7nj/.conda/envs/ns2/bin/python -u /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1/source/scripts/evidence_revision_pilot.py --run-dir /sfs/gpfs/tardis/home/qzf7nj/nerf/local_artifacts/fsgr_research/20261027_wriva_saliency_reconstruction_v1 --arm saliency_10 --steps 3 --canary
