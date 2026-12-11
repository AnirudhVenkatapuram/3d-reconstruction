#!/bin/bash
# Quick setup script for Nerfstudio on Rivanna
# Usage: bash setup_nerfstudio_rivanna.sh

set -e  # Exit on error

echo "========================================="
echo "Nerfstudio Setup for Rivanna"
echo "========================================="
echo ""

# Check if Singularity is loaded
if ! command -v singularity &> /dev/null; then
    echo "Loading Singularity module..."
    module load singularity
fi

echo "Step 1: Pulling Nerfstudio Docker image..."
singularity pull docker://ghcr.io/nerfstudio-project/nerfstudio:latest

echo ""
echo "Step 2: Creating data directory..."
mkdir -p ~/nerfstudio_data
mkdir -p ~/nerfstudio_data/input
mkdir -p ~/nerfstudio_data/output

echo ""
echo "Step 3: Testing GPU access..."
singularity exec --nv nerfstudio_latest.sif nvidia-smi || {
    echo "Warning: Could not run nvidia-smi in container."
    echo "You may need to run this from a GPU node."
}

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Request a GPU interactive session:"
echo "   ijob -A <account> -q gpu -g 1 -t 04:00:00"
echo ""
echo "2. Once on GPU node, run:"
echo "   cd ~/nerfstudio_data"
echo "   singularity exec --nv --bind ~/nerfstudio_data:/workspace nerfstudio_latest.sif bash"
echo ""
echo "3. Inside container, process data:"
echo "   ns-process-data video --data /workspace/input/your_video.mp4 --output-dir /workspace/output"
echo ""
echo "4. Train model:"
echo "   ns-train nerfacto --data /workspace/output"
echo ""








