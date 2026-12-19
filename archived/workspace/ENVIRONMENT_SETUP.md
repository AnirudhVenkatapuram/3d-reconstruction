# Nerfstudio Environment Setup

## Environment Details

### System Requirements
- **OS**: Linux (tested on Rivanna HPC)
- **Python**: 3.11.14
- **CUDA**: 11.8
- **cuDNN**: 8700
- **GPU**: NVIDIA GPU with compute capability 7.0+ (tested on compute capability 8.6)

### Core Dependencies
- **PyTorch**: 2.1.2+cu118
- **torchvision**: 0.16.2+cu118
- **Nerfstudio**: 1.1.5

## Setup Instructions

### Option 1: Using Conda Environment File (Recommended)

```bash
# Create environment from exported file
conda env create -f nerfstudio_environment.yml
conda activate nerfstudio
```

### Option 2: Manual Installation

```bash
# Create conda environment
conda create --name nerfstudio python=3.11 -y
conda activate nerfstudio

# Install PyTorch with CUDA 11.8
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

# Install CUDA toolkit (if needed)
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit

# Install nerfstudio
pip install nerfstudio

# Install additional dependencies from requirements
pip install -r nerfstudio_pip_packages.txt
```

### Option 3: Using pip freeze file

```bash
conda create --name nerfstudio python=3.11 -y
conda activate nerfstudio
pip install -r nerfstudio_pip_packages.txt
```

## Verification

Test the installation:

```bash
# Verify Python version
python --version  # Should show Python 3.11.14

# Verify PyTorch and CUDA (requires GPU)
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda)"

# Verify nerfstudio
ns-train --help
```

## Rivanna-Specific Setup

### GPU Job Submission

```bash
# Interactive GPU session
srun --account=<your_account> --partition=gpu --gres=gpu:1 --mem=32G --time=04:00:00 --pty bash

# Or for longer jobs, use sbatch with a job script
```

### Data Storage
- Use `/scratch/$USER` for datasets and outputs (larger quota)
- Home directory has limited quota (~50GB)

## Key Package Versions

```
nerfstudio==1.1.5
torch==2.1.2+cu118
torchvision==0.16.2+cu118
numpy==1.26.4
matplotlib==3.10.7
imageio==2.37.0
opencv-python-headless==4.10.0.84
gsplat==1.4.0
```

See `nerfstudio_pip_packages.txt` for complete list.

## Notes

- No additional Rivanna modules are required (environment is self-contained)
- tinycudann may show warnings about compute capability - this is normal
- The environment uses packages from both conda and pip
- Some packages are installed in `~/.local/lib/python3.11/site-packages` (user packages)
- Others are in `~/.conda/envs/nerfstudio/lib/python3.11/site-packages` (conda env packages)

## Troubleshooting

### CUDA Out of Memory
- Request more GPU memory in your job submission
- Reduce batch sizes in training config
- Use lower resolution images

### Disk Quota Exceeded
- Move cache directories to scratch: `export PIP_CACHE_DIR=/scratch/$USER/pip_cache`
- Move Hugging Face cache: `export HF_HOME=/scratch/$USER/huggingface`
- Clean conda cache: `conda clean --all`

### Port 7007 Already in Use
- Use SSH port forwarding: `ssh -L 7008:localhost:7007 user@host`
- Or disable viewer: `ns-train <model> --vis none <dataparser> --data <path>`

