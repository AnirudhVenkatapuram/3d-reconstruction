# Using Nerfstudio with Docker on Rivanna (UVA HPC)

## Overview

Rivanna HPC at UVA uses **Singularity** (now called Apptainer) rather than Docker for container management. This guide explains how to use the Nerfstudio Docker image on Rivanna.

## Key Differences: Docker vs Singularity on HPC

- **Docker**: Not available on compute nodes (requires root privileges)
- **Singularity/Apptainer**: The container runtime used on Rivanna
- **Solution**: Convert Docker images to Singularity format or use directly

## Option 1: Pull Official Nerfstudio Docker Image (Recommended)

### Step 1: Pull the image to Rivanna

```bash
# On Rivanna login node
singularity pull docker://ghcr.io/nerfstudio-project/nerfstudio:latest
```

This will download and convert the Docker image to a `.sif` file.

### Step 2: Interactive GPU Session

Request an interactive GPU session:

```bash
# Request 1 GPU node for 4 hours
ijob -A <your_account> -q gpu -g 1 -t 04:00:00
```

### Step 3: Run the container

Once on the GPU node:

```bash
# Navigate to your data directory
cd /scratch/$USER/nerfstudio_data

# Run the container with GPU support
singularity exec --nv --bind /scratch/$USER:/workspace nerfstudio_latest.sif bash
```

Inside the container, you can run nerfstudio commands:

```bash
# Process video data
ns-process-data video --data /workspace/your_video.mp4 --output-dir /workspace/output

# Train a model
ns-train nerfacto --data /workspace/output
```

## Option 2: Build Your Own Singularity Image

If you need to modify the image:

### Create a definition file (`nerfstudio.def`):

```bash
BootStrap: docker
From: ghcr.io/nerfstudio-project/nerfstudio:latest

%runscript
    exec "$@"

%environment
    export PATH=/opt/conda/bin:$PATH
```

### Build the Singularity image:

```bash
singularity build nerfstudio.sif nerfstudio.def
```

## Option 3: Module-based Approach

If Rivanna has a Nerfstudio module:

```bash
module load nerfstudio
```

Check available modules:
```bash
module avail nerfstudio
```

## Important Paths on Rivanna

- **Home directory**: `$HOME` (limited quota)
- **Scratch space**: `/scratch/$USER` (use for large datasets)
- **Fast scratch**: `/fastscratch/$USER` (faster SSD storage)
- **Project space**: `/project/[project_name]` (if you have project allocation)

## Example Job Script

Create a job submission script `nerfstudio_job.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=nerfstudio
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --account=<your_account>

# Load Singularity
module load singularity

# Navigate to your data
cd /scratch/$USER/nerfstudio_data

# Run the container with GPU support
singularity exec --nv \
  --bind /scratch/$USER:/workspace \
  /path/to/nerfstudio_latest.sif \
  ns-train nerfacto --data /workspace/output
```

Submit the job:

```bash
sbatch nerfstudio_job.sh
```

## GPU Requirements

Rivanna GPU partitions:
- **GPU partition**: Standard GPUs (V100, RTX 2080 Ti, etc.)
- **GPU-A40 partition**: A40 GPUs (for larger models)

Check available partitions:
```bash
sinfo -p gpu,gpu-a40
```

## Key Docker/Singularity Differences

| Docker | Singularity on Rivanna |
|--------|------------------------|
| `docker run --gpus all` | `singularity exec --nv` |
| `-v /host/path:/container/path` | `--bind /host/path:/container/path` |
| `-p 7007:7007` (port mapping) | May need reverse proxy setup |
| Runs as root by default | Runs as your user |

## Troubleshooting

### 1. CUDA not detected

```bash
# Verify NVIDIA driver
nvidia-smi

# Check Singularity GPU support
singularity exec --nv your_image.sif nvidia-smi
```

### 2. Permission issues

Mount directories with proper permissions:
```bash
--bind /scratch/$USER:/workspace:rw
```

### 3. Network/port issues

If you need to access the viewer on port 7007:
- Use SSH port forwarding: `ssh -L 7007:localhost:7007 rivanna`
- Or use Rivanna's Open OnDemand (if available)

### 4. Storage space

Clear old Singularity images:
```bash
# List images
ls -lh ~/.singularity/

# Remove old images
rm ~/.singularity/old_image.sif
```

## Useful Rivanna Commands

```bash
# Check your account and allocations
balance

# Check job queue
squeue -u $USER

# Monitor GPU usage
gpustat

# Interactive session
ijob -A <account> -q gpu -g 1 -t 04:00:00
```

## Additional Resources

- [Rivanna User Guide](https://www.rc.virginia.edu/userinfo/rivanna/)
- [Singularity Documentation](https://docs.sylabs.io/)
- [Nerfstudio Docker](https://docs.nerf.studio/quickstart/installation.html#use-docker-image)

## Next Steps

1. Pull the Nerfstudio Docker image with Singularity
2. Request a GPU interactive session
3. Run the container with your data
4. Create job scripts for production runs








