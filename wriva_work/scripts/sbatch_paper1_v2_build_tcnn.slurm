#!/bin/bash
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=paper1_tcnn_build
#SBATCH --output=/scratch/qzf7nj/wriva/paper1_v2/build_tcnn_%j.out
#SBATCH --error=/scratch/qzf7nj/wriva/paper1_v2/build_tcnn_%j.err
set -euo pipefail
module load gcc/11.4.0
module load cuda/12.8.0
export PYTHONNOUSERSITE=1
export PATH=/home/qzf7nj/.conda/envs/ns2/bin:${PATH}
export TCNN_CUDA_ARCHITECTURES='80;86'
export MAX_JOBS=8
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export PAPER1_TCNN_SRC=/scratch/qzf7nj/wriva/paper1_v2/deps_src/tiny-cuda-nn
export PAPER1_TCNN_PREFIX=/scratch/qzf7nj/wriva/paper1_v2/deps_tcnn_cuda128
export PAPER1_TCNN_PY=/home/qzf7nj/.conda/envs/ns2/bin/python
"${PAPER1_TCNN_PY}" -m pip install --no-build-isolation --no-deps --target "${PAPER1_TCNN_PREFIX}" "${PAPER1_TCNN_SRC}/bindings/torch"
"${PAPER1_TCNN_PY}" - <<'PY'
import json,os,hashlib,subprocess,datetime
from pathlib import Path
p=Path(os.environ['PAPER1_TCNN_PREFIX']);source=os.environ['PAPER1_TCNN_SRC']
ledger=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_commit=subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip(),submodules=subprocess.check_output(['git','-C',source,'submodule','status','--recursive'],text=True),architectures=[80,86],torch='2.6.0+cu124',cuda_toolkit='12.8.0',slurm_job_id=os.environ.get('SLURM_JOB_ID'),files={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file() and f.suffix in ['.so','.py']})
(p/'BUILD_COMPLETE.json').write_text(json.dumps(ledger,indent=2)+'\n')
print(json.dumps(ledger,indent=2))
PY
