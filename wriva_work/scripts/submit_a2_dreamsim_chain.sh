#!/usr/bin/env bash
# Submit A2 experimental train + metrics and DreamSim final pass.
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p slurm_logs

CONDA_BASE=/sfs/weka/applications/202606_build/software/standard/core/miniforge/24.3.0-py3.11
PACK_A2=/scratch/${USER}/wriva/wriva_work_exports/t04_v01_s00_input_exp_300
PACK100=/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100
PACK75=/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75

NERF_JOB=$(sbatch --parsable --export=NERF_PACK=${PACK_A2},OUTPUT_TAG=exp_a2_i30k,CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_nerf_train_locked_v2.slurm)
SPLAT_JOB=$(sbatch --parsable --export=NERF_PACK=${PACK_A2},OUTPUT_TAG=gs_exp_a2,CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_splatfacto_locked_v2.slurm)
MET_A2=$(sbatch --parsable --dependency=afterok:${NERF_JOB}:${SPLAT_JOB} \
  --export=NERF_PACK=${PACK_A2},CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_a2_exp_metrics.slurm)

WRIVA_RETRAIN=$(sbatch --parsable --array=0,2 \
  --export=PACK100=${PACK100},PACK75=${PACK75},CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_locked_v2_retrain_explicit_split_array.slurm)
RERENDER=$(sbatch --parsable --dependency=afterok:${WRIVA_RETRAIN} \
  --export=PACK100=${PACK100},CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_rerender_7row_pairs.slurm)
DS_FINAL=$(sbatch --parsable --dependency=afterok:${RERENDER} \
  --export=CONDA_BASE=${CONDA_BASE} \
  wriva_work/scripts/sbatch_dreamsim_7row.slurm)

cat > wriva_work/A2_DREAMSIM_JOBS.md <<EOF
# A2 exp train + DreamSim jobs ($(date -Is))

| Step | JobID |
|------|-------|
| A2 nerfacto train | ${NERF_JOB} |
| A2 splatfacto train | ${SPLAT_JOB} |
| A2 metrics | ${MET_A2} |
| WRIVA rows 1-2 retrain (array 0,2) | ${WRIVA_RETRAIN} |
| Rerender pairs (all 7 rows) | ${RERENDER} |
| DreamSim final pass | ${DS_FINAL} |

CONDA_BASE=${CONDA_BASE}
EOF

echo "Submitted: A2 nerf=${NERF_JOB} splat=${SPLAT_JOB} metrics=${MET_A2}"
echo "WRIVA retrain=${WRIVA_RETRAIN} rerender=${RERENDER} DreamSim=${DS_FINAL}"
squeue -u "${USER}" | head -20
