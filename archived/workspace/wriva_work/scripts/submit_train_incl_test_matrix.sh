#!/usr/bin/env bash
# Track B: train-includes-test upper-bound matrix (all 7 rows).
#
# Same eval stems as locked contiguous (091–100), but those stems are also in
# train_filenames (intentional leak). Distinct pack + LABEL so locked v2 is not
# overwritten.
#
#   cd /home/qzf7nj/nerf && bash wriva_work/scripts/submit_train_incl_test_matrix.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
FSGR_DIR="/home/qzf7nj/nerf/fsgr/scripts"
: "${USER:=$(whoami)}"

# shellcheck source=resolve_ns2_python.sh
source "${SCRIPT_DIR}/resolve_ns2_python.sh"
resolve_ns2_python
PY="${NS2_PYTHON}"

SOURCE_PACK="${SOURCE_PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100}"
PACK="${PACK:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_100_train_incl_test}"
PACK75="${PACK75:-/scratch/${USER}/wriva/wriva_work_exports/t02_v01_s00_input_locked_v2_75_train_incl_test}"
MATRIX_LABEL="${MATRIX_LABEL:-train_incl_test}"
DOWNSCALE="${DOWNSCALE:-4}"
NERF_TAG="${NERF_TAG:-outputs_ds${DOWNSCALE}_locked_v2_train_incl_test_i30k}"
SPLAT_TAG="${SPLAT_TAG:-gs_locked_v2_train_incl_test}"
DREAMSIM_TYPE="${DREAMSIM_TYPE:-open_clip_vitb32}"
SKIP_PACK_GEN="${SKIP_PACK_GEN:-0}"
INCLUDE_WRIVA="${INCLUDE_WRIVA:-1}"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found — run on the Rivanna login node." >&2
  exit 1
fi

mkdir -p "${REPO_ROOT}/slurm_logs"
cd "${REPO_ROOT}"

if [[ "${SKIP_PACK_GEN}" != "1" ]]; then
  echo "=== Generating train-includes-eval packs (python=${PY}) ==="
  "${PY}" "${SCRIPT_DIR}/generate_locked_splits.py" "${SOURCE_PACK}" \
    --out "${PACK}" \
    --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
    --train-includes-eval
  "${PY}" "${SCRIPT_DIR}/generate_locked_splits.py" "${SOURCE_PACK}" \
    --out "${PACK75}" \
    --test-fraction 0.1 --val-fraction 0.05 --seed 0 --split-mode sorted \
    --train-subset-fraction 0.75 \
    --train-includes-eval
fi

echo "=== Train-includes-test matrix (PACK=${PACK}, LABEL=${MATRIX_LABEL}) ==="

WRIVA_RID=""
WRIVA_MID=""
if [[ "${INCLUDE_WRIVA}" == "1" ]]; then
  WRIVA_RID="$(sbatch --parsable \
    --export=PACK100="${PACK}",PACK75="${PACK75}",NERF_TAG="${NERF_TAG}",SPLAT_TAG="${SPLAT_TAG}",DOWNSCALE="${DOWNSCALE}" \
    "${SCRIPT_DIR}/sbatch_locked_v2_retrain_explicit_split_array.slurm")"
  WRIVA_MID="$(sbatch --parsable --dependency=afterok:${WRIVA_RID} \
    --export=PACK100="${PACK}",PACK75="${PACK75}",NERF_SUB="${NERF_TAG}",SPLAT_SUB="${SPLAT_TAG}",METRIC_SUFFIX="${MATRIX_LABEL}",INCLUDE_NERFACTO=1 \
    "${SCRIPT_DIR}/sbatch_locked_v2_metrics_explicit_split.slurm")"
  echo "WRIVA rows 1–2: retrain=${WRIVA_RID} metrics=${WRIVA_MID}"
fi

# FSGR on 75% train-incl pack
FSGR_PID="$(sbatch --parsable \
  --export=NERF_PACK="${PACK75}" \
  "${FSGR_DIR}/sbatch_fsgr_precompute.slurm")"
FSGR_TID="$(sbatch --parsable --dependency=afterok:${FSGR_PID} \
  --export=NERF_PACK="${PACK75}" \
  "${FSGR_DIR}/sbatch_fsgr_locked_v2.slurm")"
FSGR_MID="$(sbatch --parsable --dependency=afterok:${FSGR_TID} \
  --export=NERF_PACK="${PACK75}",LABEL="fsgr_explicit_${MATRIX_LABEL}",METRICS_PACK="${PACK}" \
  "${FSGR_DIR}/sbatch_fsgr_metrics.slurm")"
echo "FSGR: precompute=${FSGR_PID} train=${FSGR_TID} metrics=${FSGR_MID}"

# COLMAP — intentional leak: include eval images in SfM
COLMAP_SFM="$(sbatch --parsable \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}",FORCE_FRESH=1,SKIP_TRAIN_IF_SPARSE=0,INCLUDE_EVAL_IN_SFM=1,REQUIRE_QC_PASS=0 \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_sfm.slurm")"
COLMAP_TRAIN="$(sbatch --parsable --dependency=afterok:${COLMAP_SFM} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_train.slurm")"
COLMAP_MET="$(sbatch --parsable --dependency=afterok:${COLMAP_TRAIN} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_colmap_locked_v2_metrics.slurm")"
echo "COLMAP: sfm=${COLMAP_SFM} train=${COLMAP_TRAIN} metrics=${COLMAP_MET}"

# VGGT
VGGT_INF="$(sbatch --parsable \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=0 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_NERF="$(sbatch --parsable --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=1 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_SPLAT="$(sbatch --parsable --dependency=afterok:${VGGT_INF} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  --array=2 "${SCRIPT_DIR}/sbatch_vggt_locked_v2.slurm")"
VGGT_MET="$(sbatch --parsable --dependency=afterok:${VGGT_NERF}:${VGGT_SPLAT} \
  --export=PACK="${PACK}",LABEL="${MATRIX_LABEL}" \
  "${SCRIPT_DIR}/sbatch_vggt_locked_v2_metrics.slurm")"
echo "VGGT: inference=${VGGT_INF} nerf=${VGGT_NERF} splat=${VGGT_SPLAT} metrics=${VGGT_MET}"

# DreamSim after metrics (WRIVA metrics if present, else COLMAP+VGGT+FSGR)
DS_DEPS=("${COLMAP_MET}" "${VGGT_MET}" "${FSGR_MID}")
if [[ -n "${WRIVA_MID}" ]]; then
  DS_DEPS+=("${WRIVA_MID}")
fi
DS_DEP_STR="$(IFS=:; echo "${DS_DEPS[*]}")"
DS_JID="$(sbatch --parsable --dependency=afterok:${DS_DEP_STR} \
  --export=PACK100="${PACK}",MET_DIR="${PACK}/metrics_eval_locked_v2_explicit_split",MATRIX_LABEL="${MATRIX_LABEL}",DREAMSIM_TYPE="${DREAMSIM_TYPE}" \
  "${SCRIPT_DIR}/sbatch_dreamsim_7row.slurm")"
echo "DreamSim (${DREAMSIM_TYPE}): ${DS_JID}"

cat <<EOF

Submitted train-includes-test matrix from ${REPO_ROOT}.
PACK=${PACK}
MATRIX_LABEL=${MATRIX_LABEL}

After jobs complete:
  python wriva_work/scripts/aggregate_split_deltas.py
EOF
