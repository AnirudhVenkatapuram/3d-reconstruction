#!/usr/bin/env bash
# Paper 2: FSGR component ablations + optional HP sweeps.
#
# Protocols:
#   train_incl  = scene reconstruction (test/val also in train) — primary for Neil's claim
#   nested_100  = true-holdout dense (optional; PROTOCOL=holdout)
#   interleaved = topology missing-view ablation (NOT "90% capture"; keep holdout)
#
# Ablations (same WRIVA poses):
#   A0 splatfacto baseline (metrics already exist — skipped unless FORCE_A0=1)
#   A1 saliency-weighted L1 only
#   A2 densify-saliency only
#   A3 perceptual only
#   A4 full FSGR
#
#   cd jhapl-nerf && PROTOCOL=train_incl bash fsgr/scripts/submit_fsgr_paper2.sh
#   PROTOCOL=train_incl RUN_SWEEPS=1 RUN_INTERLEAVED=0 bash fsgr/scripts/submit_fsgr_paper2.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
: "${USER:=$(whoami)}"
export NERF_ROOT="${NERF_ROOT:-${REPO_ROOT}}"

EXPORTS="${EXPORTS:-/scratch/${USER}/wriva/wriva_work_exports}"
PROTOCOL="${PROTOCOL:-train_incl}"  # train_incl | holdout
SLURM_ACCOUNT="${SLURM_ACCOUNT:-spinquest_standard}"
SLURM_PARTITION="${SLURM_PARTITION:-gpu}"
SBATCH_GPU=( -A "${SLURM_ACCOUNT}" -p "${SLURM_PARTITION}" --constraint=a6000 )
DREAMSIM_TYPE="${DREAMSIM_TYPE:-open_clip_vitb32}"
RUN_SWEEPS="${RUN_SWEEPS:-0}"
FORCE_A0="${FORCE_A0:-0}"

if [[ "${PROTOCOL}" == "train_incl" ]]; then
  PACK_DENSE="${PACK_DENSE:-${EXPORTS}/t02_v01_s00_input_nested_100_train_incl}"
  DENSE_PROTO="${DENSE_PROTO:-train_incl}"
  TAG_PREFIX="${TAG_PREFIX:-fsgr_p2_tit}"
  RUN_DENSE="${RUN_DENSE:-1}"
  RUN_INTERLEAVED="${RUN_INTERLEAVED:-0}"
else
  PACK_DENSE="${PACK_DENSE:-${EXPORTS}/t02_v01_s00_input_nested_100}"
  DENSE_PROTO="${DENSE_PROTO:-nested_100}"
  TAG_PREFIX="${TAG_PREFIX:-fsgr_p2}"
  RUN_DENSE="${RUN_DENSE:-1}"
  RUN_INTERLEAVED="${RUN_INTERLEAVED:-1}"
fi
PACK_INT="${PACK_INT:-${EXPORTS}/t02_v01_s00_input_locked_v2_100_interleaved}"

PRECOMPUTE="${SCRIPT_DIR}/sbatch_fsgr_precompute.slurm"
TRAIN="${SCRIPT_DIR}/sbatch_fsgr_locked_v2.slurm"
METRICS="${SCRIPT_DIR}/sbatch_fsgr_metrics.slurm"
DREAMSIM="${REPO_ROOT}/wriva_work/scripts/sbatch_dreamsim_7row.slurm"

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch not found — run on Rivanna login." >&2
  exit 1
fi

mkdir -p "${REPO_ROOT}/slurm_logs"
cd "${REPO_ROOT}"

# name|OUTPUT_TAG_SUFFIX|ALPHA|BETA|DENS|SAL_L1|WEIGHTED|PERCEPTUAL
ABLATIONS=(
  "A1_sal_l1|A1_sal_l1|1.0|0.0|0.0|1.0|True|False"
  "A2_densify|A2_densify|1.0|0.0|2.0|0.0|False|False"
  "A3_perceptual|A3_perceptual|1.0|0.1|0.0|0.0|False|True"
  "A4_full|A4_full|1.0|0.1|2.0|1.0|True|True"
)

# Shared precompute job id per pack (set by ensure_fsgr_cache).
declare -A FSGR_PRE_JOB=()

ensure_fsgr_cache() {
  local PACK="$1" PROTO="$2"
  local CACHE="${PACK}/fsgr_cache"
  local CACHE_N
  CACHE_N="$(ls -1 "${CACHE}"/*.npz 2>/dev/null | wc -l || true)"
  if [[ "${SKIP_PRECOMPUTE:-0}" == "1" ]] || { [[ -d "${CACHE}" ]] && [[ "${CACHE_N}" -ge 10 ]]; }; then
    echo "  cache OK ${CACHE} (${CACHE_N} npz); skip precompute"
    FSGR_PRE_JOB["${PACK}"]=""
    return 0
  fi
  if [[ -n "${FSGR_PRE_JOB[${PACK}]:-}" ]]; then
    return 0
  fi
  local PID
  PID="$(sbatch --parsable "${SBATCH_GPU[@]}" \
    --export=ALL,NERF_ROOT="${NERF_ROOT}",NERF_PACK="${PACK}",CACHE_DIR="${CACHE}" \
    "${PRECOMPUTE}")"
  FSGR_PRE_JOB["${PACK}"]="${PID}"
  echo "  precompute ${PROTO}: ${PID} (cache had ${CACHE_N} npz; shared for pack)"
}

submit_fsgr_variant() {
  local PACK="$1" PROTO="$2" NAME="$3" OUT_SUFFIX="$4"
  local ALPHA="$5" BETA="$6" DENS="$7" SAL_L1="$8" WEIGHTED="$9" PERCEPTUAL="${10}"
  local OUT_TAG="${TAG_PREFIX}_${OUT_SUFFIX}"
  local LABEL="fsgr_${PROTO}_${NAME}"
  local CACHE="${PACK}/fsgr_cache"

  local PRE_DEP=""
  local PID="${FSGR_PRE_JOB[${PACK}]:-}"
  if [[ -n "${PID}" ]]; then
    PRE_DEP="--dependency=afterok:${PID}"
  fi

  local TID MID DS
  # shellcheck disable=SC2086
  TID="$(sbatch --parsable "${SBATCH_GPU[@]}" ${PRE_DEP} \
    --export=ALL,NERF_ROOT="${NERF_ROOT}",NERF_PACK="${PACK}",CACHE_DIR="${CACHE}",OUTPUT_TAG="${OUT_TAG}",ALPHA="${ALPHA}",BETA="${BETA}",DENS_LAMBDA="${DENS}",SAL_L1_LAMBDA="${SAL_L1}",SALIENCY_WEIGHTED_L1="${WEIGHTED}",ENABLE_PERCEPTUAL="${PERCEPTUAL}" \
    "${TRAIN}")"
  MID="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${TID} \
    --export=ALL,NERF_ROOT="${NERF_ROOT}",NERF_PACK="${PACK}",PACK="${PACK}",LABEL="${LABEL}",OUTPUT_TAG="${OUT_TAG}",WRIVA_SCRIPTS="${REPO_ROOT}/wriva_work/scripts" \
    "${METRICS}")"
  DS="$(sbatch --parsable "${SBATCH_GPU[@]}" --dependency=afterok:${MID} \
    --export=ALL,NERF_ROOT="${NERF_ROOT}",PACK100="${PACK}",MET_DIR="${PACK}/metrics_eval_locked_v2_explicit_split",MATRIX_LABEL="${LABEL}",DREAMSIM_TYPE="${DREAMSIM_TYPE}" \
    "${DREAMSIM}")"
  echo "  ${NAME} ${PROTO}: train=${TID} metrics=${MID} dreamsim=${DS}"
}

run_protocol() {
  local PACK="$1" PROTO="$2"
  echo "=== Protocol ${PROTO} PACK=${PACK} ==="
  ensure_fsgr_cache "${PACK}" "${PROTO}"
  local row
  for row in "${ABLATIONS[@]}"; do
    IFS='|' read -r NAME OUT_SUFFIX ALPHA BETA DENS SAL_L1 WEIGHTED PERCEPTUAL <<<"${row}"
    submit_fsgr_variant "${PACK}" "${PROTO}" "${NAME}" "${OUT_SUFFIX}" \
      "${ALPHA}" "${BETA}" "${DENS}" "${SAL_L1}" "${WEIGHTED}" "${PERCEPTUAL}"
  done
}

if [[ "${RUN_DENSE}" == "1" && "${SWEEPS_ONLY:-0}" != "1" ]]; then
  run_protocol "${PACK_DENSE}" "${DENSE_PROTO}"
fi
if [[ "${RUN_INTERLEAVED}" == "1" ]]; then
  run_protocol "${PACK_INT}" "interleaved"
fi

if [[ "${RUN_SWEEPS}" == "1" ]]; then
  echo "=== HP sweeps on ${DENSE_PROTO} ==="
  ensure_fsgr_cache "${PACK_DENSE}" "${DENSE_PROTO}"
  declare -a SWEEPS=(
    "sweep_beta_0.05|sweep_beta_0.05|1.0|0.05|2.0|1.0|True|True"
    "sweep_beta_0.2|sweep_beta_0.2|1.0|0.2|2.0|1.0|True|True"
    "sweep_dens_1|sweep_dens_1|1.0|0.1|1.0|1.0|True|True"
    "sweep_dens_4|sweep_dens_4|1.0|0.1|4.0|1.0|True|True"
    "sweep_sal_0.5|sweep_sal_0.5|1.0|0.1|2.0|0.5|True|True"
    "sweep_sal_2|sweep_sal_2|1.0|0.1|2.0|2.0|True|True"
  )
  for row in "${SWEEPS[@]}"; do
    IFS='|' read -r NAME OUT_SUFFIX ALPHA BETA DENS SAL_L1 WEIGHTED PERCEPTUAL <<<"${row}"
    submit_fsgr_variant "${PACK_DENSE}" "${DENSE_PROTO}" "${NAME}" "${OUT_SUFFIX}" \
      "${ALPHA}" "${BETA}" "${DENS}" "${SAL_L1}" "${WEIGHTED}" "${PERCEPTUAL}"
  done
fi

cat <<EOF

Submitted Paper 2 FSGR jobs from ${REPO_ROOT}.
  PROTOCOL=${PROTOCOL}
  PACK_DENSE=${PACK_DENSE} (${DENSE_PROTO})
  PACK_INT=${PACK_INT}
  RUN_DENSE=${RUN_DENSE} RUN_INTERLEAVED=${RUN_INTERLEAVED} RUN_SWEEPS=${RUN_SWEEPS}
  SLURM -A ${SLURM_ACCOUNT} -p ${SLURM_PARTITION}
  A0 (plain Splatfacto): reuse existing metrics on this pack

After completion:
  python wriva_work/scripts/aggregate_fsgr_paper2.py
EOF
