#!/usr/bin/env bash
set -euo pipefail
: "${KMC_STAGE_DIR:?set KMC_STAGE_DIR to the campaign KMC stage directory}"
if [[ "${MATSIM_CONTAINER:-0}" == 1 ]]; then unset MATSIM_PY; fi
source "${KMC_STAGE_DIR}/_common.sh"
require_engine_pin
HELPER="${KMC_STAGE_DIR}/kmc_fanout.py"
ROOT="${OUTPUT_DIR}/kmc/replicas"

if [[ "${KMC_REDUCE:-0}" == 1 ]]; then
  "${MATSIM_PY}" "${HELPER}" reduce "${ROOT}"
  exit 0
fi

: "${SLURM_ARRAY_TASK_ID:?must run as a Slurm array task}"
ENTRY="$("${MATSIM_PY}" "${HELPER}" entry "${ROOT}" "${SLURM_ARRAY_TASK_ID}")"
CONFIG="$(printf '%s' "${ENTRY}" | "${MATSIM_PY}" -c 'import json,sys;print(json.load(sys.stdin)["config"])')"
NAME="$(printf '%s' "${ENTRY}" | "${MATSIM_PY}" -c 'import json,sys;print(json.load(sys.stdin)["name"])')"
OUT_DIR="$(printf '%s' "${ENTRY}" | "${MATSIM_PY}" -c 'import json,sys;print(json.load(sys.stdin)["out_dir"])')"
if [[ "${MATSIM_CONTAINER:-0}" == 1 ]]; then
  CONFIG="${ROOT}/configs/$(basename "${CONFIG}")"
fi
mkdir -p "${ROOT}/status" "${OUTPUT_DIR}/logs"
rm -f "${ROOT}/status/${NAME}.complete"
matsim_agents kinetics kmc "${CONFIG}" --out "${OUT_DIR}" 2>&1 | tee "${OUTPUT_DIR}/logs/${NAME}.log"
touch "${ROOT}/status/${NAME}.complete"