#!/usr/bin/env bash
# Slurm array worker and dependent label collector.
set -euo pipefail
if [[ -z "${AL_STAGE_DIR:-}" ]]; then
  echo "FAIL: AL_STAGE_DIR must name the campaign stage directory" >&2
  exit 2
fi
if [[ "${MATSIM_CONTAINER:-0}" == 1 ]]; then unset MATSIM_PY; fi
source "${AL_STAGE_DIR}/_common.sh"
require_engine_pin
HELPER="${AL_STAGE_DIR}/active_learning_fanout.py"

if [[ "${AL_COLLECT:-0}" == 1 ]]; then
  "${MATSIM_PY}" "${HELPER}" collect "${AL_FANOUT_DIR}"
  HPO_STAGE_DIR="${AL_STAGE_DIR}" "${AL_STAGE_DIR}/hpo.sh"
  exit 0
fi

source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
: "${SLURM_ARRAY_TASK_ID:?must run as a Slurm array task}"
ENTRY="$("${MATSIM_PY}" "${HELPER}" entry "${AL_FANOUT_DIR}" "${SLURM_ARRAY_TASK_ID}")"
CONFIG="$(printf '%s' "${ENTRY}" | "${MATSIM_PY}" -c 'import json,sys; print(json.load(sys.stdin)["config"])')"
RUN_NAME="$(printf '%s' "${ENTRY}" | "${MATSIM_PY}" -c 'import json,sys; print(json.load(sys.stdin)["run_name"])')"
STATUS_DIR="${AL_FANOUT_DIR}/status"
mkdir -p "${STATUS_DIR}" "${OUTPUT_DIR}/logs"
rm -f "${STATUS_DIR}/${RUN_NAME}.complete"
matsim_agents active-learning run "${CONFIG}" --log-level "${LOG_LEVEL:-INFO}" \
  2>&1 | tee "${OUTPUT_DIR}/logs/${RUN_NAME}.log"
touch "${STATUS_DIR}/${RUN_NAME}.complete"