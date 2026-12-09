#!/usr/bin/env bash
set -euo pipefail
: "${HPO_STAGE_DIR:?set HPO_STAGE_DIR to the campaign stage directory}"
if [[ "${MATSIM_CONTAINER:-0}" == 1 ]]; then unset MATSIM_PY; fi
source "${HPO_STAGE_DIR}/_common.sh"
require_engine_pin
source "${PROJECT_ROOT}/deployments/common/hydragnn-env.sh"
hydragnn_export_pythonpath
export HPO_GFM_LOGDIR HPO_STAGE_DIR OUTPUT_DIR HPO_DATA_DIR HPO_REFERENCE_MANIFEST
CONTROLLER="${HPO_STAGE_DIR}/hpo_controller.py"
ROOT="${OUTPUT_DIR}/hpo"
CAMPAIGN="${HPO_STAGE_DIR}/../campaign.yaml"

case "${HPO_MODE:?set HPO_MODE=agent|reduce}" in
  agent)
    : "${SLURM_ARRAY_TASK_ID:?must run as HPO agent array task}"
    exec "${MATSIM_PY}" "${CONTROLLER}" agent --root "${ROOT}" --campaign "${CAMPAIGN}" \
      --data "${HPO_DATA_DIR}" --references "${HPO_REFERENCE_MANIFEST}" --agent-index "${SLURM_ARRAY_TASK_ID}"
    ;;
  reduce)
    exec "${MATSIM_PY}" "${CONTROLLER}" reduce --root "${ROOT}" --campaign "${CAMPAIGN}"
    ;;
  *) echo "FAIL: invalid HPO_MODE=${HPO_MODE}" >&2; exit 2 ;;
esac