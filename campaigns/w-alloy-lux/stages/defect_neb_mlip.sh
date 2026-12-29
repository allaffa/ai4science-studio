#!/usr/bin/env bash
# Stage defect_neb_mlip (stage 7b): MLIP (HydraGNN branch-7) NEB for catalog transitions with the engine `neb mlip`: vacancy,
# divacancy, solute-vacancy exchange (every solute incl. Re/Os), He/H-vacancy hops, dumbbell rotations. Dry run (builds and validates every
# transition) by default; DISPATCH=1 runs the NEBs (GPU, approval, weights). Exit 3: catalog missing.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_engine_pin
require_qualified_model
# Guard (exit 6): the engine at the checkout must provide the subcommand (added by engine PR #128, present at the pin).
need() { matsim_agents "$@" --help >/dev/null 2>&1 || { echo "BLOCKED: 'matsim-agents $*' is not in this engine checkout; use an engine checkout containing engine PR #128 (the campaign pin)"; exit 6; }; }
need neb mlip
CAT="${OUTPUT_DIR}/catalog"
[[ -f "${CAT}/manifest.json" ]] || { echo "FAIL: ${CAT}/manifest.json missing; run defect_catalog first"; exit 3; }
mkdir -p "${OUTPUT_DIR}/logs"
export MATSIM_HYDRAGNN_LOGDIR="${MATSIM_HYDRAGNN_LOGDIR:-/unset-for-plan}"
CFG="${OUTPUT_DIR}/neb-mlip-config.yaml"
"${MATSIM_PY}" -I "${STAGE_DIR}/render_defect_configs.py" neb "${CAT}" "${STAGE_DIR}/../config/defect-neb-mlip-lux.yaml" "${CFG}"
use_campaign_model --pattern random_signs "${CFG}" mlip W Ta Cr V Hf Mo Re Os   # Cr: seeded DLM (owner, 2026-12-06)
if [[ "${DISPATCH:-0}" == 1 ]]; then
  : "${MATSIM_HYDRAGNN_CHECKPOINT:?set MATSIM_HYDRAGNN_CHECKPOINT}"
  # --resume: after an interruption, transitions finished with the same model are kept (engine #178).
  resume=(); [[ -d "${OUTPUT_DIR}/neb-mlip" ]] && resume=(--resume)
  matsim_agents neb mlip "${CFG}" --dispatch --out "${OUTPUT_DIR}/neb-mlip" "${resume[@]}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-mlip-run.log"
  # A path with an interior image below both endpoints found a deeper state between them (r8 12-29: H in a divacancy,
  # 0.6-0.75 eV below the catalog site). Its barrier is invalid: the path moves to neb-mlip-invalid/ and kmc runs on the rest.
  # NEB_STRICT_ENDPOINTS=1 restores the old behaviour (the stage fails).
  if ! "${MATSIM_PY}" -I "${STAGE_DIR}/check_neb_endpoints.py" "${OUTPUT_DIR}/neb-mlip" "${NEB_ENDPOINT_TOL_EV:-0.05}" | tee "${OUTPUT_DIR}/logs/neb-endpoint-check.log"; then
    [[ "${NEB_STRICT_ENDPOINTS:-0}" == 1 ]] && exit 1
    mkdir -p "${OUTPUT_DIR}/neb-mlip-invalid"
    for t in $(sed -n 's/^  \([^:]*\): interior.*/\1/p' "${OUTPUT_DIR}/logs/neb-endpoint-check.log"); do
      mv "${OUTPUT_DIR}/neb-mlip/${t}" "${OUTPUT_DIR}/neb-mlip-invalid/${t}"
      echo "excluded ${t}: interior image below both endpoints (see logs/neb-endpoint-check.log)"
    done
    "${MATSIM_PY}" -I "${STAGE_DIR}/check_neb_endpoints.py" "${OUTPUT_DIR}/neb-mlip" "${NEB_ENDPOINT_TOL_EV:-0.05}" || exit 1
  fi
else
  matsim_agents neb mlip "${CFG}" 2>&1 | tee "${OUTPUT_DIR}/logs/neb-mlip-plan.log"
fi
