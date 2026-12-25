#!/bin/bash
# Fine-tune the refitted model on a corpus export, one seed per GPU: train_refit.sh <data dir> <init dir> <out dir> [seed ...]
# Prints the plan; SUBMIT=1 submits. Settings of the 2026-12-24 study (docs/M3_MODEL_STUDY_2026-12.md): batch 2, rate 3e-5,
# 150 epochs, 5 % warm-up. FT_INIT is the untouched foundation model, SCALES the model whose loss scales are reused.
set -euo pipefail
DATA=$(readlink -f "$1"); INIT=$(readlink -f "$2"); OUT=$(readlink -m "$3"); shift 3
: "${MATSIM_AGENTS_REPO:?}" "${MATSIM_PY:?}" "${HYDRAGNN_DIR:?}" "${HYDRAGNN_FT_REPO:?}" "${FT_INIT:?}" "${SCALES:?}" "${ACCOUNT:?}"
WALLOY_STAGE_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")/../../../stages" && pwd -P)"
[[ -s $DATA/train.extxyz && -s $DATA/validation.extxyz && -s $INIT/config.json ]]
export WALLOY_STAGE_DIR MATSIM_AGENTS_REPO MATSIM_PY HYDRAGNN_DIR HYDRAGNN_FT_REPO FT_INIT PROJECT_ROOT="$MATSIM_AGENTS_REPO"
export WALLOY_RECIPE_METADATA="$SCALES" XALT_EXECUTABLE_TRACKING=no FT_DATA="$DATA" FT_OUT="$OUT/models" FT_VARIANT_ENV_DIR="$OUT/variant-env" FT_VARIANTS=""
export FT_SKIP_EVAL=1 FT_MAGNETIC_ELEMENTS=Cr FT_READOUT=node_sum WALLOY_HPO=1
for s in "${@:-3}"; do FT_VARIANTS+="refit-s$s:1.0:2 "; done
cmd=(sbatch --parsable -A "$ACCOUNT" -p batch -N 1 --gpus-per-node=8 --exclusive -t "${LIMIT:-12:00:00}" -J m3-refit
  -o "$OUT/logs/%x-%j.out" -e "$OUT/logs/%x-%j.err" "$WALLOY_STAGE_DIR/monitor_finetune.sh")
if [[ ${SUBMIT:-0} != 1 ]]; then echo "variants: $FT_VARIANTS"; printf ' %q' "${cmd[@]}"; echo; exit 0; fi
mkdir -p "$OUT/logs" "$FT_OUT" "$FT_VARIANT_ENV_DIR"
for s in "${@:-3}"; do
  # init and MAX_NEIGHBOURS are variables of the engine's job script.
  printf '%s\n' "export FT_DATA=$DATA" "export FT_SEED=$s" "export FT_BATCH=2" "export FT_LR=3e-5" "export FT_WARMUP_FRAC=0.05" "export FT_EPOCHS=150" \
    "export FT_EARLY_STOPPING_PATIENCE=40" "export FT_PLATEAU_PATIENCE=12" "export FT_ENERGY_WEIGHT=1" "export FT_FORCE_WEIGHT=1" \
    "init=$INIT" "MAX_NEIGHBOURS=200" > "$FT_VARIANT_ENV_DIR/refit-s$s.env"
done
"${cmd[@]}"
