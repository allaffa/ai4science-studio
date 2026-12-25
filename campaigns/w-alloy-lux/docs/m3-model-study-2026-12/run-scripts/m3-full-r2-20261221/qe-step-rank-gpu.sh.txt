#!/bin/bash
# Same interface as deployments/lux/launchers/_qe-step-lux.sh, but every rank gets its own GPU of the slot.
# That launcher shows all of the slot's GPUs to every rank, and this pw.x build then puts all ranks on the first one.
set -euo pipefail
WORK_DIR=$1 PW_BIN=$2 INPUT=$3 NNODES=$4 RANKS_PER_NODE=$5 THREADS=$6
: "${MATSIM_DEVICE_MASK:?}" "${MATSIM_NODE_DEVICES:?}" "${REPO:=$PROJECT_ROOT}"
export REPO
source "$REPO/deployments/lux/launchers/_lux-qe-env.sh"
export OMP_NUM_THREADS=$THREADS
cd "$WORK_DIR"
IFS=, read -r -a gpus <<< "$MATSIM_DEVICE_MASK"
(( ${#gpus[@]} == RANKS_PER_NODE )) || { echo "need one GPU per rank" >&2; exit 2; }
node=()
[[ -n "${MATSIM_ASSIGNED_NODES:-}" ]] && node=(--nodelist "$MATSIM_ASSIGNED_NODES")
echo "[qe-step] $(date) host=$(hostname) one GPU per rank: $MATSIM_DEVICE_MASK"
srun --overlap "${node[@]}" -N "$NNODES" -n $(( NNODES * RANKS_PER_NODE )) -c "$THREADS" \
  --gpus-per-node="$MATSIM_NODE_DEVICES" --gpu-bind=none \
  bash -c 'IFS=, read -r -a g <<< "$MATSIM_DEVICE_MASK"; unset HIP_VISIBLE_DEVICES
           export ROCR_VISIBLE_DEVICES=${g[$SLURM_LOCALID]}; exec "$@"' _ \
  "$PW_BIN" -in "$INPUT" ${QE_NPOOL:+-nk "$QE_NPOOL"}
