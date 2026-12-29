#!/bin/bash
#SBATCH -A lrn130
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -o /lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/walloy-20261218-r8/chain/logs/%x-%j.out
# One r8 campaign stage with the qualified model: sbatch -J walloy-chain-<stage> stage.sbatch <stage> [VAR=value ...].
# Owner 12-29: all approvals given; chain.sh submits the stages in dependency order.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
STUDIO=$D/walloy-run-20261218-200
STAGE=${1:?stage}; shift
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
cd "$STUDIO" || exit 1
export XALT_EXECUTABLE_TRACKING=no OMP_NUM_THREADS=16 OUTPUT_DIR=$R
export MATSIM_AGENTS_REPO=$D/matsim-agents MATSIM_PY=$D/matsim-agents/.venv/bin/python
export HYDRAGNN_FT_REPO=$D/HydraGNN_GFM_FineTuning4Materials
export PYTHONPATH=$STUDIO/tools:$MATSIM_AGENTS_REPO/src:$D/HydraGNN-smooth-vvnorm
for kv in "$@"; do export "${kv?}"; done
echo "[chain] $(date '+%F %T') stage $STAGE job ${SLURM_JOB_ID:-local} args: $*"
bash "campaigns/w-alloy-lux/stages/$STAGE.sh"; rc=$?
echo "[chain] $(date '+%F %T') stage $STAGE rc=$rc"
mkdir -p "$R/chain/status"
echo "$rc $(date '+%F %T') ${SLURM_JOB_ID:-local}" > "$R/chain/status/$STAGE"
exit $rc
