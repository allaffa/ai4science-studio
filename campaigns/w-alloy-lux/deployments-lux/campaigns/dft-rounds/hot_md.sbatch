#!/bin/bash
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -J hot-md
# Zero-pressure MD of every seed, one process per GPU. BUILDER: full path of build_hot.py or al_hot.py.
set -euo pipefail
: "${BUILDER:?}" "${HOT_WORK:?}" "${MATSIM_PY:?}" "${MATSIM_AGENTS_REPO:?}" "${HYDRAGNN_DIR:?}" "${HYDRAGNN_FT_REPO:?}"
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
export XALT_EXECUTABLE_TRACKING=no OMP_NUM_THREADS=4 PYTHONPATH="$MATSIM_AGENTS_REPO/src:$HYDRAGNN_DIR"
pids=()
for g in 0 1 2 3 4 5 6 7; do
  HIP_VISIBLE_DEVICES=$g "$MATSIM_PY" "$BUILDER" md "$g" 8 > "$HOT_WORK/md-$g.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
