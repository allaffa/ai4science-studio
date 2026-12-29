#!/bin/bash
#SBATCH -A lrn130
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J walloy-sia-diffusion
#SBATCH -o /lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/walloy-20261218-r8/sia-diffusion/%x-%j.out
# Self-interstitial diffusion of W, Ta, Mo, V, Cr with the qualified model (sia_diffusion.py, owner 12-29: option A, scientifically sound).
# One GPU per element and seed: 5 elements x 2 seeds = 10 runs on 8 GPUs, so the last two start when a GPU frees.
# TEST=1: one short run per element at 2400 K to check the chain before the production runs.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
X=$R/sia-diffusion
M=$R/m3-final-20261224/models/model-final-r6-s5
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
export XALT_EXECUTABLE_TRACKING=no OMP_NUM_THREADS=8
export HYDRAGNN_DIR=$D/HydraGNN-smooth-vvnorm HYDRAGNN_FT_REPO=$D/HydraGNN_GFM_FineTuning4Materials
export PYTHONPATH=$D/matsim-agents/src:$HYDRAGNN_DIR
P=$D/matsim-agents/.venv/bin/python
# The model's own 0 K lattice constants (host_properties equilibrium, 12-28).
declare -A A0
for el in W Ta Mo V Cr; do A0[$el]=$("$P" -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "$R/host/$el/equilibrium.json"); done
if [[ "${TEST:-0}" == 1 ]]; then
  g=0
  for el in W Ta Mo V Cr; do
    HIP_VISIBLE_DEVICES=$g "$P" "$X/sia_diffusion.py" "$el" "$X/test/$el" --logdir "$M" --a0 "${A0[$el]}" \
      --temperatures 2400 --steps 5000 --npt-steps 5000 --seeds 1 > "$X/test-$el.log" 2>&1 &
    g=$((g + 1))
  done
  wait
  grep -h -E "^$(echo W Ta Mo V Cr | tr ' ' '|')" "$X"/test-*.log
  exit 0
fi
# Highest temperature per element stays below its melting point (W 3,695 K, Ta 3,290 K, Mo 2,896 K, Cr 2,180 K, V 2,183 K).
# In the 12-29 test the model's V was liquid-like at 2,400 K (lattice +3.6 %, atom D 8e-9 m2/s), so V and Cr stop at 1,800 K.
declare -A TS=([W]="1200 1600 2000 2400" [Ta]="1200 1600 2000 2400" [Mo]="1200 1500 1800 2100" [V]="1000 1300 1550 1800" [Cr]="1000 1300 1550 1800")
run() {  # element seed gpu
  HIP_VISIBLE_DEVICES=$3 "$P" "$X/sia_diffusion.py" "$1" "$X/$1/seed$2" --logdir "$M" --a0 "${A0[$1]}" \
    --temperatures ${TS[$1]} --steps "${STEPS:-150000}" --seeds "$2" > "$X/$1-seed$2.log" 2>&1
}
g=0
for el in W Ta Mo V Cr; do for s in 1 2; do run "$el" "$s" $((g % 8)) & g=$((g + 1)); done; done
wait
grep -h -E 'D_SIA|Ea =' "$X"/*-seed*.log
