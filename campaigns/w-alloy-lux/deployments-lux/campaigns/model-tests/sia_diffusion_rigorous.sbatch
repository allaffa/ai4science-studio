#!/bin/bash
#SBATCH -A lrn130
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH -J walloy-sia-rigorous
#SBATCH -o /lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/walloy-20261218-r8/sia-diffusion/rigorous/%x-%j.out
# Rigorous SIA diffusion (owner 12-29): 1D glide, rotation rate and 3D D separately; 6^3 cell; 3 seeds; 500 ps per run.
# GPUs: W, Ta, Mo, V, Cr one each; GPU 5-7: finite-size check of W at 1600 K with 4^3, 6^3 and 8^3 cells.
# Reruns resume: finished temperature/seed pairs are kept in each sia-rigorous.json.
# TEST=1: 20 ps at one temperature per element, to check the tracking on real MD.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
X=$R/sia-diffusion
O=$X/rigorous
M=$R/m3-final-20261224/models/model-final-r6-s5
source /sw/lux/init/profile
module reset
module load rocm/7.14.0 gcc/14.4.0 mpich/5.0.1 miniforge3/26.3.2-3
export XALT_EXECUTABLE_TRACKING=no OMP_NUM_THREADS=8
export HYDRAGNN_DIR=$D/HydraGNN-smooth-vvnorm HYDRAGNN_FT_REPO=$D/HydraGNN_GFM_FineTuning4Materials
export PYTHONPATH=$D/matsim-agents/src:$HYDRAGNN_DIR
P=$D/matsim-agents/.venv/bin/python
mkdir -p "$O"
declare -A A0
for el in W Ta Mo V Cr; do A0[$el]=$("$P" -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "$R/host/$el/equilibrium.json"); done
# Below each melting point; six temperatures so the Arrhenius fits are constrained (V and Cr melt near 2,180 K).
declare -A TS=([W]="800 1100 1400 1700 2000 2400" [Ta]="800 1100 1400 1700 2000 2400" [Mo]="700 950 1200 1450 1700 2000"
               [V]="600 800 1000 1200 1400 1700" [Cr]="600 800 1000 1200 1400 1700")
S=$X/sia_diffusion_rigorous.py
if [[ "${TEST:-0}" == 1 ]]; then
  g=0
  for el in W Ta Mo V Cr; do
    HIP_VISIBLE_DEVICES=$g "$P" "$S" "$el" "$O/test/$el" --logdir "$M" --a0 "${A0[$el]}" --temperatures 1400 --ps 20 --seeds 1 \
      > "$O/test-$el.log" 2>&1 &
    g=$((g + 1))
  done
  wait; grep -hE "^(W|Ta|Mo|V|Cr) 1400K" "$O"/test-*.log; exit 0
fi
g=0
for el in W Ta Mo V Cr; do
  HIP_VISIBLE_DEVICES=$g "$P" "$S" "$el" "$O/$el" --logdir "$M" --a0 "${A0[$el]}" --temperatures ${TS[$el]} \
    --ps "${PS:-500}" --seeds 1 2 3 > "$O/$el.log" 2>&1 &
  g=$((g + 1))
done
for rep in 4 6 8; do
  HIP_VISIBLE_DEVICES=$g "$P" "$S" W "$O/W-size$rep" --logdir "$M" --a0 "${A0[W]}" --temperatures 1600 --repeat $rep \
    --ps "${PS:-500}" --seeds 1 2 3 > "$O/W-size$rep.log" 2>&1 &
  g=$((g + 1))
done
wait
grep -hE 'Ea =' "$O"/*.log
