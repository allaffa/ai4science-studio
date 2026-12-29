#!/bin/bash
#SBATCH -A lrn130
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH -J walloy-sia-rig-tihf
#SBATCH -o /lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/walloy-20261218-r8/sia-diffusion/rigorous/%x-%j.out
# Rigorous SIA diffusion in bcc Ti and Hf (owner 12-29), only where bcc is the stable phase:
# Ti bcc 1,155-1,941 K (melts), Hf bcc 2,016-2,506 K. Every run must stay bcc (bcc_fraction check), else it is rejected.
# Start lattice: the model's bcc E(V) minimum (Ti 3.257 A, Hf 3.536 A); each temperature then gets its zero-pressure value.
# GPUs 0-3: Ti seeds 1-3 and a fourth Ti seed; GPUs 4-7: Hf seeds 1-3 and a fourth Hf seed (one seed per GPU, all temperatures).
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
S=$X/sia_diffusion_rigorous.py
mkdir -p "$O"
declare -A A0=([Ti]=3.2565 [Hf]=3.5356)
declare -A TS=([Ti]="1250 1400 1550 1700 1850" [Hf]="2075 2175 2275 2375 2450")
g=0
for el in Ti Hf; do
  for s in 1 2 3 4; do
    # One seed per process, so the four seeds of an element run in parallel; each writes its own JSON.
    HIP_VISIBLE_DEVICES=$g "$P" "$S" "$el" "$O/$el/seed$s" --logdir "$M" --a0 "${A0[$el]}" --temperatures ${TS[$el]} \
      --ps "${PS:-500}" --seeds "$s" > "$O/$el-seed$s.log" 2>&1 &
    g=$((g + 1))
  done
done
wait
for el in Ti Hf; do "$P" "$S" combine "$O/$el/sia-rigorous.json" "$O/$el"/seed*/sia-rigorous.json > "$O/$el-combined.log" 2>&1; done
grep -hE 'bcc order' "$O"/Ti-seed*.log "$O"/Hf-seed*.log | head; grep -hE 'Ea =' "$O"/Ti-combined.log "$O"/Hf-combined.log
