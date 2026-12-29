#!/bin/bash
# DFT NEB retest of one 12-18 vacancy hop (H08, nonmagnetic) with Lux NIC pinning off (owner 12-29, all approvals).
# Every 12-18 r8 NEB on 4 nodes died after 5-10 iterations with UCX ibv_reg_mr errors; Lux enabled NIC pinning 12-17.
# Same submit script, engine, inputs and relaxed endpoints; only SLURM_UCX_PINNING_ENABLE=0 is new. The failed run is kept.
set -euo pipefail
H=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/runs/walloy-20261218-r8/hypotheses/cycle-001/${HYP:-H08}/run/neb/${STATE:-nonmagnetic}
cd "$H"
[[ -d neb && ! -d neb-ucx-failed-20261218 ]] && mv neb neb-ucx-failed-20261218
cmd=$(cat submit-neb.cmd)
# The 12-18 command; the variable is exported to the job and so reaches srun.
export SLURM_UCX_PINNING_ENABLE=0
eval "${cmd/sbatch --parsable/sbatch --parsable --export=ALL,SLURM_UCX_PINNING_ENABLE=0 -J walloy-neb-ucxtest-${HYP:-H08}}"
