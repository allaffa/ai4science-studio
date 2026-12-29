#!/bin/bash
# DFT NEB retest 2 of the H08 vacancy hop (owner 12-29: "can't we fix the multi-communication issue?").
# 12-18 runs (Lux NIC pinning on): ibv_reg_mr EINVAL on ionic_0 after 5-10 iterations. UCX's registration
#   cache is unbounded (UCX_RCACHE_MAX_REGIONS=inf) and an ionic NIC allows max_mr=32767, so it fills up.
# 514033 (pinning off): no registration errors, but it froze at iteration 7. Without pinning, UCX also uses
#   bnxt_re0 (the frontend NIC); the frozen ranks were polling a mix of bnxt_re and ionic queues.
# Fix: keep the site pinning (one NUMA-local ionic NIC per rank, never bnxt_re0) and cap the cache so old
#   registrations are released (8 ranks x 2048 regions stays far under 32767 per NIC).
set -euo pipefail
H=${RUN_ROOT:?set RUN_ROOT to the campaign run folder}/hypotheses/cycle-001/${HYP:-H08}/run/neb/${STATE:-nonmagnetic}
cd "$H"
[[ -d neb ]] && { echo "neb/ exists in $H; move it first" >&2; exit 1; }
set -a; source submit-neb.env; set +a
cmd=$(cat submit-neb.cmd)
X=ALL,SLURM_UCX_PINNING_ENABLE=1,SLURM_UCX_PINNING_VERBOSE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
eval "${cmd/sbatch --parsable/sbatch --parsable --export=$X -J walloy-neb-ucxtest2-${HYP:-H08}}"
