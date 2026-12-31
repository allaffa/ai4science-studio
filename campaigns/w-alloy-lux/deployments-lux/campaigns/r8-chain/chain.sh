#!/bin/bash
# r8 campaign chain with the qualified m3 model (owner 12-29: all approvals; work autonomously for a day).
#   chain.sh submit   queue every remaining stage with Slurm dependencies (idempotent: a stage already queued or done is skipped)
#   chain.sh status   one line per stage: queued / running / ok / FAILED rc
# Order (campaign.yaml required_for_next):
#   alloy_sro_mc (rerun: pair-model fix c254984)        independent
#   md_thermal_expansion, cascade_tde                    independent
#   defect_catalog RELAX=1 -> defect_neb_mlip DISPATCH=1 -> kmc
#   cascade_tde -> cascades RUN=1 -> kinetics_sources
#   kmc + kinetics_sources -> cluster_dynamics SOLVE=1 -> material_classification
# afterok: a failed stage holds its dependents (Slurm marks them DependencyNeverSatisfied); watch.sh reports it.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
C=$R/chain
mkdir -p "$C/logs" "$C/status" "$C/jobs"
LATTICE_A=$("$D/matsim-agents/.venv/bin/python" -c 'import json,sys;print(json.load(open(sys.argv[1]))["lattice_parameter_A"])' "$R/host/W/equilibrium.json")

declare -A HOURS=([alloy_sro_mc]=02:00:00 [md_thermal_expansion]=03:00:00 [cascade_tde]=12:00:00 [defect_catalog]=04:00:00
                  [defect_neb_mlip]=12:00:00 [kmc]=01:00:00 [cascades]=24:00:00 [kinetics_sources]=01:00:00
                  [cluster_dynamics]=02:00:00 [material_classification]=01:00:00)
declare -A ARGS=([alloy_sro_mc]="RUN=1" [md_thermal_expansion]="RUN=1 LATTICE_A=$LATTICE_A" [cascade_tde]="RUN=1 LATTICE_A=$LATTICE_A"
                 [defect_catalog]="RELAX=1 LATTICE_A=$LATTICE_A" [defect_neb_mlip]="DISPATCH=1" [kmc]=""
                 [cascades]="RUN=1 LATTICE_A=$LATTICE_A CASCADE_CELLS=16" [kinetics_sources]="HOST_DEFECT_SPECTRUM_ONLY=1" [cluster_dynamics]="SOLVE=1" [material_classification]="RUN_MODE=dispatch")
declare -A AFTER=([alloy_sro_mc]="" [md_thermal_expansion]="" [cascade_tde]="" [defect_catalog]="" [defect_neb_mlip]="defect_catalog"
                  [kmc]="defect_neb_mlip" [cascades]="cascade_tde" [kinetics_sources]="cascades"
                  [cluster_dynamics]="kmc kinetics_sources" [material_classification]="cluster_dynamics alloy_sro_mc")
ORDER=(alloy_sro_mc md_thermal_expansion cascade_tde defect_catalog defect_neb_mlip kmc cascades kinetics_sources cluster_dynamics material_classification)

jobid() { [[ -s $C/jobs/$1 ]] && cat "$C/jobs/$1"; }
alive() { local j; j=$(jobid "$1") && [[ -n $(squeue -h -j "$j" 2>/dev/null) ]]; }
done_ok() { [[ -s $C/status/$1 ]] && [[ $(cut -d' ' -f1 "$C/status/$1") == 0 ]]; }

submit() {
  for s in "${ORDER[@]}"; do
    if done_ok "$s" || alive "$s"; then echo "skip $s ($(done_ok "$s" && echo done || echo "queued $(jobid "$s")"))"; continue; fi
    dep=""
    for a in ${AFTER[$s]}; do
      done_ok "$a" && continue
      j=$(jobid "$a") || { echo "cannot queue $s: $a has no job"; continue 2; }
      dep+=":$j"
    done
    j=$(env -u PYTHONPATH -u LD_LIBRARY_PATH sbatch --parsable -J "walloy-chain-$s" -t "${HOURS[$s]}" \
        ${dep:+-d afterok$dep} "$C/stage.sbatch" "$s" ${ARGS[$s]})
    [[ $j =~ ^[0-9]+$ ]] || { echo "submit of $s failed: $j"; continue; }
    echo "$j" > "$C/jobs/$s"; rm -f "$C/status/$s"
    echo "$(date '+%F %T') submitted $s as $j ${dep:+after $dep}" | tee -a "$C/chain.log"
  done
}

status() {
  for s in "${ORDER[@]}"; do
    j=$(jobid "$s"); st=$( [[ -n $j ]] && squeue -h -j "$j" -o '%T %r' 2>/dev/null)
    if [[ -n $st ]]; then echo "$s job $j $st"
    elif [[ -s $C/status/$s ]]; then read -r rc rest < "$C/status/$s"; echo "$s $( [[ $rc == 0 ]] && echo ok || echo "FAILED rc=$rc") $rest"
    elif [[ -n $j ]]; then echo "$s job $j ended without status ($(sacct -n -X -j "$j" -o State | head -1 | tr -d ' '))"
    else echo "$s not submitted"; fi
  done
}

case "${1:-status}" in submit) submit ;; status) status ;; *) echo "usage: chain.sh submit|status"; exit 2 ;; esac
