#!/bin/bash
# Login-node watcher for the r8 chain (owner 12-29: work autonomously for a day). Every 15 min:
# - logs the chain status and the side jobs (diffusion, DFT NEB network test, Cr defect properties, magnetic DFT);
# - a chain stage that FAILED is resubmitted once (Slurm hiccups, node faults); its dependents are re-queued behind it;
#   a second failure is left for a person, written to ALERT;
# - a chain stage that ran out of time (TIMEOUT) is resubmitted with twice the time limit (stages resume where they stopped);
# - when the DFT NEB network test ends, its outcome is logged (it decides whether the other 9 hops are rerun).
# Stops when every chain stage has a final state, or after 48 hours.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
C=$R/chain
LOG=$C/watch.log
ALERT=$C/ALERT
end=$(( $(date +%s) + 48 * 3600 ))
declare -A tries
note() { echo "$(date '+%F %T') $*" >> "$LOG"; }

while (( $(date +%s) < end )); do
  bash "$C/chain.sh" status > "$C/status.txt" 2>&1
  pending=0
  while read -r stage rest; do
    case "$rest" in
      job*) pending=1 ;;
      "FAILED"*|*"ended without status"*)
        j=$(cat "$C/jobs/$stage" 2>/dev/null); st=$(sacct -n -X -j "$j" -o State 2>/dev/null | head -1 | tr -d ' ')
        n=${tries[$stage]:-0}
        if (( n >= 1 )); then
          grep -q "^$stage " "$ALERT" 2>/dev/null || echo "$stage failed twice (last job $j, $st): needs a person; see $C/logs" >> "$ALERT"
          continue
        fi
        tries[$stage]=$((n + 1))
        if [[ $st == TIMEOUT* ]]; then
          cur=$(grep -oE "\[$stage\]=[0-9:]+" "$C/chain.sh" | cut -d= -f2)
          h=$(( 10#${cur%%:*} * 2 )); (( h > 24 )) && h=24
          sed -i "s/\[$stage\]=$cur/[$stage]=$(printf '%02d' $h):00:00/" "$C/chain.sh"
          note "$stage job $j TIMEOUT: limit ${cur} -> ${h} h, resubmitting"
        else
          note "$stage job $j $st: resubmitting once"
        fi
        rm -f "$C/jobs/$stage" "$C/status/$stage"
        # Dependents still waiting on the failed job can never start: re-queue them behind the new one.
        for dep in $(grep -l . "$C"/jobs/* 2>/dev/null); do
          dj=$(cat "$dep"); r=$(squeue -h -j "$dj" -o %r 2>/dev/null)
          [[ $r == DependencyNeverSatisfied ]] && { scancel "$dj"; rm -f "$dep"; note "cancelled $(basename "$dep") $dj (waited on the failed job)"; }
        done
        bash "$C/chain.sh" submit >> "$LOG" 2>&1
        pending=1 ;;
    esac
  done < "$C/status.txt"
  for f in "$R/sia-diffusion/production-job" "$R/sia-diffusion/rigorous/test-job" "$R/sia-diffusion/rigorous/production-job" "$R/sia-diffusion/rigorous/tihf-job"; do
    j=$(cat "$f" 2>/dev/null); [[ -n $j ]] && note "diffusion $j $(squeue -h -j "$j" -o '%T %M' 2>/dev/null || sacct -n -X -j "$j" -o State | head -1)"
  done
  for j in 514148 513585; do
    s=$(squeue -h -j "$j" -o '%j %T %M' 2>/dev/null); [[ -n $s ]] && note "side $j $s" || note "side $j ended $(sacct -n -X -j "$j" -o JobName%30,State,Elapsed | head -1 | tr -s ' ')"
  done
  H=$R/hypotheses/cycle-001/H08/run/neb/nonmagnetic/neb/qe/neb.stage1.out
  [[ -f $H ]] && note "NEB H08 retest: $(grep -c 'iteration' "$H") iterations, $(grep -c 'UCX  ERROR' "$H") UCX errors, Ea(->) $(grep 'activation energy (->)' "$H" | tail -1 | awk '{print $5}')"
  note "magnetic DFT converged $(grep -lE '"converged": *true' "$D"/runs/hydragnn-finetune-WTaCrVHfMo-k666-e180/round-2-magnetic/runs/*/result.json 2>/dev/null | wc -l)/39"
  note "$(tr '\n' ';' < "$C/status.txt")"
  (( pending == 0 )) && { note "every chain stage has a final state; watcher stops"; break; }
  sleep 900
done
