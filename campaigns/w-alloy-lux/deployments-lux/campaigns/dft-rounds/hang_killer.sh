#!/bin/bash
# Kill this node's QE runs under <round>/runs that have been silent too long: hang_killer.sh <round dir>
# Only the hung frame's processes die: the labeller records it as failed and goes on with the next frame.
set -uo pipefail
R=$(readlink -f "$1")
# The stress step of a healthy 54-atom frame prints nothing for up to about 45 min.
: "${SILENT_MIN:=120}" "${POLL_SEC:=60}"
while sleep "$POLL_SEC"; do
  declare -A pids=()
  for p in $(pgrep -u "$(id -u)" -x pw.x); do
    d=$(readlink "/proc/$p/cwd") || continue
    [[ $d == "$R"/runs/* ]] && pids[$d]+="$p "
  done
  for d in "${!pids[@]}"; do
    set -- ${pids[$d]}
    up=$(ps -o etimes= -p "$1") || continue
    quiet=$(( $(date +%s) - $(stat -c %Y "$d/pw.out" 2> /dev/null || echo 0) ))
    (( quiet > up )) && quiet=$up
    if (( quiet > SILENT_MIN * 60 )); then
      kill -KILL ${pids[$d]} 2> /dev/null
      echo "$(date '+%F %T') $(hostname -s) job ${SLURM_JOB_ID:-attached} $(basename "$d") silent $(( quiet / 60 )) min, killed" >> "$R/jobs/hangs.log"
    fi
  done
  unset pids
done
