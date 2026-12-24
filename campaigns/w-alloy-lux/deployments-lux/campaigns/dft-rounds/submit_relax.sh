#!/bin/bash
# Relax start cells under the watchdog, one node each: submit_relax.sh <round dir> <frames file>
# Prints the plan; SUBMIT=1 submits. Unfinished run folders are moved to <round>/superseded, never deleted.
set -euo pipefail
R=$(readlink -f "$1"); LIST=$(readlink -f "$2")
source "$(dirname "$(readlink -f "$0")")/_env.sh"
[[ -s $LIST && -s $R/structures.extxyz ]]
export MODE=relax GPUS_PER_FRAME=8 QE_SEGMENT_SEC=86400
if [[ ${SUBMIT:-0} == 1 ]]; then RELAX_JOB=$(round_job "$R"); export RELAX_JOB; mkdir -p "$R/jobs/one"; fi
while read -r f; do
  rid=${f/-start-/-relax-}; d=$R/relax/$rid; name=rx-${f#r2-}
  if squeue -h -u "$USER" -o %j | grep -qx -- "$name"; then echo "skipped, already has a job: $f"; continue; fi
  if grep -q '"converged": true' "$d/result.json" 2> /dev/null; then echo "skipped, converged: $f"; continue; fi
  if [[ ${SUBMIT:-0} != 1 ]]; then echo "would submit: $f"; continue; fi
  if [[ -d $d ]]; then
    "$MATSIM_PY" "$SAVE_GEOMETRY" "$R" "$rid"
    mkdir -p "$R/superseded/resubmitted"; mv "$d" "$R/superseded/resubmitted/$rid.$(date +%m%dT%H%M%S)"
  fi
  export FRAMES_FILE=$R/jobs/one/$f.txt
  echo "$f" > "$FRAMES_FILE"
  j=$(sbatch --parsable -A "$ACCOUNT" -p batch -N 1 --gpus-per-node=8 --exclusive -t "${LIMIT:-24:00:00}" \
    -J "$name" -o "$R/jobs/one/%x-%j.out" "$RELAX_WATCH" "$R")
  echo "$j $f"
done < "$LIST"
