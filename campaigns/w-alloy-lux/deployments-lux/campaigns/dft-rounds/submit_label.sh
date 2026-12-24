#!/bin/bash
# Single-point DFT labels under the watchdog, one node: submit_label.sh <round dir> <frames file> <job name> [sbatch options]
# Prints the plan; SUBMIT=1 submits. A frame may be on the list of only one live job.
set -euo pipefail
R=$(readlink -f "$1"); FRAMES_FILE=$(readlink -f "$2"); NAME=$3; shift 3
source "$(dirname "$(readlink -f "$0")")/_env.sh"
[[ -s $FRAMES_FILE && -s $R/structures.extxyz ]]
export FRAMES_FILE MODE=label GPUS_PER_FRAME=4 QE_SEGMENT_SEC=80000
cmd=(sbatch --parsable -A "$ACCOUNT" -p batch -N 1 --gpus-per-node=8 --exclusive -t 24:00:00
  -J "$NAME" -o "$R/jobs/%x-%j.out" "$@" "$LABEL_WATCH" "$R")
if [[ ${SUBMIT:-0} != 1 ]]; then echo "$(wc -l < "$FRAMES_FILE") frames; SUBMIT=1 runs:"; printf ' %q' "${cmd[@]}"; echo; exit 0; fi
LABEL_JOB=$(round_job "$R"); export LABEL_JOB
"${cmd[@]}"
