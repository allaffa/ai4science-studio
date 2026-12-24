#!/bin/bash
# Sourced by submit_*.sh: the engine checkout, pw.x and the job script shared by relaxations and labels.
: "${MATSIM_AGENTS_REPO:?engine checkout at the campaign pin}" "${MATSIM_PY:?}" "${MATSIM_PSEUDO_DIR:?}" "${PW_BIN:?GPU pw.x}" "${ACCOUNT:?Slurm account}"
DFT_ROUNDS_DIR="$(CDPATH= cd -P -- "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export DFT_ROUNDS_DIR ACCOUNT MATSIM_AGENTS_REPO MATSIM_PY PROJECT_ROOT="$MATSIM_AGENTS_REPO" PSEUDO_DIR="$MATSIM_PSEUDO_DIR" GPU_PW="$PW_BIN"
export GPU_THREADS=8 XALT_EXECUTABLE_TRACKING=no
export SAVE_GEOMETRY="$DFT_ROUNDS_DIR/save_geometry.py" HANG_KILLER="$DFT_ROUNDS_DIR/hang_killer.sh"
export RELAX_WATCH="$DFT_ROUNDS_DIR/relax_watch.sh" LABEL_WATCH="$DFT_ROUNDS_DIR/label_watch.sh"
round_job() {  # round_job <round dir>: write the round's job script once, print its path
  local job="$1/jobs/job-round.sh"
  mkdir -p "$1/jobs"
  if [[ ! -s "$job" ]]; then
    "$MATSIM_PY" "$DFT_ROUNDS_DIR/make_job.py" "$MATSIM_AGENTS_REPO/deployments/lux/jobs/job-finetune-round-lux.sh" "$job.$$" >&2 || return 1
    mv -n "$job.$$" "$job"
  fi
  echo "$job"
}
