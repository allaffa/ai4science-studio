#!/bin/bash
# Label a frame list under the hang killer and retry what is unfinished. Converged frames are always skipped, never redone.
set -uo pipefail
R=$1
: "${MAX_TRIES:=6}" "${LINK:=1}" "${MAX_LINKS:=4}" "${MIN_LEFT_SEC:=14400}"
end=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}
unfinished() {
  while read -r f; do grep -q '"converged": true' "$R/runs/$f/result.json" 2> /dev/null || echo "$f"; done < "$FRAMES_FILE"
}
bash "$HANG_KILLER" "$R" & killer=$!
trap 'kill $killer 2> /dev/null' EXIT
idle=0
for (( try = 1; try <= MAX_TRIES; try++ )); do
  before=$(unfinished | wc -l)
  (( before == 0 )) && break
  if (( end - $(date +%s) < MIN_LEFT_SEC )); then
    (( LINK < MAX_LINKS )) || break
    export LINK=$(( LINK + 1 ))
    sbatch --parsable -A "$ACCOUNT" -p batch -N 1 --gpus-per-node=8 --exclusive -t 24:00:00 \
      -J "$SLURM_JOB_NAME" -o "$R/jobs/%x-%j.out" "$LABEL_WATCH" "$R"
    exit 0
  fi
  hangs=$(grep -c " job ${SLURM_JOB_ID:-none} " "$R/jobs/hangs.log" 2> /dev/null)
  bash "$LABEL_JOB" "$R"
  after=$(unfinished | wc -l)
  new=$(( $(grep -c " job ${SLURM_JOB_ID:-none} " "$R/jobs/hangs.log" 2> /dev/null) - ${hangs:-0} ))
  echo "[watch] $(date) try $try: $before -> $after unfinished, $new hung"
  # Frames that crash twice in a row without a hang need a person.
  if (( after == before && new == 0 )); then (( ++idle >= 2 )) && break; else idle=0; fi
done
left=$(unfinished)
[[ -z $left ]] && { echo "[watch] all frames converged"; exit 0; }
echo "[watch] unfinished: $left"
exit 1
