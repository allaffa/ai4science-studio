#!/bin/bash
# One relaxation with a watchdog. QE's GPU runtime can deadlock, and a hung run never reaches its own max_seconds stop.
set -uo pipefail
R=$1
f=$(cat "$FRAMES_FILE"); rid=${f/-start-/-relax-}; d=$R/relax/$rid
: "${SILENT_MIN:=45}" "${POLL_SEC:=60}" "${KILL_GRACE:=120}" "${TRY:=1}" "${MAX_TRIES:=20}" "${RESERVE_SEC:=600}"
end=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}
left() { echo $(( end - $(date +%s) )); }
archive() {
  local a=$R/superseded/watchdog/$rid.try$TRY-${SLURM_JOB_ID:-local}
  mkdir -p "$R/superseded/watchdog" && [[ -d $d ]] && mv "$d" "$a"
}
while (( TRY <= MAX_TRIES )); do
  t0=$(date +%s); why=ended
  setsid bash "$RELAX_JOB" "$R" & pid=$!
  while kill -0 $pid 2> /dev/null; do
    sleep "$POLL_SEC"
    last=$(stat -c %Y "$d/pw.out" 2> /dev/null || echo 0); (( last < t0 )) && last=$t0
    if (( $(date +%s) - last > SILENT_MIN * 60 )); then why=hung
    elif (( $(left) < RESERVE_SEC )); then why=time
    else continue; fi
    for s in $(squeue -h -s -j "${SLURM_JOB_ID:-0}" -o %i 2> /dev/null | grep -E '\.[0-9]+$'); do scancel -s KILL "$s"; done
    for (( i = 0; i < KILL_GRACE; i += 5 )); do kill -0 $pid 2> /dev/null || break; sleep 5; done
    kill -KILL -- -$pid 2> /dev/null
    break
  done
  wait $pid 2> /dev/null
  if grep -q '"converged": true' "$d/result.json" 2> /dev/null; then echo "[watch] $rid converged on try $TRY"; exit 0; fi
  grep -q '"checkpoint_status": "stopped"' "$d/result.json" 2> /dev/null && why=time
  echo "[watch] $(date) $rid try $TRY: $why after $(( ($(date +%s) - t0) / 60 )) min, $(grep -c '^!' "$d/pw.out" 2> /dev/null) steps"
  # A crash or a failed optimiser needs a person, not a loop.
  [[ $why == ended ]] && exit 1
  "$MATSIM_PY" "$SAVE_GEOMETRY" "$R" "$rid"
  archive
  export TRY=$(( TRY + 1 ))
  if (( $(left) < 3600 )); then
    exec sbatch --parsable -A "$ACCOUNT" -p batch -N 1 --gpus-per-node=8 --exclusive -t 24:00:00 \
      -J "$SLURM_JOB_NAME" -o "$R/jobs/one/%x-%j.out" "$RELAX_WATCH" "$R"
  fi
done
echo "[watch] $rid: gave up after $MAX_TRIES tries"
exit 1
