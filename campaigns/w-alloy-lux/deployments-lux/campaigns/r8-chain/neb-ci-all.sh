#!/bin/bash
# Restart a converged QE no-CI NEB as a stage-2 manual climbing-image run (owner 12-30).
# The first-stage directory is preserved, and the engine records stage 2 in the same neb workflow.
set -euo pipefail
RUN_ROOT=${RUN_ROOT:?set RUN_ROOT}
: "${ACCOUNT:?set Slurm account}"
D=$(cd "$RUN_ROOT/../.." && pwd)
C=$RUN_ROOT/hypotheses/cycle-001
STUDIO=$D/walloy-run-20261218-200
X=ALL,SLURM_UCX_PINNING_ENABLE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
PY=$D/matsim-agents/.venv/bin/python
ENGINE=$D/matsim-agents-pin-df954020
RESUME=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/resume_ci.py
LOG=$RUN_ROOT/hypotheses/neb-ci-resubmit.log
for d in "$C"/*/run/neb/*; do
  [[ -f $d/submit-neb.cmd && -f $d/neb/neb-result.json ]] || continue
  if [[ -s $d/neb-ci-submitted ]]; then
    prior=$(sed 's/.*://' "$d/neb-ci-submitted")
    [[ -n $(squeue -h -j "$prior" 2>/dev/null) ]] && continue
  fi
  grep -q '"state": "converged' "$d/neb/neb-result.json" || continue
  old=$(ls -dt "$d"/neb-noci-* 2>/dev/null | head -1 || true)
  if [[ -n $old ]]; then
    if [[ -d $d/neb ]]; then
      mv "$d/neb" "$d/neb-ci-failed-$(date +%Y%m%dT%H%M%S)"
    fi
    mv "$old" "$d/neb"
  elif [[ ! -f $d/neb/qe/neb_stages.json ]]; then
    continue
  fi
  rm -f "$d/neb-ci-submitted"
  state=$(basename "$d")
  h=$(basename "$(dirname "$(dirname "$(dirname "$d")")")")
  job=$d/submit-neb-ci-resume.sh
  printf '%s\n' '#!/bin/bash' 'set -euo pipefail' \
    "source $ENGINE/deployments/lux/launchers/_lux-qe-env.sh" \
    "export PYTHONPATH=$ENGINE/src" \
    "cd \"$d\"" \
    "exec $PY $RESUME \"$d/neb\" 200" > "$job"
  chmod +x "$job"
  set -a; source "$d/submit-neb.env"; set +a
  j=$(env -u PYTHONPATH -u LD_LIBRARY_PATH sbatch --parsable --export="$X" -A "$ACCOUNT" -p batch -N 4 --gpus-per-node=8 --exclusive -t 06:00:00 \
    -J "walloy-nebci-$h-$state" -o "$d/neb-ci-%j.out" "$job")
  echo "$(date '+%F %T') $h-$state resume-stage2:$j" | tee -a "$LOG" > "$d/neb-ci-submitted"
done
