#!/bin/bash
# Rerun r8 DFT NEBs whose recorded outcome is failed. Accepted endpoints are reused; the failed workflow is preserved.
set -euo pipefail
RUN_ROOT=${RUN_ROOT:?set RUN_ROOT}
C=$RUN_ROOT/hypotheses/cycle-001
X=ALL,SLURM_UCX_PINNING_ENABLE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
LOG=$RUN_ROOT/hypotheses/neb-rerun-failed.log
for d in "$C"/*/run/neb/*; do
  [[ -f $d/submit-neb.cmd && -f $d/neb/neb-result.json ]] || continue
  python3 - "$d/neb/neb-result.json" <<'PY' >/dev/null || continue
import json, sys
state = (json.load(open(sys.argv[1])).get("result") or {}).get("state")
raise SystemExit(state != "failed")
PY
  [[ -f $d/neb-rerun-submitted ]] && continue
  for role in initial final; do
    grep -q '"accepted": true' "$d/relax/$role/summary.json" || {
      echo "$d: $role endpoint not accepted" >&2
      continue 2
    }
  done
  cd "$d"
  stamp=$(date +%Y%m%dT%H%M%S)
  mv neb "neb-failed-$stamp"
  set -a; source submit-neb.env; set +a
  cmd=$(cat submit-neb.cmd)
  tag=$(basename "$(dirname "$(dirname "$(dirname "$d")")")")-$(basename "$d")
  j=$(eval "${cmd/sbatch --parsable/sbatch --parsable --export=$X -J walloy-neb-rerun-$tag}")
  echo "$(date '+%F %T') $tag neb-rerun:$j" | tee -a "$LOG" > neb-rerun-submitted
done
