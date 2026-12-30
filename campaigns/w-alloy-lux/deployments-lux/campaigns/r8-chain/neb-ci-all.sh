#!/bin/bash
# Restart every converged r8 DFT vacancy hop as a manual climbing-image NEB (owner 12-30).
# The first NEB path is kept as neb-noci-YYYYMMDDTHHMM; endpoints, cutoffs and the Lux network settings are unchanged.
set -euo pipefail
C=${RUN_ROOT:?set RUN_ROOT}/hypotheses/cycle-001
X=ALL,SLURM_UCX_PINNING_ENABLE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
LOG=$C/../neb-ci-resubmit.log
for d in "$C"/*/run/neb/*; do
  [[ -f $d/submit-neb.cmd && -f $d/neb/neb-result.json && ! -f $d/neb-ci-submitted ]] || continue
  grep -q '"state": "converged' "$d/neb/neb-result.json" || continue
  root=$(dirname "$(dirname "$d")")
  config=$root/neb-config.yaml
  ci=$root/neb-config-ci.yaml
  if [[ ! -f $ci ]]; then
    { cat "$config"; echo "  ci_scheme: manual"; echo "  climbing_images: [3]"; } > "$ci"
  fi
  cd "$d"
  mv neb "neb-noci-$(date +%Y%m%dT%H%M)"
  sed "s#${config}#${ci}#" submit-neb.sh > submit-neb-ci.sh
  chmod +x submit-neb-ci.sh
  set -a; source submit-neb.env; set +a
  cmd=$(cat submit-neb.cmd)
  cmd=${cmd/submit-neb.sh/submit-neb-ci.sh}
  state=$(basename "$d")
  h=$(basename "$(dirname "$(dirname "$(dirname "$d")")")")
  j=$(eval "${cmd/sbatch --parsable/sbatch --parsable --export=$X -J walloy-nebci-$h-$state}")
  echo "$(date '+%F %T') $h-$state neb-ci:$j" | tee -a "$LOG" > neb-ci-submitted
done
