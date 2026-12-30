#!/bin/bash
# Rerun the H14 FM and AFM DFT NEBs with gentler SCF (owner 12-29). On 12-29 both stopped because image 3's SCF did not
# converge with mixing_beta 0.3. Same endpoints, images and cutoffs; only mixing_beta 0.1 and electron_maxstep 300.
# The failed runs are kept as neb-scf-failed-mix03. Network settings as in neb-resubmit-all.sh.
set -euo pipefail
B=${RUN_ROOT:?set RUN_ROOT to the campaign run folder}/hypotheses/cycle-001/H14/run
X=ALL,SLURM_UCX_PINNING_ENABLE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
G=$B/neb-config-scf-gentle.yaml
if [[ ! -f $G ]]; then
  grep -q '^  mixing_beta:' "$B/neb-config.yaml" && { echo "neb-config.yaml already sets mixing_beta" >&2; exit 1; }
  { cat "$B/neb-config.yaml"; echo "  mixing_beta: 0.1"; echo "  extra_electrons: {electron_maxstep: 300}"; } > "$G"
fi
for state in ferromagnetic antiferromagnetic; do
  d=$B/neb/$state
  cd "$d"
  [[ -d neb && ! -d neb-scf-failed-mix03 ]] && mv neb neb-scf-failed-mix03
  [[ -d neb ]] && { echo "$d/neb exists; not resubmitting" >&2; continue; }
  sed "s#${B}/neb-config.yaml#${G}#" submit-neb.sh > submit-neb-gentle.sh
  grep -q "$G" submit-neb-gentle.sh || { echo "config path not replaced in $d" >&2; exit 1; }
  chmod +x submit-neb-gentle.sh
  set -a; source submit-neb.env; set +a
  cmd=$(cat submit-neb.cmd)
  cmd=${cmd/submit-neb.sh/submit-neb-gentle.sh}
  j=$(eval "${cmd/sbatch --parsable/sbatch --parsable --export=$X -J walloy-neb-H14-$state-mix01}")
  echo "$(date '+%F %T') H14-$state mix0.1 neb:$j" | tee -a "$B/../../../neb-resubmit-20261229.log"
done
