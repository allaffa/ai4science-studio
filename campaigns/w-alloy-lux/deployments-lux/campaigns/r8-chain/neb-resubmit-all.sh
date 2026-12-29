#!/bin/bash
# Resubmit every r8 DFT NEB without a result (owner 12-29: "submit them all with the network fix").
# Their endpoint relaxations stopped at the 2 h limit on 12-18 (checkpointed, not accepted), so NEB was never
# submitted. Per path: rerun each unaccepted relaxation (1 node, 6 h, resumes from its QE checkpoint), then the
# 4-node NEB afterok on them (a relaxation exits 4 unless accepted). Network fix as in neb-ucx-retest2.sh.
set -euo pipefail
C=${RUN_ROOT:?set RUN_ROOT to the campaign run folder}/hypotheses/cycle-001
X=ALL,SLURM_UCX_PINNING_ENABLE=1,UCX_RCACHE_MAX_REGIONS=2048,UCX_RCACHE_MAX_SIZE=4G,UCX_RCACHE_MAX_UNRELEASED=512M
LOG=$C/../neb-resubmit-20261229.log
for d in "$C"/*/run/neb/*; do
  [[ -f $d/submit-neb.cmd && ! -f $d/neb/neb-result.json && ! -d $d/neb && ! -f $d/neb-resubmitted ]] || continue
  cd "$d"
  set -a; source submit-neb.env; set +a
  cmd=$(cat submit-neb.cmd)
  tag=$(basename "$(dirname "$(dirname "$(dirname "$d")")")")-$(basename "$d")
  deps=""
  for role in initial final; do
    s=relax/$role/summary.json
    [[ -f $s ]] && grep -q '"accepted": true' "$s" && continue
    r=${cmd/sbatch --parsable/sbatch --parsable --export=$X}
    r=${r/-N 4/-N 1}
    r=${r/-J walloy-walloy-20261218-r8-neb-/-J walloy-relax-$role-}
    r=${r/neb-%j.out/relax-$role-%j.out}; r=${r/submit-neb.sh/submit-relax-$role.sh}
    j=$(eval "$r"); deps="$deps:$j"
  done
  n=${cmd/sbatch --parsable/sbatch --parsable --export=$X ${deps:+-d afterok$deps}}
  n=${n/-J walloy-walloy-20261218-r8-neb-/-J walloy-neb-$tag-}
  j=$(eval "$n")
  echo "$(date '+%F %T') $tag relax${deps:-:none} neb:$j" | tee -a "$LOG" > neb-resubmitted
done
