#!/bin/bash
# Give the r8 resubmitted relaxations the stage's new self-requeue (defect_migration.sh, 12-29).
# Pending jobs read submit-relax-*.sh at start, so rewriting it plus requeue=1 is enough; running ones keep 6 h.
set -euo pipefail
C=${RUN_ROOT:?set RUN_ROOT to the campaign run folder}/hypotheses/cycle-001
MAX=${RELAX_MAX_RESTARTS:-2}
for d in "$C"/*/run/neb/*; do
  [[ -f $d/neb-resubmitted ]] || continue
  for role in initial final; do
    f=$d/submit-relax-$role.sh
    grep -q '^exec .*defect_migration_qe.py relax ' "$f" || continue
    line=$(grep '^exec .*defect_migration_qe.py relax ' "$f")
    { grep -v '^exec .*defect_migration_qe.py relax ' "$f"
      echo "rc=0; ${line#exec } || rc=\$?"
      echo "if (( rc == 4 && \${SLURM_RESTART_COUNT:-0} < $MAX )) && grep -q '\"checkpoint_status\": \"stopped\"' $d/relax/$role/summary.json; then"
      echo "  scontrol requeue \"\${SLURM_JOB_ID}\" && sleep 600"
      echo "fi"
      echo "exit \${rc}"; } > "$f.new"
    bash -n "$f.new" && mv "$f.new" "$f" && chmod +x "$f"
  done
  for j in $(grep -oE 'relax:[0-9:]+' "$d/neb-resubmitted" | tr ':' ' ' | cut -d' ' -f2-); do
    scontrol update jobid="$j" requeue=1 2>/dev/null && echo "requeue=1 $j" || echo "skip $j (finished)"
  done
done
