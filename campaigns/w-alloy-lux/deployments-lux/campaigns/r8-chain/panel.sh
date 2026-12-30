#!/bin/bash
# Regenerates the r8 status panel ($R/panel/index.html, read-only overview of Slurm jobs, agents.jsonl and outcomes).
# The chain's NEB, relax, CI and side jobs carry names the stage matcher does not know; the --job-map lines attach them to their stage.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
R=$D/runs/walloy-20261218-r8
S=${STUDIO:-$D/walloy-run-20261218-200}
mkdir -p "$R/panel"
cd "$S" || exit 1
env -u PYTHONPATH PYTHONPATH=tools timeout 600 "$D/ci-venv/bin/python" -m ai4s_agents campaigns/w-alloy-lux/campaign.yaml \
  --run-dir "$R" --since-days 21 \
  --job-map walloy-walloy-20261218-r8-neb=defect_migration --job-map walloy-relax=defect_migration \
  --job-map walloy-nebci=defect_migration --job-map walloy-perf-cascade=cascades \
  --job-map walloy-walloy-20261218-r8-mlip_qualification=mlip_qualification --job-map walloy-host=host_properties \
  --html "$R/panel/index.html.tmp" > "$R/panel/overview.txt.tmp" || exit 1
mv -f "$R/panel/index.html.tmp" "$R/panel/index.html"
mv -f "$R/panel/overview.txt.tmp" "$R/panel/overview.txt"
