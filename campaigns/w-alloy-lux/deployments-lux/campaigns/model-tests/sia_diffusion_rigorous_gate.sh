#!/bin/bash
# Waits for the rigorous-SIA test (job in rigorous/test-job); if every element's tracking passed, submits the production run.
# Passed = each element logged a 1400 K line with located >= 0.9 and at least one segment. Otherwise writes rigorous/ALERT.
# The measured speed sets the production time per run so 6 T x 3 seeds fit in 22 h of the 24-h job.
set -uo pipefail
D=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo
X=$D/runs/walloy-20261218-r8/sia-diffusion
O=$X/rigorous
j=$(cat "$O/test-job")
while squeue -h -j "$j" 2>/dev/null | grep -q .; do sleep 120; done
sleep 30
log() { echo "$(date '+%F %T') $*" >> "$O/gate.log"; }
ok=1; worst=0
for el in W Ta Mo V Cr; do
  line=$(grep -E "^$el 1400K" "$O/test-$el.log" 2>/dev/null | tail -1)
  loc=$(echo "$line" | grep -oE "'located_fraction': '[0-9.]+'" | grep -oE '[0-9.]+' | tail -1)
  seg=$(echo "$line" | grep -oE "'n_segments': [0-9]+" | grep -oE '[0-9]+$')
  log "$el test: located=${loc:-none} segments=${seg:-none}"
  awk -v l="${loc:-0}" 'BEGIN { exit !(l >= 0.9) }' && [[ -n $seg ]] || ok=0
done
# Seconds per element for 20 ps of production plus NPT and equilibration (from the job's elapsed time).
el_s=$(sacct -n -X -j "$j" -o ElapsedRaw | head -1 | tr -d ' ')
if (( ok == 0 )); then
  log "test FAILED: production not submitted"; echo "rigorous SIA test failed; see $O/gate.log and test-*.log" > "$O/ALERT"; exit 1
fi
# 18 runs per element in 22 h: time per 20-ps test run el_s covers ~30 ps of MD (NPT 40 ps + eq 10 ps + 20 ps prod).
ps=$(awk -v s="$el_s" 'BEGIN { per_ps = s / 70.0; t = (22 * 3600 / 18) / per_ps - 50; if (t > 500) t = 500; if (t < 100) t = 100; printf "%d", t }')
log "test passed (job ${el_s} s); production ${ps} ps per run"
cd "$D"
p=$(env -u PYTHONPATH -u LD_LIBRARY_PATH sbatch --parsable --export=ALL,PS="$ps" "$X/rigorous.sbatch")
log "production submitted as $p"
echo "$p" > "$O/production-job"
