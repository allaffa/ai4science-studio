#!/usr/bin/env python3
"""Reconcile branch-local defect_migration state with the NEB result directories and live reruns."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1]).resolve()
cycle = root / "hypotheses" / "cycle-001"
for branch in sorted(cycle.glob("H*")):
    state_file = branch / "run" / "agents" / "state.json"
    if not state_file.is_file():
        continue
    states = []
    active = []
    for state_dir in sorted((branch / "run" / "neb").glob("*")):
        result = state_dir / "neb" / "neb-result.json"
        marker = state_dir / "neb-rerun-submitted"
        if result.is_file():
            state = (json.loads(result.read_text()).get("result") or {}).get("state")
            states.append(state)
        elif marker.is_file():
            job_id = marker.read_text().rsplit(":", 1)[-1].strip()
            live = subprocess.run(
                ["squeue", "-h", "-j", job_id], capture_output=True, text=True, check=False
            ).stdout.strip()
            if live:
                active.append(job_id)
                states.append("running")
            else:
                states.append("failed")
        else:
            states.append("missing")
    if active or states and all(value == "converged_unqualified" for value in states):
        branch_state = "running" if active else "done"
        note = (
            f"rerun jobs {active} active; old failed workflow preserved"
            if active
            else f"all {len(states)} requested DFT NEB state(s) converged"
        )
        exit_code = 0
    else:
        branch_state = "failed"
        note = f"NEB states are {states}; see run/neb"
        exit_code = 0
    payload = json.loads(state_file.read_text())
    stage = payload.setdefault("stages", {}).setdefault("defect_migration", {})
    stage.update(
        state=branch_state,
        exit_code=exit_code,
        note=note,
        updated=datetime.now(timezone.utc).isoformat(),
    )
    state_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    result_file = branch / "run" / "agents" / "stage-results" / "defect_migration.json"
    if result_file.is_file():
        result = json.loads(result_file.read_text())
        result.update(
            state=branch_state,
            exit_code=exit_code,
            note=note,
            updated=stage["updated"],
        )
        result_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(branch.name, branch_state, note)
