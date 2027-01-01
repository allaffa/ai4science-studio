#!/usr/bin/env python3
"""Return stages of the cycle-1 branches to pending so the driver reruns them, with their outputs moved aside.

    reset-cycle1-stages.py RUN_DIR TAG STAGE=DIR [STAGE=DIR ...] [--skip H17,...] [--apply]

For each branch: state.json and agents/stage-results/<stage>.json entries are removed (State merges newer
results), the reviews.json verdicts are dropped (a failed review holds dependents), jobs.json rows are closed,
and <branch>/run/<DIR> moves to <DIR>.<TAG> (a rerun would otherwise resume the old run). Stop the driver first.
Backups go to agents/reconcile-<TAG>/.
"""
import json
import shutil
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
apply = "--apply" in sys.argv
skip = set()
for a in sys.argv[1:]:
    if a.startswith("--skip="):
        skip = set(a.split("=", 1)[1].split(","))
run, tag, pairs = Path(args[0]).resolve(), args[1], dict(a.split("=", 1) for a in args[2:])
assert (run / "STOP").exists() or not apply, "touch STOP and let the driver exit first"
for branch in sorted((run / "hypotheses" / "cycle-001").glob("H*")):
    if branch.name in skip:
        continue
    b, agents = branch / "run", branch / "run" / "agents"
    files = {n: agents / n for n in ("state.json", "jobs.json", "reviews.json")}
    data = {n: json.loads(p.read_text()) if p.is_file() else {} for n, p in files.items()}
    plan = []
    for sid, d in pairs.items():
        plan.append(f"{sid}: {data['state.json'].get('stages', {}).get(sid, {}).get('state', 'pending')} -> pending")
        data["state.json"].get("stages", {}).pop(sid, None)
        data["reviews.json"].pop(sid, None)
        if sid in data["jobs.json"]:
            data["jobs.json"][sid]["status"] = "ended"
        if (b / d).exists() and not (b / d).is_symlink():
            plan.append(f"move {d} -> {d}.{tag}")
    print(branch.name, "; ".join(plan))
    if not apply:
        continue
    backup = agents / f"reconcile-{tag}"
    backup.mkdir(parents=True, exist_ok=True)
    for n, p in files.items():
        if p.is_file():
            shutil.copy2(p, backup / n)
    for sid, d in pairs.items():
        res = agents / "stage-results" / f"{sid}.json"
        if res.is_file():
            shutil.copy2(res, backup / f"stage-results-{sid}.json")
            res.unlink()
        if (b / d).exists() and not (b / d).is_symlink():
            (b / d).rename(b / f"{d}.{tag}")
    for n, p in files.items():
        if p.is_file():
            tmp = p.with_suffix(".reset.tmp")
            tmp.write_text(json.dumps(data[n], indent=2, sort_keys=True) + "\n")
            tmp.replace(p)
print("APPLIED" if apply else "DRY RUN: nothing written (add --apply)")
