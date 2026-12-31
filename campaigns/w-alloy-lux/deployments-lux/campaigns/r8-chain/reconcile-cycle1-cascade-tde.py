#!/usr/bin/env python3
"""Accept the cycle-1 cascade_tde result as an exploratory caveat in every branch (owner decision 2026-12-31).

    reconcile-cycle1-cascade-tde.py RUN_DIR [--apply]

cascade_tde measures pure W with the campaign model, so every branch gets the trunk's result: E_d 40/92.5/50 eV
(<100>/<110>/<111>), mean 61 eV, outside the 80-120 eV window, and the stage exits 1. That gate holds cascades.
As on the trunk, cycle 1 runs the cascades with this caveat: cascade_tde -> done, review -> suspicious, and the
trunk tde-W.json is copied into branches whose job was cancelled. Backups go to agents/reconcile-20261231/.
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

run = Path(sys.argv[1]).resolve()
apply = "--apply" in sys.argv[2:]
now = datetime.now(timezone.utc).isoformat()
trunk = run / "cascade-tde" / "tde-W.json"
tde = json.loads(trunk.read_text())
assert tde["within_window"] is False
caveat = (f"EXPLORATORY: model E_d {tde['Ed_eV']} eV, mean {tde['Ed_mean_eV']:.1f} eV, outside the W window 80-120 eV; "
          "cascades run with this caveat (as on the trunk); reconciled 2026-12-31")
for branch in sorted((run / "hypotheses" / "cycle-001").glob("H*")):
    b, agents = branch / "run", branch / "run" / "agents"
    state = json.loads((agents / "state.json").read_text())
    current = state["stages"].get("cascade_tde", {}).get("state", "pending")
    if current == "done":
        print(f"{branch.name}: already done")
        continue
    own = b / "cascade-tde" / "tde-W.json"
    if own.is_file():
        assert json.loads(own.read_text())["Ed_eV"] == tde["Ed_eV"], own
    print(f"{branch.name}: cascade_tde {current} -> done ({'own' if own.is_file() else 'trunk'} tde-W.json)")
    if not apply:
        continue
    backup = agents / "reconcile-20261231" / "cascade-tde"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ("state.json", "jobs.json", "reviews.json"):
        if (agents / name).is_file():
            shutil.copy2(agents / name, backup / name)
    if not own.is_file():
        own.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trunk, own)
    entry = {"state": "done", "updated": now, "note": caveat}
    state["stages"]["cascade_tde"] = entry
    (agents / "stage-results").mkdir(exist_ok=True)
    (agents / "stage-results" / "cascade_tde.json").write_text(json.dumps({"stage": "cascade_tde", **entry}, indent=2, sort_keys=True))
    tmp = agents / "state.json.reconcile.tmp"
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    tmp.replace(agents / "state.json")
    jobs_path = agents / "jobs.json"
    jobs = json.loads(jobs_path.read_text()) if jobs_path.is_file() else {}
    if "cascade_tde" in jobs:
        jobs["cascade_tde"]["status"] = "ended"
        jobs["cascade_tde"]["note"] = "result accepted as an exploratory caveat; reconciled 2026-12-31"
        jobs_path.write_text(json.dumps(jobs, indent=2, sort_keys=True) + "\n")
    reviews_path = agents / "reviews.json"
    reviews = json.loads(reviews_path.read_text()) if reviews_path.is_file() else {}
    reviews["cascade_tde"] = {"stage": "cascade_tde", "verdict": "suspicious", "at": now, "problems": [],
                              "warnings": [caveat], "evidence": {"tde": str(own), "Ed_eV": tde["Ed_eV"],
                                                                 "within_window": False}}
    reviews_path.write_text(json.dumps(reviews, indent=2, sort_keys=True) + "\n")
print("APPLIED" if apply else "DRY RUN: nothing written (add --apply)")
