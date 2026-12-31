#!/usr/bin/env python3
"""Re-review, without the LLM, the stages reconcile-cycle1-branches.py marked done from the trunk.

    reconcile-cycle1-reviews.py RUN_DIR [--apply]

The 2026-12-18 reviews of host_properties and mlip_qualification failed on the branch models' missing outputs,
and a failed review holds every stage that needs them. The deterministic reviewer (exit code, expected outputs,
log patterns) is rerun on the trunk-linked results; reviews.json is backed up to agents/reconcile-20261231/.
m3 passes the record gate only because most physics checks are informational, and the physics gate says NOT
QUALIFIED: mlip_qualification is recorded "suspicious" (releases dependents, keeps the gap visible) and its
state note marks every cycle-1 result exploratory.
"""
import json
import shutil
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(repo / "tools"))
from campaign_agents import stage_agents  # noqa: E402
from campaign_agents.state import State  # noqa: E402

run = Path(sys.argv[1]).resolve()
apply = "--apply" in sys.argv[2:]
campaign_dir = repo / "campaigns" / "w-alloy-lux"
_, cfg = stage_agents.load_groups(campaign_dir)
logs = {"host_properties": run / "logs" / "walloy-host-properties-513069.out",
        "mlip_qualification": run / "logs" / "model-qualification.log"}
record = json.loads((run / "mlip-qualification" / "model-qualification.json").read_text())
gate = (run / "logs" / "qualification.log").read_text().split()
failed = [f"{c['name']} [{c.get('element')}]" for c in record["checks"] if c.get("informational") and not c["passed"]]
caveat = (f"EXPLORATORY: m3 passes the record gate ({sum(not c.get('informational') for c in record['checks'])} gating "
          f"checks) but the physics gate says {' '.join(gate[-2:])}; failing informational checks: {', '.join(failed)}")
print(caveat)
for branch in sorted((run / "hypotheses" / "cycle-001").glob("H*")):
    b = branch / "run"
    reviews = stage_agents.Reviews(b)
    backup = b / "agents" / "reconcile-20261231" / "agents" / "reviews.json"
    if apply and not backup.exists() and reviews.path.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reviews.path, backup)
    for sid, log in logs.items():
        old = (stage_agents.Reviews(b).get(sid) or {}).get("verdict")
        new = stage_agents.review_stage(b, sid, cfg["specs"][sid], cfg["suspicious"], exit_code=0, mode="execute", log=log)
        verdict = "suspicious" if sid == "mlip_qualification" and new["verdict"] == "ok" else new["verdict"]
        print(f"{branch.name} {sid}: {old} -> {verdict} {new['problems'][:2]}")
        if not apply:
            continue
        review = stage_agents.run_group_and_review(b, campaign_dir, 0, sid, exit_code=0, mode="execute", log=log,
                                                   use_llm=False)
        if sid == "mlip_qualification" and review["verdict"] == "ok":
            reviews = stage_agents.Reviews(b)
            review["verdict"] = "suspicious"
            review["warnings"] = [*review.get("warnings", []), caveat]
            review["scientific_assessments"]["hard_gate"] = "suspicious"
            reviews.put(review)
            State(b).record(sid, note=caveat)
print("APPLIED" if apply else "DRY RUN: nothing written (add --apply)")
