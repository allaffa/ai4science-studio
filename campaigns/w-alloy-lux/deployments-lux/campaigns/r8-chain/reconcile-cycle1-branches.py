#!/usr/bin/env python3
"""Reconcile the r8 cycle-1 branches with what was actually run after the driver stopped (2026-12-18).

    reconcile-cycle1-branches.py RUN_DIR [--apply]

Without --apply it prints the plan and writes nothing. With --apply, every file it changes or moves is first
copied to <branch>/run/agents/reconcile-20261231/.

- Model: all branches run the trunk's qualified m3 model, so cycle-1 scores compare branches on one model. Each
  branch gets the trunk current-model.env and the trunk mlip-qualification records; mlip_qualification -> done.
- host_properties depends on the element only: the branch host/ becomes a link to the trunk host/ (m3), -> done.
- alloy_elastic and competing_phases ran (or were cancelled) with the unqualified branch models: their outputs
  move aside and the stage returns to pending; jobs.json rows of cancelled jobs are closed.
- H17 is the trunk composition: its downstream stages link to the trunk outputs and are marked done.
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

run = Path(sys.argv[1]).resolve()
apply = "--apply" in sys.argv[2:]
stamp = "reconcile-20261231"
now = datetime.now(timezone.utc).isoformat()
TRUNK_COMPOSITION = {"W": 0.625, "Ta": 0.125, "Cr": 0.0625, "V": 0.09375, "Hf": 0.03125, "Mo": 0.0625}
RERUN = {"alloy_elastic": "alloy-elastic", "competing_phases": "competing-phases"}
# H17 stage -> trunk output directory it is done from.
TRUNK_DONE = {
    "alloy_elastic": "alloy-elastic", "competing_phases": "competing-phases", "alloy_sro_mc": "alloy",
    "cascades": "cascades", "cascade_tde": "cascade-tde", "md_thermal_expansion": "md-thermal-expansion",
    "defect_catalog": "catalog", "defect_neb_mlip": "neb-mlip", "kmc": "kmc", "kinetics_sources": "kinetics",
    "cluster_dynamics": "cluster-dynamics", "material_classification": "material-classification",
}
qual = run / "mlip-qualification"
for need in (run / "current-model.env", qual / "mlip-eval.yaml", qual / "model-qualification.json", run / "host"):
    assert need.exists(), need
assert json.loads((qual / "model-qualification.json").read_text())["verdict"]["passed"] is True


def backup(branch_run: Path, path: Path) -> None:
    dest = branch_run / "agents" / stamp / path.relative_to(branch_run)
    if apply and path.exists() and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if path.is_dir() and not path.is_symlink() else shutil.copy2)(path, dest)


def move_aside(branch_run: Path, name: str, plan: list) -> None:
    path = branch_run / name
    if path.is_symlink():
        plan.append(f"unlink {name} -> {path.readlink()}")
        if apply:
            path.unlink()
    elif path.exists():
        aside = branch_run / f"{name}.branch-model-20261218"
        plan.append(f"move {name} -> {aside.name}")
        if apply:
            path.rename(aside)


def link(branch_run: Path, name: str, target: Path, plan: list) -> None:
    move_aside(branch_run, name, plan)
    plan.append(f"link {name} -> {target}")
    if apply:
        (branch_run / name).symlink_to(target)


for branch in sorted((run / "hypotheses" / "cycle-001").glob("H*")):
    b = branch / "run"
    h = json.loads((branch / "hypothesis.json").read_text())
    state_path, jobs_path = b / "agents" / "state.json", b / "agents" / "jobs.json"
    state = json.loads(state_path.read_text())
    jobs = json.loads(jobs_path.read_text()) if jobs_path.is_file() else {}
    stages = state["stages"]
    before = dict(stages)
    plan = []
    for p in (state_path, jobs_path, b / "mlip-qualification", b / "current-model.env", b / "agents" / "stage-results"):
        backup(b, p)

    plan.append("current-model.env <- trunk (m3)")
    if apply:
        shutil.copy2(run / "current-model.env", b / "current-model.env")
        (b / "mlip-qualification").mkdir(exist_ok=True)
        for name in ("mlip-eval.yaml", "model-qualification.json"):
            shutil.copy2(qual / name, b / "mlip-qualification" / name)
    stages["mlip_qualification"] = {"state": "done", "updated": now,
                                    "note": "m3 qualified on the trunk 2026-12-28 (113/113); reconciled 2026-12-31"}
    link(b, "host", run / "host", plan)
    stages["host_properties"] = {"state": "done", "updated": now,
                                 "note": "per-element results of the trunk host/ (m3); reconciled 2026-12-31"}

    trunk = {k: round(v, 6) for k, v in h["composition"].items()} == TRUNK_COMPOSITION
    for sid, row in jobs.items():
        if row.get("status") == "submitted":
            plan.append(f"jobs.json {sid}: submitted -> ended (jobs {row.get('job_ids')} cancelled 2026-12-18/19)")
            row["status"] = "ended"
            row["note"] = "cancelled when the driver stopped; reconciled 2026-12-31"
    for sid, name in RERUN.items():
        if not trunk:
            move_aside(b, name, plan)
            if sid in stages:
                plan.append(f"{sid}: {stages[sid]['state']} -> pending (rerun with m3)")
                del stages[sid]
    if trunk:
        for sid, name in TRUNK_DONE.items():
            link(b, name, run / name, plan)
            stages[sid] = {"state": "done", "updated": now, "note": f"trunk composition: trunk {name}/ (m3); reconciled 2026-12-31"}
    plan.append("state: " + ", ".join(f"{k}={v['state']}" for k, v in sorted(stages.items())
                                      if k in ("mlip_qualification", "host_properties", *RERUN, *(TRUNK_DONE if trunk else ()))))
    print(f"== {branch.name} {h['composition']}{' (TRUNK)' if trunk else ''}")
    for line in plan:
        print("   ", line)
    if apply:
        # State merges agents/stage-results/<sid>.json over state.json when newer, so both must agree.
        results = b / "agents" / "stage-results"
        results.mkdir(parents=True, exist_ok=True)
        for sid in set(before) - set(stages):
            (results / f"{sid}.json").unlink(missing_ok=True)
        for sid, entry in stages.items():
            if entry is not before.get(sid):
                (results / f"{sid}.json").write_text(json.dumps({"stage": sid, **entry}, indent=2, sort_keys=True))
        for path, data in ((state_path, state), (jobs_path, jobs)):
            tmp = path.with_suffix(".reconcile.tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
            tmp.replace(path)
print("APPLIED" if apply else "DRY RUN: nothing written (add --apply)")
