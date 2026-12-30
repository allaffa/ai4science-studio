"""Run a manual climbing-image stage after a completed no-CI QE NEB and ingest its result."""

import sys
from pathlib import Path

from matsim_agents.backends.dft.qe_neb import QENebConfig
from matsim_agents.backends.dft.qe_neb_stages import (
    derive_stage_config,
    load_history,
    prepare_stage,
    run_stage,
)
from matsim_agents.science.neb.serialization import read_pathway
from matsim_agents.workflows.neb.workflow import ingest_neb_results


def main():
    root = Path(sys.argv[1]).resolve()
    workdir = root / "qe"
    history = load_history(workdir)
    if not history.stages:
        raise SystemExit(f"{root}: no completed initial NEB stage")
    if len(history.stages) == 1:
        base = QENebConfig.model_validate(history.stages[0].config)
        config = derive_stage_config(base, "ci", nstep_path=int(sys.argv[2]))
        prepare_stage(config, read_pathway(root / "pathway").images, kind="ci")
        history = load_history(workdir)
    latest = history.stages[-1]
    if latest.kind != "ci":
        raise SystemExit(f"{root}: latest stage is {latest.kind}, not ci")
    if latest.status == "prepared":
        done = run_stage(workdir)
    elif latest.status == "run":
        done = latest
    else:
        raise SystemExit(f"{root}: CI stage has unsupported status {latest.status}")
    outcome = ingest_neb_results(root)
    result = outcome.result
    print(f"stage {done.index}: {done.outcome}; result={result.state if result else 'none'}")


if __name__ == "__main__":
    main()
