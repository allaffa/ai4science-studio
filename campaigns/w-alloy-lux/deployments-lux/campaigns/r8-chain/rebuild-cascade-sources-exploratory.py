#!/usr/bin/env python3
"""Rebuild one cascade report's source table with an explicit lower exploratory bin minimum."""

import json
import sys
from pathlib import Path

import yaml
from matsim_agents.workflows.radiation.integrated import DisplacementSpectrum
from matsim_agents.workflows.radiation.source_terms import (
    CascadeSourceSpec,
    build_cascade_sources,
)

report_path = Path(sys.argv[1])
spectrum_path = Path(sys.argv[2])
config_path = Path(sys.argv[3])
report = json.loads(report_path.read_text())
config = yaml.safe_load(config_path.read_text())
cascade_spec = CascadeSourceSpec.model_validate(config["cascade_sources"])
source = DisplacementSpectrum.model_validate_json(spectrum_path.read_text()).spectrum
task_paths = sorted((report_path.parent / "tasks").glob("task-*.json"))
records = [json.loads(path.read_text()) for path in task_paths]
report["cascade_sources"] = build_cascade_sources(
    source,
    records,
    cascade_spec,
    temperature_K=300.0,
    cascade_provenance=(
        f"cascade execution fingerprint {report['execution_fingerprint']}; "
        f"exploratory minimum_bin_realizations={cascade_spec.minimum_bin_realizations}"
    ),
    tasks_dir=report_path.parent / "tasks",
)
report.setdefault("caveats", []).append(
    "cascade_sources rebuilt for r8 exploratory continuation with minimum_bin_realizations=2; "
    "the original 10-realization report is preserved beside this file"
)
report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
print(json.dumps(report["cascade_sources"], indent=2)[:2000])
