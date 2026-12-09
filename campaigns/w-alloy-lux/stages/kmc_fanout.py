#!/usr/bin/env python3
"""Prepare independent KMC replica configs and deterministically reduce their summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def prepare(template: Path, output: Path, network: Path, initial_state: str, policy: dict) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty KMC replica root: {output}")
    base = yaml.safe_load(template.read_text())
    temperatures = policy["temperatures_K"]
    replicas = int(policy["replicas_per_temperature"])
    output.mkdir(parents=True, exist_ok=True)
    configs = output / "configs"
    configs.mkdir()
    entries = []
    index = 0
    for temp_index, temperature in enumerate(temperatures):
        for replica in range(replicas):
            seed = int(policy["seed_base"]) + temp_index * replicas + replica
            name = f"T{temperature:g}-r{replica:03d}"
            run_dir = output / name
            cfg = dict(base)
            cfg.update(
                network=str(network.resolve()),
                initial_state=initial_state,
                temperatures_K=[temperature],
                n_trajectories=int(policy["trajectories_per_replica"]),
                seeds=[seed],
                horizon_s=float(policy["horizon_s"]),
                max_events=int(policy["max_events"]),
                require="exploratory",
            )
            cfg_path = configs / f"{name}.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            entries.append(
                {
                    "index": index,
                    "name": name,
                    "temperature_K": temperature,
                    "replica": replica,
                    "seed": seed,
                    "config": str(cfg_path.resolve()),
                    "out_dir": str(run_dir),
                }
            )
            index += 1
    (output / "replicas.json").write_text(
        json.dumps(
            {
                "schema": "w-alloy-kmc-replicas.v1",
                "temperatures_K": temperatures,
                "replicas_per_temperature": replicas,
                "trajectories_per_replica": int(policy["trajectories_per_replica"]),
                "max_concurrent_replicas": int(policy["max_concurrent_replicas"]),
                "network": str(network.resolve()),
                "initial_state": initial_state,
                "replicas": entries,
            },
            indent=2,
        )
        + "\n"
    )


def entry(root: Path, index: int) -> dict:
    entries = json.loads((root / "replicas.json").read_text())["replicas"]
    if not 0 <= index < len(entries):
        raise ValueError(f"array index {index} outside 0..{len(entries) - 1}")
    return entries[index]


def reduce(root: Path) -> None:
    manifest = json.loads((root / "replicas.json").read_text())
    incomplete = [
        item["name"]
        for item in manifest["replicas"]
        if not (root / "status" / f"{item['name']}.complete").is_file()
    ]
    if incomplete:
        raise RuntimeError("KMC replicas incomplete or failed: " + ", ".join(incomplete))
    by_temperature: dict[str, list[dict]] = {}
    for item in manifest["replicas"]:
        summary_path = Path(item["out_dir"]) / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"missing KMC summary: {summary_path}")
        summary = json.loads(summary_path.read_text())
        row = summary["temperatures"][0]
        ensembles = [json.loads((Path(item["out_dir"]) / name).read_text()) for name in row["files"]]
        key = str(item["temperature_K"])
        by_temperature.setdefault(key, []).append(
            {
                "replica": item["replica"],
                "seed": item["seed"],
                "n_trajectories": row["n_trajectories"],
                "n_absorbed": row["n_absorbed"],
                "censored_fraction": 1 - row["n_absorbed"] / row["n_trajectories"],
                "mean_events": sum(x["mean_events"] * x["n_trajectories"] for x in ensembles)
                / max(row["n_trajectories"], 1),
                "mean_first_passage_s": row["mean_first_passage_s"],
                "termination_counts": [x["terminations"] for x in ensembles],
                "warnings": [warning for x in ensembles for warning in x["warnings"]],
                "summary": str(summary_path),
            }
        )
    temperatures = []
    for temperature in manifest["temperatures_K"]:
        rows = by_temperature[str(temperature)]
        trajectories = sum(row["n_trajectories"] for row in rows)
        absorbed = sum(row["n_absorbed"] for row in rows)
        temperatures.append(
            {
                "temperature_K": temperature,
                "replica_count": len(rows),
                "n_trajectories": trajectories,
                "n_absorbed": absorbed,
                "censored_fraction": 1 - absorbed / trajectories if trajectories else None,
                "mean_events": sum(row["mean_events"] * row["n_trajectories"] for row in rows)
                / trajectories
                if trajectories
                else None,
                "mean_first_passage_s": (
                    sum(row["mean_first_passage_s"] * row["n_absorbed"] for row in rows if row["mean_first_passage_s"] is not None)
                    / absorbed
                    if absorbed
                    else None
                ),
                "replicas": rows,
            }
        )
    result = {
        "schema": "w-alloy-kmc-monitor.v1",
        "status": "exploratory",
        "network": manifest["network"],
        "initial_state": manifest["initial_state"],
        "temperatures": temperatures,
        "llm_control": False,
        "interpretation": "Descriptive monitoring only; no simulation rates, events, or stopping criteria were changed.",
    }
    destination = root / "monitor-summary.json"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite KMC monitor report: {destination}")
    destination.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"wrote deterministic KMC monitor: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("template", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("network", type=Path)
    prep.add_argument("initial_state")
    prep.add_argument("policy", type=Path)
    get = sub.add_parser("entry")
    get.add_argument("root", type=Path)
    get.add_argument("index", type=int)
    red = sub.add_parser("reduce")
    red.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.template, args.output, args.network, args.initial_state, yaml.safe_load(args.policy.read_text()))
    elif args.command == "entry":
        print(json.dumps(entry(args.root, args.index)))
    else:
        reduce(args.root)


if __name__ == "__main__":
    main()