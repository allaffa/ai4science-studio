#!/usr/bin/env python3
"""Coordinate disjoint LLM-proposed fine-tune trials and select the validation-loss winner."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any

import yaml


SYSTEM = """You are an HPO agent for a W-Ta-Cr-V-Hf-Mo HydraGNN fine-tune.
Return exactly one JSON object: {\"learning_rate\": number, \"batch_size\": integer,
\"rationale\": string, \"diagnosis\": string, \"assessment\": string}. Only choose values inside the supplied bounds. Do not change
the model architecture, data, validation split, readout, optimizer family, or physics.
Review your own previous trial report, stop reason, validation trajectory, and learning-rate
trajectory before proposing the next trial. Diagnose the previous run and assess its measured
performance; for the first trial, state that there is no prior run to diagnose.
Do not claim a trial is good based on your rationale; measured held-out validation loss
is the selection criterion. The dataset and all previous trial artifacts are read-only.
"""


def _safe_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _reserve_proposal(root: Path, trial_id: str, proposal: dict, bounds: dict) -> dict:
    """Serialize the shared parameter registry and reserve a unique point atomically."""
    registry = root / "proposal-registry.json"
    lock_path = root / "proposal-registry.lock"
    root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        current = json.loads(registry.read_text()) if registry.exists() else {"trials": {}}
        used = {
            (float(item["learning_rate"]), int(item["batch_size"]))
            for item in current["trials"].values()
        }
        candidate = dict(proposal)
        pair = (float(candidate["learning_rate"]), int(candidate["batch_size"]))
        attempt = 0
        while pair in used:
            attempt += 1
            if attempt > 1000:
                raise RuntimeError("unable to reserve a unique HPO parameter pair")
            candidate = _fallback(
                int(re.search(r"agent-(\d+)", trial_id).group(1)),
                attempt + len(current["trials"]),
                bounds,
            )
            pair = (float(candidate["learning_rate"]), int(candidate["batch_size"]))
        current["trials"][trial_id] = {
            "learning_rate": candidate["learning_rate"],
            "batch_size": candidate["batch_size"],
        }
        _safe_json(registry, current)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return candidate


def _load_campaign(path: Path) -> tuple[dict, dict]:
    campaign = yaml.safe_load(path.read_text())
    return campaign, campaign["active_learning"]["hpo"]


def _ask_agent(agent_dir: Path, slot: int, bounds: dict, previous: dict | None) -> dict:
    import requests

    endpoint = os.environ["MATSIM_VLLM_BASE_URL"].rstrip("/") + "/chat/completions"
    model = os.environ["MATSIM_LLM_MODEL"]
    api_key = os.environ.get("MATSIM_VLLM_API_KEY", "EMPTY")
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "agent_id": agent_dir.name,
                        "trial_slot": slot,
                        "bounds": bounds,
                        "previous_trial_report": previous,
                        "task": "Propose the next fine-tuning trial. Return JSON only.",
                    },
                    sort_keys=True,
                ),
            },
        ],
        "response_format": {"type": "json_object"},
    }
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=float(os.environ.get("MATSIM_VLLM_TIMEOUT_SECONDS", "600")),
    )
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"]
    result = json.loads(text)
    required = {"learning_rate", "batch_size", "rationale", "diagnosis", "assessment"}
    if set(result) != required:
        raise ValueError(f"agent {agent_dir.name} must return exactly {sorted(required)}")
    lr = float(result["learning_rate"])
    batch = int(result["batch_size"])
    lr_bounds = bounds["learning_rate"]
    batch_bounds = bounds["batch_size"]
    if not lr_bounds[0] <= lr <= lr_bounds[1]:
        raise ValueError(f"agent {agent_dir.name} proposed out-of-bounds learning rate {lr}")
    if not batch_bounds[0] <= batch <= batch_bounds[1]:
        raise ValueError(f"agent {agent_dir.name} proposed out-of-bounds batch size {batch}")
    return {
        "learning_rate": lr,
        "batch_size": batch,
        "rationale": str(result["rationale"]),
        "diagnosis": str(result["diagnosis"]),
        "assessment": str(result["assessment"]),
    }


def _fallback(agent_index: int, slot: int, bounds: dict) -> dict:
    """Deterministic bounded proposals keep execution moving if the LLM is unavailable."""
    lo, hi = bounds["learning_rate"]
    lr = math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * ((agent_index + slot) % 4) / 3)
    blo, bhi = bounds["batch_size"]
    batches = sorted({int(blo), int((blo + bhi) // 2), int(bhi)})
    return {
        "learning_rate": lr,
        "batch_size": batches[(agent_index + slot) % len(batches)],
        "rationale": "Deterministic bounded fallback because the configured LLM proposal failed.",
        "diagnosis": "Previous trial diagnosis unavailable for the fallback proposal.",
        "assessment": "Use measured validation loss for objective selection.",
    }


def _run_trial(trial: dict, output_dir: Path, data_dir: Path, references: Path, hpo: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=False)
    cmd = [
        os.environ["MATSIM_PY"],
        "-m",
        "matsim_agents.backends.mlip.training.finetune_hydragnn_newhead",
        "--dataset",
        str(data_dir / "labelled.extxyz"),
        "--validation-dataset",
        str(data_dir / "validation.extxyz"),
        "--elemental-reference-manifest",
        str(references),
        "--energy-labels",
        "formation",
        "--readout",
        "node_sum",
        "--strategy",
        "unfrozen",
        "--gfm-logdir",
        trial["gfm_logdir"],
        "--output-dir",
        str(output_dir / "model"),
        "--epochs",
        str(hpo["training"]["max_epochs"]),
        "--early-stopping-patience",
        str(hpo["training"]["early_stopping"]["patience"]),
        "--early-stopping-min-delta",
        str(hpo["training"]["early_stopping"]["min_delta"]),
        "--plateau-factor",
        str(hpo["training"].get("plateau_factor", 0.5)),
        "--plateau-patience",
        str(hpo["training"].get("plateau_patience", 4)),
        "--lr",
        str(trial["learning_rate"]),
        "--batch-size",
        str(trial["batch_size"]),
        "--seed",
        str(trial["seed"]),
        "--magnetic-cutoff",
        str(hpo.get("magnetic_cutoff_A", 4.5)),
        "--magnetic-elements",
        *hpo.get("magnetic_elements", ["Cr"]),
        "--magnetic-moment-head",
        "--magnetic-induced-moments",
        "--moment-size-weight",
        str(hpo.get("moment_size_weight", 1.0)),
        "--spin",
        "1.0",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{env['MATSIM_AGENTS_REPO']}/src:{env.get('PYTHONPATH', '')}"
    launcher = os.environ.get("HPO_TRIAL_LAUNCHER")
    if launcher:
        cmd = [launcher, *cmd]
    else:
        cmd = ["srun", "--ntasks=1", "--gpus=1", "--exact", *cmd]
    result = subprocess.run(
        cmd,
        cwd=env["MATSIM_AGENTS_REPO"],
        env=env,
        text=True,
        capture_output=True,
    )
    (output_dir / "train.log").write_text(result.stdout + "\n" + result.stderr)
    report_path = output_dir / "model" / "cost.json"
    if result.returncode != 0 or not report_path.is_file():
        return {**trial, "status": "failed", "returncode": result.returncode, "report": str(report_path)}
    report = json.loads(report_path.read_text())
    extra = report.get("extra", {})
    validation_loss = extra.get("best_validation_loss")
    if not isinstance(validation_loss, (int, float)) or not math.isfinite(validation_loss):
        raise ValueError(f"trial {trial['trial_id']} has no finite best_validation_loss in {report_path}")
    return {
        **trial,
        "status": "complete",
        "validation_loss": validation_loss,
        "stop_reason": extra.get("stop_reason"),
        "best_epoch": extra.get("best_epoch"),
        "epochs_completed": extra.get("epochs_completed"),
        "validation_history": extra.get("validation_history"),
        "learning_rate_history": extra.get("learning_rate_history"),
        "model_dir": str(report_path.parent),
        "report": str(report_path),
    }


def run_agent(
    root: Path,
    campaign_path: Path,
    data_dir: Path,
    references: Path,
    agent_index: int,
    reservation_bounds: dict | None = None,
) -> None:
    campaign = yaml.safe_load(campaign_path.read_text())
    hpo = campaign["active_learning"]["hpo"]
    bindings = campaign.get("llm") or {}
    hpo_binding = (bindings.get("stages") or {}).get("hpo") or (bindings.get("roles") or {}).get("hpo")
    if hpo_binding != "muse-spark":
        raise ValueError(f"campaign must bind HPO agents to muse-spark, got {hpo_binding!r}")
    actual_model = os.environ.get("MATSIM_LLM_MODEL")
    if actual_model != "muse-spark":
        raise ValueError(
            "HPO agents must use the muse-spark model; refusing environment model "
            f"{actual_model!r}"
        )
    if not (data_dir / "labelled.extxyz").is_file() or not (data_dir / "validation.extxyz").is_file():
        raise FileNotFoundError("collected labelled.extxyz and validation.extxyz are required")
    if not (0 <= agent_index < int(hpo["agent_replicas"])):
        raise ValueError(f"agent index {agent_index} outside declared replica range")
    root.mkdir(parents=True, exist_ok=True)
    agents_root = root / "agents"
    agent_id = f"agent-{agent_index:02d}"
    agent_dir = agents_root / agent_id
    agent_dir.mkdir(parents=True, exist_ok=True)
    bounds = hpo["bounds"]
    gfm_logdir = os.environ["HPO_GFM_LOGDIR"]
    own_records = []
    for slot in range(int(hpo["trials_per_agent"])):
        prior_path = agent_dir / f"result-{slot - 1:02d}.json" if slot else None
        previous = json.loads(prior_path.read_text()) if prior_path and prior_path.is_file() else None
        try:
            proposal = _ask_agent(agent_dir, slot, bounds, previous)
        except Exception as error:
            proposal = _fallback(agent_index, slot, bounds)
            proposal["llm_error"] = f"{type(error).__name__}: {error}"
        trial_id = f"{agent_id}-trial-{slot:02d}"
        trial_id = f"{agent_id}-trial-{slot:02d}"
        proposal = _reserve_proposal(root, trial_id, proposal, bounds)
        trial = {
            **proposal,
            "trial_id": trial_id,
            "agent_id": agent_id,
            "slot": slot,
            "seed": int(hpo.get("seed_base", 86000)) + agent_index * int(hpo["trials_per_agent"]) + slot,
            "gfm_logdir": gfm_logdir,
        }
        _safe_json(agent_dir / f"proposal-{slot:02d}.json", trial)
        try:
            result = _run_trial(trial, root / "trials" / trial_id, data_dir, references, hpo)
        except Exception as error:
            result = {**trial, "status": "failed", "error": f"{type(error).__name__}: {error}"}
        own_records.append(result)
        _safe_json(agent_dir / f"result-{slot:02d}.json", result)
        _safe_json(root / "trials" / trial_id / "result.json", result)
    _safe_json(agent_dir / "complete.json", {"agent_id": agent_id, "trials": [r["trial_id"] for r in own_records]})


def reduce(root: Path, campaign_path: Path) -> None:
    campaign = yaml.safe_load(campaign_path.read_text())
    hpo = campaign["active_learning"]["hpo"]
    agents_root = root / "agents"
    missing_agents = [
        f"agent-{i:02d}"
        for i in range(int(hpo["agent_replicas"]))
        if not (agents_root / f"agent-{i:02d}" / "complete.json").is_file()
    ]
    if missing_agents:
        raise RuntimeError("HPO agents incomplete: " + ", ".join(missing_agents))
    records = []
    for i in range(int(hpo["agent_replicas"])):
        agent_dir = agents_root / f"agent-{i:02d}"
        for slot in range(int(hpo["trials_per_agent"])):
            records.append(json.loads((agent_dir / f"result-{slot:02d}.json").read_text()))
    completed = [r for r in records if r["status"] == "complete"]
    if not completed:
        raise RuntimeError("all HPO trials failed; no model can be selected")
    winner = min(completed, key=lambda row: (row["validation_loss"], row["trial_id"]))
    selected = {
        "schema": "w-alloy-hpo-selection.v1",
        "selection_metric": "validation_loss",
        "selected_trial": winner["trial_id"],
        "validation_loss": winner["validation_loss"],
        "stop_reason": winner["stop_reason"],
        "model_dir": winner["model_dir"],
        "trials": [r["trial_id"] for r in records],
        "failed_trials": [r["trial_id"] for r in records if r["status"] != "complete"],
    }
    _safe_json(root / "hpo-selection.json", selected)
    handoff = root / "winner.env"
    if handoff.exists():
        raise FileExistsError(f"refusing to overwrite HPO winner handoff: {handoff}")
    handoff.write_text(
        f"export MATSIM_HYDRAGNN_LOGDIR={shlex.quote(winner['model_dir'])}\n"
        "export MATSIM_HYDRAGNN_CHECKPOINT=ft_model.pk\n"
        f"export MATSIM_FT_DATA={shlex.quote(os.environ['HPO_DATA_DIR'])}\n"
    )
    print(f"selected {winner['trial_id']} with validation loss {winner['validation_loss']:.8g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    agent = subparsers.add_parser("agent")
    agent.add_argument("--root", type=Path, required=True)
    agent.add_argument("--campaign", type=Path, required=True)
    agent.add_argument("--data", type=Path, required=True)
    agent.add_argument("--references", type=Path, required=True)
    agent.add_argument("--agent-index", type=int, required=True)
    reducer = subparsers.add_parser("reduce")
    reducer.add_argument("--root", type=Path, required=True)
    reducer.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "agent":
        run_agent(args.root, args.campaign, args.data, args.references, args.agent_index)
    else:
        reduce(args.root, args.campaign)


if __name__ == "__main__":
    main()