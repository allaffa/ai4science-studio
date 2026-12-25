"""Errors of trained models on fixed DFT sets: score_models.py --config eval.yaml --set NAME=frames.extxyz ... NAME=MODEL_DIR ...

Prints one JSON line per model. For every set: force MAE (eV/A, all components), the same relative to the mean absolute DFT
force, and energy MAE after the mean shift (meV/atom). --config is an MLIP config whose logdir is replaced.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import yaml
from ase.io import read

warnings.filterwarnings("ignore")
from matsim_agents.backends.mlip.calculator import make_mlip_calculator  # noqa: E402
from matsim_agents.core.magnetic_labels import evaluation_probe  # noqa: E402


def score(calc, frames):
    err, ref, de, group = [], [], [], {}
    for a in frames:
        p = evaluation_probe(a)
        p.set_constraint()
        p.calc = calc
        t = a.get_forces(apply_constraint=False)
        e = np.abs(p.get_forces() - t)
        err.append(e.ravel())
        ref.append(np.abs(t).ravel())
        de.append((p.get_potential_energy() - a.get_potential_energy()) / len(a))
        if "temperature_K" in a.info:
            g = group.setdefault((a.get_chemical_formula(), float(a.info["temperature_K"])), [[], []])
            g[0].append(e.mean())
            g[1].append(np.abs(t).mean())
    mae, scale = np.concatenate(err).mean(), np.concatenate(ref).mean()
    out = {"force_mae": float(mae), "force_rel": float(mae / scale), "energy_mae_meV": float(1000 * np.abs(np.array(de) - np.mean(de)).mean()), "frames": len(frames)}
    if group:
        rel = [np.mean(e) / np.mean(r) for e, r in group.values()]
        out.update(group_rel_mean=float(np.mean(rel)), group_rel_max=float(np.max(rel)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--set", action="append", required=True, metavar="NAME=FRAMES")
    ap.add_argument("models", nargs="+", metavar="NAME=MODEL_DIR")
    args = ap.parse_args()
    base = yaml.safe_load(args.config.read_text())["mlip"]
    sets = {n: read(p, index=":") for n, p in (s.split("=", 1) for s in args.set)}
    for spec in args.models:
        name, logdir = spec.split("=", 1)
        meta = json.loads((Path(logdir) / "newhead.json").read_text())
        calc = make_mlip_calculator({**base, "logdir": logdir, "max_neighbours": meta["max_neighbours"]})
        sha = hashlib.sha256((Path(logdir) / "ft_model.pk").read_bytes()).hexdigest()
        print(json.dumps({"name": name, "sha256": sha, **{k: score(calc, v) for k, v in sets.items()}}), flush=True)


if __name__ == "__main__":
    main()
