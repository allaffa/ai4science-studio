"""Training set with every labelled frame once: no repeats, no test frames.

  python build_training_set.py --base train.extxyz --add round.labelled.extxyz ... --exclude test.extxyz ... --out DIR

Refuses frames of --exclude, by frame id or by geometry. One calculation stored under two names is kept once.
Owner rule (2026-12-23): a deployable model may see a frame fewer than 200 times (entries x epochs).
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase.io import read, write


def same_geometry(a, b, tol=2e-3):
    if a.get_chemical_symbols() != b.get_chemical_symbols() or np.abs(a.cell.array - b.cell.array).max() > tol:
        return False
    d = a.get_scaled_positions() - b.get_scaled_positions()
    return np.abs((d - np.round(d)) @ a.cell.array).max() < tol


def moments(a):
    return np.abs(a.get_magnetic_moments()) if "magmoms" in a.calc.results else np.zeros(len(a))


def same_labels(a, b):
    return (abs(a.get_potential_energy() - b.get_potential_energy()) / len(a) < 2e-4
            and np.abs(a.get_forces() - b.get_forces()).max() < 2e-3 and np.abs(moments(a) - moments(b)).max() < 0.05)


def merge(frames, excluded):
    """(kept frames, [dropped id, id it repeats]); raises when a test frame is among them."""
    test_ids, tests = {a.info["frame_id"] for a in excluded}, defaultdict(list)
    for a in excluded:
        tests[a.get_chemical_formula()].append(a)
    kept, ids, dropped, leaks = defaultdict(list), set(), [], []
    out = []
    for a in frames:
        fid, formula = a.info["frame_id"], a.get_chemical_formula()
        if fid in test_ids or any(same_geometry(a, b) for b in tests[formula]):
            leaks.append(fid)
            continue
        if not np.isfinite(a.get_forces()).all():
            raise ValueError(f"{fid}: forces are not finite")
        twin = fid if fid in ids else next(
            (b.info["frame_id"] for b in kept[formula] if same_geometry(a, b) and same_labels(a, b)), None)
        if twin is not None:
            dropped.append([fid, twin])
            continue
        ids.add(fid)
        kept[formula].append(a)
        out.append(a)
    if leaks:
        raise ValueError(f"{len(leaks)} test frames in the training data: {leaks[:5]}")
    return out, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--add", type=Path, nargs="*", default=[])
    ap.add_argument("--exclude", type=Path, nargs="+", required=True, help="every test and validation set")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sources = [args.base, *args.add]
    frames, dropped = merge([a for p in sources for a in read(p, index=":")], [a for p in args.exclude for a in read(p, index=":")])
    args.out.mkdir(parents=True)
    train = args.out / "train.extxyz"
    write(train, frames, format="extxyz")
    sidecar = args.base.with_name(args.base.name + ".manifest.json")
    record = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    record.update(path=str(train.resolve()), sha256=hashlib.sha256(train.read_bytes()).hexdigest(), augmentation={
        "rule": "every frame once per epoch", "sources": [str(p) for p in sources], "excluded": [str(p) for p in args.exclude], "dropped": dropped})
    train.with_name("train.extxyz.manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{len(frames)} unique frames, {len(dropped)} repeats dropped")


if __name__ == "__main__":
    main()
