"""Round 3: hot bcc Ti/Hf, Ti/Hf SIAs, very close W pairs, and AFM Cr close pairs and dumbbells.

The frame groups directly target the r8 failures: the bcc Hf cell loses order, a Ti-Ti dumbbell
blows up, W displacement thresholds are too low, and with AFM moments a Cr dumbbell collapses to
a 0.72 A pair (no short-range repulsion) and its MD explodes. Cr frames start AFM on the two bcc
sublattices; an inserted atom starts on the sign of the site it splits. All labels remain DFT; no
model proposed or relaxed these geometries.

    python build_targeted.py frames OUT

WORK is unused (kept for the same DFT round interface as the other builders). The 4^3 bcc host
has 54 atoms for hot/close-pair frames and 55 atoms after inserting an SIA. A fixed master seed
makes the round reproducible.
"""

import json
import os
import sys
from collections import Counter
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0
from ase import Atom
from ase.io import write

f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(2.93664, 4.65193), 4)
PER_JOB = 4
MASTER = f0.MASTER_SEED
AXES = {
    "100": np.array([1.0, 0.0, 0.0]),
    "110": np.array([1.0, 1.0, 0.0]),
    "111": np.array([1.0, 1.0, 1.0]),
}
HOT = {
    "Ti": (1000.0, 1300.0, 1600.0, 1900.0),
    "Hf": (1500.0, 1850.0, 2200.0, 2450.0),
}


def composition(symbols):
    c = Counter(symbols)
    g = reduce(gcd, c.values())
    return "".join(f"{e}{n // g}" for e, n in sorted(c.items()))


def host(r, element):
    key = r.element(element, "bcc")
    atoms, a, info = r.structures[key]
    return key, atoms.copy(), float(a), info


def thermal_displacements(atoms, temperature, rng):
    # Constant cell for labels; displacement magnitude scales as sqrt(T), checked against a 1.5 A maximum.
    sigma = 0.0020 * np.sqrt(temperature)
    b = atoms.copy()
    b.positions += rng.normal(0.0, sigma, b.positions.shape)
    assert np.linalg.norm(b.positions - atoms.positions, axis=1).max() < 1.5
    return b


def sia(atoms, element, direction, distance, rng):
    b = atoms.copy()
    centre = b.cell.sum(axis=0) / 2
    i = int(np.argmin(np.linalg.norm(b.positions - centre, axis=1)))
    unit = direction / np.linalg.norm(direction)
    point = b.positions[i].copy()
    b.positions[i] = point - unit * distance / 2
    b.append(Atom(element, position=point + unit * distance / 2))
    b.positions += rng.normal(0.0, 0.025, b.positions.shape)
    d = b.get_all_distances(mic=True) + 99.0 * np.eye(len(b))
    assert d.min() > 0.6
    return b


def close_pair(atoms, direction, distance, rng):
    b = atoms.copy()
    centre = b.cell.sum(axis=0) / 2
    i = int(np.argmin(np.linalg.norm(b.positions - centre, axis=1)))
    u = direction / np.linalg.norm(direction)
    # nearest site along the requested direction: along <111> the next-nearest one is aligned too, and
    # pairing with it puts the pair on top of the atom between them
    ds = b.get_distances(i, range(len(b)), mic=True, vector=True)
    norms = np.linalg.norm(ds, axis=1) + 1e-12
    cos = np.where((np.arange(len(b)) != i) & (ds @ u > 0), ds @ u / norms, -1)
    j = int(np.argmin(np.where(cos > cos.max() - 1e-6, norms, np.inf)))
    p = b.positions[i].copy() + b.get_distance(i, j, mic=True, vector=True) / 2
    b.positions[i] = p - u * distance / 2
    b.positions[j] = p + u * distance / 2
    b.positions += rng.normal(0.0, 0.02, b.positions.shape)
    return b


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "frames":
        raise SystemExit("usage: build_targeted.py frames OUT")
    out = Path(sys.argv[2]).resolve()
    r = f0.Round(MASTER)
    frames = []

    def add(atoms, kind, variant, group, test, ordering, a, mag="nm", start=None):
        atoms.calc = None
        atoms.info = {}
        for name in set(atoms.arrays) - {"numbers", "positions"}:
            del atoms.arrays[name]
        key = f"targeted-{len(frames):03d}-{kind}-{variant}"
        r.structures[key] = (
            atoms,
            None,
            {"ordering": ordering, "lattice": "bcc", "a_A": a},
        )
        fid = r.add(
            "3-targeted",
            "md" if kind == "hot" else "def",
            key,
            variant,
            mag,
            start=start,
            training=not test,
            extra={"group": group, "kind": kind},
        )
        frames.append((fid, variant))

    for element, temperatures in HOT.items():
        parent, atoms, a, info = host(r, element)
        for temperature in temperatures:
            for seed in range(3):
                rng = r.rng(parent, "targeted-hot", int(temperature), seed)
                b = thermal_displacements(atoms, temperature, rng)
                add(
                    b,
                    "hot",
                    f"hot-bcc-{element.lower()}-t{temperature:.0f}-s{seed}",
                    element,
                    seed == 2,
                    info["ordering"],
                    a,
                )

        for axis, direction in AXES.items():
            for distance in (1.2, 1.5, 1.8):
                for seed in range(2):
                    rng = r.rng(
                        parent, "targeted-sia", axis, f"d{int(distance * 10)}", seed
                    )
                    b = sia(atoms, element, direction, distance, rng)
                    add(
                        b,
                        "sia",
                        f"sia-{element.lower()}-{axis}-d{int(distance * 10)}-s{seed}",
                        element,
                        seed == 1,
                        info["ordering"],
                        a,
                    )

    parent, atoms, a, info = host(r, "W")
    for axis, direction in {k: AXES[k] for k in ("110", "111")}.items():
        for distance in (0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1):
            rng = r.rng(parent, "targeted-close-W", axis, f"d{int(distance * 10)}")
            b = close_pair(atoms, direction, distance, rng)
            add(
                b,
                "close",
                f"close-w-{axis}-d{int(distance * 10)}",
                "W",
                distance in (1.1, 1.9),
                info["ordering"],
                a,
            )

    parent, atoms, a, info = host(r, "Cr")
    afm = f0.start_moments(atoms, a, "afm")
    for axis, direction in {k: AXES[k] for k in ("110", "111")}.items():
        for distance in (0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1):
            rng = r.rng(parent, "targeted-close-Cr", axis, f"d{int(distance * 10)}")
            b = close_pair(atoms, direction, distance, rng)
            add(b, "close", f"close-cr-{axis}-d{int(distance * 10)}", "Cr", distance in (1.1, 1.9),
                info["ordering"], a, "afm", afm)
    centre = int(np.argmin(np.linalg.norm(atoms.positions - atoms.cell.sum(axis=0) / 2, axis=1)))
    for axis, direction in AXES.items():
        for distance in (0.8, 1.0, 1.2, 1.5):
            rng = r.rng(parent, "targeted-sia-Cr", axis, f"d{int(distance * 10)}")
            b = sia(atoms, "Cr", direction, distance, rng)
            add(b, "sia", f"sia-cr-{axis}-d{int(distance * 10)}", "Cr", distance == 1.0,
                info["ordering"], a, "afm", np.append(afm, afm[centre]))

    clash = set(r.meta) & f0.other_round_ids(out)
    assert not clash, sorted(clash)[:5]
    assert len(frames) == 104
    roundtrip = f0._roundtrip([atoms for _, atoms in r.frames])
    for atoms in roundtrip:
        fid = atoms.info["frame_id"]
        r.meta[fid].update(structure_sha256=f0.nq.structure_fingerprint(atoms))
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    write(out / "structures.extxyz", roundtrip, format="extxyz")
    split = {
        state: [
            fid
            for fid, meta in r.meta.items()
            if meta["training"] == (state == "train")
        ]
        for state in ("train", "test")
    }
    for state, ids in split.items():
        (out / f"frames-{state}.txt").write_text("".join(f"{fid}\n" for fid in ids))
    ids = split["train"] + split["test"]
    n_jobs = -(-len(ids) // PER_JOB)
    for i in range(n_jobs):
        (out / f"frames-{i:02d}.txt").write_text(
            "".join(f"{fid}\n" for fid in ids[i::n_jobs])
        )
    pilot_rules = (
        ("hot", "Ti", 2),
        ("hot", "Hf", 2),
        ("sia", "Ti", 1),
        ("sia", "Hf", 1),
        ("close", "W", 2),
    )
    pilot = []
    for kind, group, count in pilot_rules:
        pilot += [
            fid
            for fid in ids
            if r.meta[fid]["kind"] == kind and r.meta[fid]["group"] == group
        ][:count]
    (out / "frames-pilot.txt").write_text("".join(f"{fid}\n" for fid in pilot))
    manifest = {
        "schema": "matsim-finetune-round/1",
        "round": 3,
        "status": "ready for DFT pilot then full round",
        "generator": "build_targeted.py",
        "generator_commit": f0._git_commit(),
        "master_seed": MASTER,
        "frames": r.meta,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, default=lambda value: value.item()) + "\n"
    )
    (out / "build_targeted.py").write_text(Path(__file__).read_text())
    print(
        len(frames),
        "frames in",
        n_jobs,
        "jobs; split",
        {k: len(v) for k, v in split.items()},
        "kinds",
        dict(Counter(r.meta[fid]["kind"] for fid in r.meta)),
    )


if __name__ == "__main__":
    main()
