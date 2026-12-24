"""Round 2: hydrogen and interstitials in 54-site bcc alloys, 12 frames per alloy.

  python build_alloy_defects.py relax <k> <n>       geometries of alloys k, k+n, ... with the MLIP
  python build_alloy_defects.py frames <round dir>  -> structures.extxyz, frames-{train,test}.txt, frames-NN.txt

WORK: work directory. MLIP_CONFIG: relaxation model. HOT_TEST: hot test extxyz; its compositions are never built.
The MLIP only proposes geometries, every label is DFT. The TEST alloys are held out with all their frames.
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
W = Path(os.environ["WORK"]).resolve()
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase import Atom  # noqa: E402
from ase.io import read, write  # noqa: E402

f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(2.93664, 4.65193), 4)
ALLOYS = [
    {"W": 43, "Ta": 11}, {"W": 43, "V": 11}, {"W": 43, "Mo": 11}, {"W": 43, "Ti": 11}, {"W": 30, "Ta": 12, "V": 12},
    {"W": 42, "Ta": 6, "Hf": 6}, {"W": 38, "V": 8, "Ti": 8}, {"W": 34, "Ta": 7, "Cr": 3, "V": 5, "Ti": 5},
    {"W": 24, "Ta": 10, "V": 10, "Mo": 10}, {"W": 27, "Ta": 9, "Cr": 6, "V": 6, "Ti": 6},
]  # fmt: skip
TEST = (6, 9)
DIRECTIONS = {"110": (1, 1, 0), "111": (1, 1, 1), "100": (1, 0, 0)}
PER_JOB = 4


def composition(symbols):
    c = Counter(symbols)
    g = reduce(gcd, c.values())
    return "".join(f"{e}{n // g}" for e, n in sorted(c.items()))


def closest(atoms):
    """Shortest distance by pair type: metal-metal, metal-H, H-H."""
    d = atoms.get_all_distances(mic=True) + 99 * np.eye(len(atoms))
    h = np.array(atoms.get_chemical_symbols()) == "H"
    return d[~h][:, ~h].min(), d[~h][:, h].min() if h.any() else 99, d[h][:, h].min() if h.any() else 99


def sane(atoms, metal=1.75):
    mm, mh, hh = closest(atoms)
    return mm > metal and mh > 1.4 and hh > 1.2


def relax(atoms, calc, fmax=0.05, steps=80):
    """Snapshots (atoms, max force) of a fixed-cell relaxation, up to the first unphysical geometry."""
    from ase.optimize import FIRE

    a, path = atoms.copy(), []
    a.calc = calc

    def keep():
        path.append((atoms.copy(), float(np.linalg.norm(a.get_forces(), axis=1).max())))
        path[-1][0].positions = a.positions.copy()

    opt = FIRE(a, logfile=None, maxstep=0.1)
    opt.attach(keep)
    opt.run(fmax=fmax, steps=steps)
    ok = next((i for i, (b, _) in enumerate(path) if i and not sane(b, 1.6)), len(path))
    return path[:ok]


def rattled(atoms, sigma, rng):
    for _ in range(50):
        a = atoms.copy()
        a.positions += rng.normal(0, sigma, a.positions.shape)
        if sane(a):
            return a
    raise SystemExit("no sane rattled geometry")


def geometries(k, r, calc):
    """The 12 (variant, atoms, note) of alloy k."""
    counts = ALLOYS[k]
    key = r.alloy(counts, "sqs", 1)
    host, a, _ = r.structures[key]
    host = host.copy()
    host.pbc = True
    rng = r.rng(key, "alloy-defects")
    els = sorted(counts, key=counts.get)
    sites = [int(i) for i in rng.permutation(len(host))]
    out = []
    for j, (name, v) in enumerate(DIRECTIONS.items()):
        v = np.array(v) / np.linalg.norm(v)
        half = 0.3 * a
        for i in (sites[j], *sites[10 + 5 * j : 15 + 5 * j]):
            b = host.copy()
            p = b.positions[i].copy()
            b.positions[i] = p - half * v
            b.append(Atom(els[(j + k) % len(els)], position=p + half * v))
            path = relax(b, calc)
            if path[-1][1] < 1 and sane(path[-1][0]):
                break
        else:
            raise SystemExit(f"alloy {k} sia{name}: no site relaxes, last at {path[-1][1]:.1f} eV/A")
        # One squeezed stage (max force below 8 or 3 eV/A in the model) and one near the minimum with thermal noise.
        target = (8.0, 3.0)[(j + k) % 2]
        stage = next((q for q in path[1:] if q[1] < target and sane(q[0])), path[-1])
        out.append((f"sia{name}-f{target:.0f}", stage[0], {"mlip_fmax": stage[1]}))
        sigma = (0.03, 0.06, 0.09)[(j + k) % 3]
        out.append((f"sia{name}-relaxed-r{round(1000 * sigma):03d}", rattled(path[-1][0], sigma, rng), {"mlip_fmax": path[-1][1]}))

    def with_h(base, positions):
        b = base.copy()
        for q in positions:
            b.append(Atom("H", position=q))
        return b

    def add(tag, b, sigma, relaxed):
        note = {}
        if relaxed:
            path = relax(b, calc)
            # The model can pull H atoms together; the unrelaxed sites are the better guess then.
            failed = path[-1][1] > 1 or not sane(path[-1][0])
            b, note = path[0][0] if failed else path[-1][0], {"mlip_fmax": path[-1][1], "mlip_relaxed": not failed}
        out.append((f"h-{tag}-r{round(1000 * sigma):03d}", rattled(b, sigma, rng), note))

    tet1, tet2, octa = np.array([0, 0.25, 0.5]) * a, np.array([0.25, 0, 0.5]) * a, np.array([0, 0.5, 0.5]) * a
    p = host.positions[sites[3:8]]
    add("tet", with_h(host, [p[0] + tet1]), 0.05, True)
    add("oct", with_h(host, [p[1] + octa]), 0.02, False)
    add("path", with_h(host, [p[2] + (1 - 0.1 * (3 + k % 5)) * tet1 + 0.1 * (3 + k % 5) * tet2]), 0.03, False)
    step = rng.normal(size=3)
    add("off", with_h(host, [p[3] + tet1 + 0.2 * step / np.linalg.norm(step)]), 0.05, False)
    faces = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]) * 0.42 * a
    vac = host.copy()
    del vac[sites[7]]
    n = 2 + k % 5
    add("vac1", with_h(vac, [p[4] + faces[k % 6]]), 0.05, True)
    add(f"vac{n}", with_h(vac, p[4] + faces[:n]), 0.05, True)
    return out


what = sys.argv[1]
r = f0.Round(f0.MASTER_SEED)
if what == "relax":
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config

    calc = make_mlip_calculator(load_mlip_config(Path(os.environ["MLIP_CONFIG"])))
    (W / "geometry").mkdir(parents=True, exist_ok=True)
    for k in range(int(sys.argv[2]), len(ALLOYS), int(sys.argv[3])):
        path = W / "geometry" / f"alloy-{k:02d}.extxyz"
        if path.exists():
            continue
        frames = []
        for variant, atoms, note in geometries(k, r, calc):
            atoms.calc = None
            atoms.info = {"variant": variant, **note}
            frames.append(atoms)
        write(path, frames, format="extxyz")
        print(path.name, [(a.info["variant"], round(a.info.get("mlip_fmax", -1), 2)) for a in frames], flush=True)
elif what == "frames":
    out = Path(sys.argv[2]).resolve()
    reserved = {composition(a.get_chemical_symbols()) for a in read(os.environ["HOT_TEST"], index=":")}
    extra = {}
    for k, counts in enumerate(ALLOYS):
        info = r.structures[r.alloy(counts, "sqs", 1)][2]
        for a in read(W / "geometry" / f"alloy-{k:02d}.extxyz", index=":"):
            note = dict(a.info)
            variant = note.pop("variant")
            assert composition(a.get_chemical_symbols()) not in reserved, (k, variant)
            b = a.copy()
            b.info = {}
            for name in set(b.arrays) - {"numbers", "positions"}:
                del b.arrays[name]
            assert sane(b), (k, variant, closest(b))
            key = f"alloydef-{k:02d}-{variant}"
            r.structures[key] = (b, None, {"ordering": info["ordering"], "lattice": "bcc", "a_A": info["a_A"]})
            fid = r.add("2-alloy-defects", "def", key, variant, "nm", training=k not in TEST, extra={"group": composition(f0._expand(counts))})
            extra[fid] = note
    clash = set(r.meta) & f0.other_round_ids(out)
    assert not clash, sorted(clash)[:5]
    frames = f0._roundtrip([a for _, a in r.frames])
    for a in frames:
        fid = a.info["frame_id"]
        r.meta[fid].update(extra[fid], structure_sha256=f0.nq.structure_fingerprint(a))
    assert len({m["structure_sha256"] for m in r.meta.values()}) == len(frames)
    (out / "jobs").mkdir(parents=True)
    write(out / "structures.extxyz", frames, format="extxyz")
    split = {s: [f for f, m in r.meta.items() if m["training"] == (s == "train")] for s in ("train", "test")}
    for s, ids in split.items():
        (out / f"frames-{s}.txt").write_text("".join(f"{f}\n" for f in ids))
    ids = split["train"] + split["test"]
    n_jobs = -(-len(ids) // PER_JOB)
    for j in range(n_jobs):
        (out / f"frames-{j:02d}.txt").write_text("".join(f"{f}\n" for f in ids[j::n_jobs]))
    (out / "manifest.json").write_text(json.dumps(
        {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "build_alloy_defects.py",
         "generator_commit": f0._git_commit(), "master_seed": f0.MASTER_SEED, "sampler": Path(os.environ["MLIP_CONFIG"]).read_text(),
         "frames": r.meta}, indent=1) + "\n")
    (out / "build_alloy_defects.py").write_text(Path(__file__).read_text())
    print(len(frames), "frames in", n_jobs, "jobs;", {s: len(v) for s, v in split.items()}, "held-out alloys", sorted({r.meta[f]["group"] for f in split["test"]}))
