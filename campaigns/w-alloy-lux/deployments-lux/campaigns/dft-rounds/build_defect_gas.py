"""Round 2: Re/Os transmutation, point defects, H migration and He-vacancy bubbles in 54-site W.

  python build_defect_gas.py <out round dir>

Single-point DFT frames, each unique. frames-test.txt holds out whole physical groups, never single frames.
"""

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase import Atom  # noqa: E402
from ase.build import bulk  # noqa: E402
from ase.io import write  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
if OUT.exists():
    raise SystemExit(f"refusing to overwrite existing round: {OUT}")
A = 3.184
RNG = np.random.default_rng(20261224)
KPTS = (6, 6, 6)
frames, meta, groups = [], {}, {}


def host():
    a = bulk("W", "bcc", a=A, cubic=True).repeat((3, 3, 3))
    a.pbc = True
    return a


def center_index(a):
    return int(np.argmin(np.linalg.norm(a.get_scaled_positions(wrap=True) - 0.5, axis=1)))


def compact_cluster(a, n):
    c = a.get_center_of_mass()
    return [int(i) for i in np.argsort(np.linalg.norm(a.positions - c, axis=1))[:n]]


def add(atoms, name, group, *, test=False, displaced=()):
    a = atoms.copy()
    a.info.clear()
    a.set_array("atom_id", np.arange(len(a), dtype=np.int64))
    fid = f"r2-defgas-{name}-nm"
    assert fid not in meta
    assert a.get_all_distances(mic=True)[np.triu_indices(len(a), 1)].min() > 1.05, fid
    a.info.update(frame_id=fid, family="defgas", set="2-defect-gas", mag="nm", kpts=" ".join(map(str, KPTS)), group=group, test=test)
    frames.append(a)
    meta[fid] = {"frame_id": fid, "training": not test, "family": "defgas", "set": "2-defect-gas", "group": group,
                 "counts": dict(Counter(a.get_chemical_symbols())), "displaced": list(displaced), "n_atoms": len(a), "kpts": list(KPTS)}
    groups.setdefault(group, []).append(fid)


def rattle(base, sigma, name, group, test=False):
    a = base.copy()
    mask = np.array([s not in ("H", "He") for s in a.get_chemical_symbols()])
    a.positions[mask] += RNG.normal(0, sigma, size=(mask.sum(), 3))
    add(a, name, group, test=test)


def tetra_and_octa(a):
    c = center_index(a)
    p = a.positions[c]
    return {
        "tet1": p + A * np.array([0.0, 0.25, 0.5]),
        "tet2": p + A * np.array([0.25, 0.0, 0.5]),
        "oct": p + A * np.array([0.0, 0.5, 0.5]),
    }


# Re/Os substitutions and compact transmutation clusters in the W host.
base = host()
trans = {}
for el in ("Re", "Os"):
    for n in (1, 2, 4, 6, 8):
        trans[f"{el.lower()}{n}"] = [el] * n
for n in (2, 4, 6, 8):
    trans[f"reos{n}"] = ["Re", "Os"] * (n // 2)
for label, species in trans.items():
    a = base.copy()
    for i, el in zip(compact_cluster(a, len(species)), species):
        a.symbols[i] = el
    group = f"trans-{label}"
    add(a, f"trans-{label}-ideal", group)
    for sigma in (0.015, 0.04, 0.10):
        rattle(a, sigma, f"trans-{label}-rat{int(1000*sigma):03d}", group, test=(sigma == 0.10))

# Vacancy, divacancy and mixed dumbbells adjacent to Re/Os substitutions.
for el in ("Re", "Os"):
    group = f"def-{el.lower()}"
    c = base.copy(); i = center_index(c); c.symbols[i] = el
    d = c.get_all_distances(mic=True)[i].copy(); d[i] = np.inf
    j = int(np.argmin(d))
    a = c.copy(); del a[j]
    add(a, f"def-{el.lower()}-sub-vac", group)
    for sigma in (0.015, 0.04, 0.10):
        rattle(a, sigma, f"def-{el.lower()}-sub-vac-rat{int(1000*sigma):03d}", group, test=(sigma == 0.10))
    for vacancy_count in (2, 3):
        a = c.copy()
        nearby = np.argsort(c.get_all_distances(mic=True)[i])[1:vacancy_count + 1]
        del a[nearby]
        add(a, f"def-{el.lower()}-sub-v{vacancy_count}", group)
        rattle(a, 0.04, f"def-{el.lower()}-sub-v{vacancy_count}-rat040", group)
    for direction, vec in (("100", (1, 0, 0)), ("110", (1, 1, 0)), ("111", (1, 1, 1))):
        v = np.array(vec, float); v /= np.linalg.norm(v)
        a = c.copy(); p = a.positions[i].copy(); a.symbols[i] = el; a.positions[i] = p - 0.30 * A * v
        a.append(Atom("W", position=p + 0.30 * A * v))
        add(a, f"def-{el.lower()}-sia-{direction}", f"def-{el.lower()}-sia")
        rattle(a, 0.04, f"def-{el.lower()}-sia-{direction}-rat040", f"def-{el.lower()}-sia", test=(direction == "100"))

# H sites and diffusion: tet -> oct and vacancy -> vacancy paths, including a transmuted neighbour.
for env in (None, "Re", "Os"):
    a = base.copy(); c = center_index(a)
    if env: a.symbols[c] = env
    sites = tetra_and_octa(a)
    for site in ("oct",):
        b = a.copy(); b.append(Atom("H", position=sites[site]));
        add(b, f"gas-h-{env or 'w'}-{site}", f"gas-h-{env or 'w'}-sites")
    for path_kind, end in (("tet2", sites["tet2"]), ("oct", sites["oct"] * 0.99 + sites["tet1"] * 0.01)):
      for p in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
        if path_kind == "oct" and p in (0.0, 1.0):
            continue
        b = a.copy(); pos = (1 - p) * sites["tet1"] + p * end
        b.append(Atom("H", position=pos))
        group = f"gas-h-{env or 'w'}-{path_kind}-path"
        add(b, f"gas-h-{env or 'w'}-{path_kind}-path-{int(1000*p):04d}", group, test=(p == 0.5))
        if p not in (0.0, 1.0):
            rattle(b, 0.02, f"gas-h-{env or 'w'}-{path_kind}-path-{int(1000*p):04d}-rat020", group)
    d = base.copy(); p = base.positions[c]
    if env:
        distances = d.get_all_distances(mic=True)[c].copy(); distances[c] = np.inf
        d.symbols[int(np.argmin(distances))] = env
    del d[c]
    for pfrac in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
        b = d.copy(); b.append(Atom("H", position=p + A * pfrac * np.array([0.25, 0.0, 0.0])))
        add(b, f"gas-h-{env or 'w'}-vac-{int(1000*pfrac):04d}", f"gas-h-{env or 'w'}-vac", test=(pfrac in (0.375, 0.5, 0.625)))
        if pfrac not in (0.0, 1.0):
            rattle(b, 0.02, f"gas-h-{env or 'w'}-vac-{int(1000*pfrac):04d}-rat020", f"gas-h-{env or 'w'}-vac")

# Small vacancy cavities with He and mixed H/He, with and without nearby Re/Os.
for env in (None, "Re", "Os", "ReOs"):
    for nv, counts in ((1, (1,)), (2, (1, 2)), (4, (1, 2, 3, 4)), (6, (2, 3, 4, 6)), (8, (2, 4, 6))):
        a = base.copy(); ii = compact_cluster(a, nv)
        if env:
            d = a.get_all_distances(mic=True)
            outside = sorted([i for i in range(len(a)) if i not in ii], key=lambda i: min(d[i, j] for j in ii))
            if env == "ReOs": a.symbols[outside[0]], a.symbols[outside[1]] = "Re", "Os"
            else: a.symbols[outside[0]] = env
        vacpos = a.positions[ii].copy()
        a = a.copy(); del a[ii]
        center = vacpos.mean(0)
        multi_offsets = np.array([(0.8, 0, 0), (-0.8, 0, 0), (0, 0.8, 0), (0, -0.8, 0), (0, 0, 0.8), (0, 0, -0.8)])
        for count in counts:
            b = a.copy()
            offsets = [np.zeros(3)] if count == 1 else multi_offsets[:count]
            for position in offsets: b.append(Atom("He", position=center + position))
            group = f"gas-bubble-{env or 'w'}-v{nv}-he{count}"
            add(b, f"gas-bubble-{env or 'w'}-v{nv}-he{count}", group, test=(count == max(counts) and nv in (4, 8)))
            rattle(b, 0.02, f"gas-bubble-{env or 'w'}-v{nv}-he{count}-rat020", group)
            if count >= 2 and nv >= 4:
                b = a.copy()
                for j, position in enumerate(offsets): b.append(Atom("He" if j < count - 1 else "H", position=center + position))
                add(b, f"gas-mixed-{env or 'w'}-v{nv}-he{count-1}h1", f"gas-mixed-{env or 'w'}-v{nv}")

# Exact duplicate guard and split: every held-out physical group is absent from training.
print("pre-write count", len(frames), dict(Counter(m["group"].split("-")[0] for m in meta.values())))
seen = {}
for a in frames:
    key = hashlib.sha256(repr((tuple(a.get_chemical_symbols()), np.round(a.cell.array, 4).tolist(), np.round(a.positions, 4).tolist())).encode()).hexdigest()
    assert key not in seen, (a.info["frame_id"], seen.get(key))
    seen[key] = a.info["frame_id"]
    meta[a.info["frame_id"]]["structure_sha256"] = f0.nq.structure_fingerprint(a)
held_groups = {
    "trans-re8", "trans-os8", "trans-reos8", "def-re-sia", "def-os-sia",
    "gas-h-w-vac", "gas-h-Re-vac", "gas-h-Os-vac",
    "gas-h-w-oct-path", "gas-h-Re-oct-path", "gas-h-Os-oct-path",
    "gas-bubble-w-v4-he4", "gas-bubble-Re-v4-he4", "gas-bubble-Os-v4-he4", "gas-bubble-ReOs-v4-he4",
    "gas-bubble-w-v8-he6", "gas-bubble-Re-v8-he6", "gas-bubble-Os-v8-he6", "gas-bubble-ReOs-v8-he6",
}
for a in frames:
    is_test = a.info["group"] in held_groups
    a.info["test"] = is_test
    meta[a.info["frame_id"]]["training"] = not is_test

OUT.mkdir(parents=True, exist_ok=False)
(OUT / "jobs").mkdir(exist_ok=True)
write(OUT / "structures.extxyz", frames, format="extxyz")
train = [a.info["frame_id"] for a in frames if not a.info["test"]]
test = [a.info["frame_id"] for a in frames if a.info["test"]]
(OUT / "frames-all.txt").write_text("".join(f + "\n" for f in train + test))
(OUT / "frames-train.txt").write_text("".join(f + "\n" for f in train))
(OUT / "frames-test.txt").write_text("".join(f + "\n" for f in test))
for j in range(math.ceil(len(frames) / 4)):
    (OUT / f"frames-{j:02d}.txt").write_text("".join(f + "\n" for f in (train + test)[j::math.ceil(len(frames) / 4)]))
(OUT / "manifest.json").write_text(json.dumps({
    "schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT",
    "generator": "build_defect_gas.py", "generator_commit": f0._git_commit(), "master_seed": 20261224,
    "frames": meta, "train_frames": train, "test_frames": test,
}, indent=1) + "\n")
print("frames", len(frames), "train", len(train), "test", len(test), "groups", dict(Counter(m["group"] for m in meta.values())))
