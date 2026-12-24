"""Round 2, hot frames: 54-site NPT snapshots (zero pressure) for DFT labels. Cr-free.

  python build_hot.py seeds              start cells
  python build_hot.py md <k> <n>         MD of seeds k, k+n, ... on this process's GPU
  python build_hot.py frames <round dir> snapshots -> structures.extxyz, frames-{train,test}.txt

HOT_WORK: work directory with mlip-md.yaml (the MD model). CORPUS: directory of train/validation.extxyz.
test compositions occur in neither the training nor the validation set; they are never trained on.
"""

import json
import os
import sys
from collections import Counter
from functools import reduce
from itertools import combinations
from math import gcd
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
CORPUS = Path(os.environ.get("CORPUS", "."))
W = Path(os.environ["HOT_WORK"]).resolve()
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.build import bulk  # noqa: E402
from ase.io import read, write  # noqa: E402

TI_A, TI_C = 2.93664, 4.65193
f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(TI_A, TI_C), 4)
HCP = {"Hf": (f0.HCP_A, f0.HCP_C), "Ti": (TI_A, TI_C)}
SNAPSHOT_STEPS = (2000, 3500)  # 2 fs steps: 4 ps and 7 ps
SOLUTES = ("Ta", "Mo", "V", "Hf", "Ti")

# (split, counts, temperature, snapshots)
PLAN = [("train", {el: 54}, t, 2) for el, ts in
        {"W": (1000, 2000), "Ta": (1000, 2000), "Mo": (1000, 2000), "V": (800, 1500), "Hf": (600, 1200), "Ti": (800,)}.items()
        for t in ts]
PLAN += [("train", {"W": 40, s: 14}, t, 1) for s in SOLUTES for t in (1000, 2000)]
PLAN += [("train", {"W": 28, a: 13, b: 13}, (1000, 2000)[i % 2], 1) for i, (a, b) in enumerate(combinations(SOLUTES, 2))]
PLAN += [("test", c, t, 2) for c in ({"W": 34, "Ta": 10, "V": 10}, {"W": 36, "Ta": 18}, {"W": 32, "Mo": 11, "Ti": 11}) for t in (1000, 2000)]


def composition(atoms):
    c = Counter(atoms.get_chemical_symbols())
    g = reduce(gcd, c.values())
    return "".join(f"{e}{n // g}" for e, n in sorted(c.items()))


def seed_path(i):
    return W / "seeds" / f"seed-{i:02d}.extxyz"


def pick(i):
    """The planned snapshots, or for a run that left its lattice (rms u > 0.5 A) the last solid one and the onset."""
    start = read(seed_path(i))
    traj = {}
    for a in read(W / "md" / f"traj_seed-{i:02d}.extxyz", index=":"):
        d = a.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
        d -= np.round(d)
        d = (d - d.mean(0)) @ a.cell.array
        step = int(a.info["md_step"])
        a.calc = None
        a.info = {**start.info, "md_step": step, "volume_change": float(a.get_volume() / start.get_volume() - 1),
                  "rms_displacement_A": float(np.sqrt((d**2).sum(1).mean()))}
        traj[step] = a
    n = start.info["snapshots"]
    steps = list(SNAPSHOT_STEPS[-n:])
    if max(a.info["rms_displacement_A"] for a in traj.values()) > 0.5:
        onset = min(s for s, a in traj.items() if a.info["rms_displacement_A"] > 0.5)
        solid = [s for s in traj if s < onset]
        steps = [solid[-1], onset][:n]
    return [traj[s] for s in steps]


what = sys.argv[1]
r = f0.Round(f0.MASTER_SEED)
if what == "seeds":
    (W / "seeds").mkdir(exist_ok=True)
    seen = {composition(a) for n in ("train", "validation") for a in read(CORPUS / f"{n}.extxyz", index=":")}
    for i, (split, counts, t, n) in enumerate(PLAN):
        el = next(iter(counts))
        if len(counts) == 1 and el in HCP:
            a, c = HCP[el]
            atoms, info = bulk(el, "hcp", a=a, c=c).repeat((3, 3, 3)), {"ordering": "hcp", "lattice": "hcp"}
        else:
            key = r.element(el, "bcc") if len(counts) == 1 else r.alloy(counts, "sqs", 1)
            atoms, _, info = r.structures[key]
            atoms = atoms.copy()
        atoms.pbc = True
        assert len(atoms) == 54 and Counter(atoms.get_chemical_symbols()) == Counter(counts)
        assert split == "train" or composition(atoms) not in seen, f"{counts} is in the corpus"
        atoms.info = {"split": split, "temperature_K": float(t), "snapshots": n, "ordering": info["ordering"], "lattice": info["lattice"]}
        write(seed_path(i), atoms, format="extxyz")
    print(len(PLAN), "seeds;", {s: sum(p[3] for p in PLAN if p[0] == s) for s in ("train", "test")}, "frames")
elif what == "md":
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.backends.mlip.config import load_mlip_config
    from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
    from matsim_agents.workflows.active_learning.md_sampler import _sample_seed

    k, n = int(sys.argv[2]), int(sys.argv[3])
    calc = make_mlip_calculator(load_mlip_config(W / "mlip-md.yaml"))
    (W / "md").mkdir(exist_ok=True)
    for i in range(k, len(PLAN), n):
        out = W / "md" / f"snap-{i:02d}.extxyz"
        if out.exists():
            continue
        start = read(seed_path(i))
        md = MDConfig(seed_source=SeedSourceConfig(kind="paths", paths=[seed_path(i)]), timestep_fs=2.0, n_steps=max(SNAPSHOT_STEPS),
                      sample_every=500, temperature_K=start.info["temperature_K"], thermostat="npt-berendsen")
        got = {c.md_step: c for c in _sample_seed(md, calc, str(seed_path(i)), W / "md", np.random.default_rng([f0.MASTER_SEED, i]))}
        snaps = []
        for step in SNAPSHOT_STEPS[-start.info["snapshots"]:]:
            c = next((got[s] for s in (step, step - 1) if s in got), None)
            if c is None:
                print(f"seed {i}: no snapshot at step {step}; have {sorted(got)}", flush=True)
                continue
            a = c.atoms.copy()
            a.calc = None
            d = a.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
            d = (d - d.mean(0)) @ a.cell.array
            a.info = {**start.info, "md_step": step, "volume_change": a.get_volume() / start.get_volume() - 1,
                      "rms_displacement_A": float(np.sqrt((d**2).sum(1).mean()))}
            snaps.append(a)
        if snaps:
            write(out, snaps, format="extxyz")
        print(i, start.get_chemical_formula(), start.info["temperature_K"], "K:", len(snaps), "of", start.info["snapshots"], flush=True)
elif what == "frames":
    round_dir = Path(sys.argv[2])
    extra, split = {}, {}
    for i in range(len(PLAN)):
        snaps = pick(i)
        for j, a in enumerate(snaps, 1):
            m = dict(a.info)
            key = f"hot-{i:02d}-{j}"
            r.structures[key] = (a, None, {"ordering": m["ordering"], "lattice": m["lattice"], "a_A": None})
            before = set(r.meta)
            r.add("2-hot", "md", key, f"hot-t{m['temperature_K']:.0f}-s{j}", "nm", extra={"group": f"hot-{m['split']}"})
            (fid,) = set(r.meta) - before
            extra[fid] = {q: m[q] for q in ("temperature_K", "md_step", "volume_change", "rms_displacement_A")}
            split[fid] = m["split"]
    clash = set(r.meta) & f0.other_round_ids(round_dir)
    assert not clash, sorted(clash)[:5]
    for _, a in r.frames:
        fid = a.info["frame_id"]
        a.info["temperature_K"] = extra[fid]["temperature_K"]
        r.meta[fid].update(extra[fid])
    frames = f0._roundtrip([a for _, a in r.frames])
    for a in frames:
        fid = a.info["frame_id"]
        assert a.info["temperature_K"] == extra[fid]["temperature_K"]
        dmin = a.get_all_distances(mic=True)[np.triu_indices(len(a), 1)].min()
        assert dmin > 1.7, f"{fid}: atoms {dmin:.2f} A apart"
        r.meta[fid]["structure_sha256"] = f0.nq.structure_fingerprint(a)
        e = extra[fid]
        print(f"{fid:44s} dV {e['volume_change']:+.3f}  rms u {e['rms_displacement_A']:.2f} A  dmin {dmin:.2f} A")
    (round_dir / "jobs").mkdir(parents=True)
    write(round_dir / "structures.extxyz", frames, format="extxyz")
    for s in ("train", "test"):
        (round_dir / f"frames-{s}.txt").write_text("".join(f"{f}\n" for f in split if split[f] == s))
    (round_dir / "manifest.json").write_text(json.dumps(
        {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "build_hot.py",
         "generator_commit": f0._git_commit(), "master_seed": f0.MASTER_SEED, "sampler": (W / "mlip-md.yaml").read_text(), "frames": r.meta},
        indent=1) + "\n")
    (round_dir / "build_hot.py").write_text(Path(__file__).read_text())
    print(len(frames), "frames", Counter(split.values()))
