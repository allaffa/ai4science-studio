"""Round 2, second hot set: MD snapshots chosen by disagreement of a model committee. Cr-free.

  python al_hot.py seeds                 start cells
  python al_hot.py md <k> <n>            zero-pressure MD of seeds k, k+n, ... and committee scores of the snapshots
  python al_hot.py select <round dir>    -> structures.extxyz, frames-*.txt for one-node jobs

HOT_WORK: work directory. COMMITTEE: model directories, colon-separated; the first one runs the MD.
HOT_TEST: hot test extxyz; its compositions are never sampled.
"""

import json
import os
import sys
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations
from math import gcd
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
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
SOLUTES = ("Ta", "Mo", "V", "Hf", "Ti")
MODELS = [Path(m) for m in os.environ.get("COMMITTEE", "").split(":") if m]
STEPS, EVERY, FIRST = 5000, 500, 1500
N_SELECT, PER_SEED, PER_JOB = 160, 2, 4

# (counts, temperature, vacancy)
PLAN = [({el: 54}, t, False) for el, ts in {"W": (300, 1500, 2500), "Ta": (300, 1500, 2500), "Mo": (300, 1500, 2300), "V": (300, 1200, 1800),
                                            "Hf": (300, 900, 1500), "Ti": (300, 600, 1000)}.items() for t in ts]
for i, (a, b) in enumerate(combinations(("W", *SOLUTES), 2)):
    PLAN += [({a: n, b: 54 - n}, (600, 1200, 1800)[(i + j) % 3], False) for j, n in enumerate((14, 27, 40))]
PLAN += [({"W": 47, s: 7}, t, False) for s in SOLUTES for t in (1000, 2000)]
for i, (a, b) in enumerate(combinations(SOLUTES, 2)):
    PLAN += [({"W": 38, a: 8, b: 8}, (800, 1600)[i % 2], False), ({"W": 18, a: 18, b: 18}, (1600, 800)[i % 2], False)]
PLAN += [({"W": 30, **dict.fromkeys(c, 8)}, (1000, 2000)[i % 2], False) for i, c in enumerate(combinations(SOLUTES, 3))]
PLAN += [({"W": 53 - 13, s: 14}, 1500, True) for s in SOLUTES] + [({"W": 54}, t, True) for t in (1000, 2000)]


def composition(symbols):
    c = Counter(symbols)
    g = reduce(gcd, c.values())
    return "".join(f"{e}{n // g}" for e, n in sorted(c.items()))


def path(kind, i):
    return W / kind / f"{kind}-{i:03d}.extxyz"


what = sys.argv[1]
r = f0.Round(f0.MASTER_SEED)
if what == "seeds":
    (W / "seed").mkdir(parents=True)
    test = {composition(a.get_chemical_symbols()) for a in read(os.environ["HOT_TEST"], index=":")}
    for i, (counts, t, vac) in enumerate(PLAN):
        el = next(iter(counts))
        if len(counts) == 1 and el in HCP:
            a, c = HCP[el]
            atoms, info = bulk(el, "hcp", a=a, c=c).repeat((3, 3, 3)), {"ordering": "hcp", "lattice": "hcp"}
        else:
            atoms, _, info = r.structures[r.element(el, "bcc") if len(counts) == 1 else r.alloy(counts, "sqs", 1)]
            atoms = atoms.copy()
        atoms.pbc = True
        assert len(atoms) == 54, counts
        if vac:
            del atoms[[atoms.get_chemical_symbols().index("W")]]
        assert composition(atoms.get_chemical_symbols()) not in test, counts
        atoms.info = {"temperature_K": float(t), "ordering": info["ordering"], "lattice": info["lattice"], "vacancy": vac}
        write(path("seed", i), atoms, format="extxyz")
    print(len(PLAN), "seeds")
elif what == "md":
    assert len(MODELS) > 1, "COMMITTEE needs at least two models"
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
    from matsim_agents.workflows.active_learning.md_sampler import _sample_seed

    calcs = [make_mlip_calculator({"backend": "hydragnn", "logdir": str(m), "device": "cuda", "precision": "fp64", "max_neighbours": 80,
                                   "checkpoint": "ft_model.pk", "magnetic_moments": {"Cr": 0.914202}}) for m in MODELS]
    for d in ("traj", "snap"):
        (W / d).mkdir(exist_ok=True)
    k, n = int(sys.argv[2]), int(sys.argv[3])
    for i in range(k, len(PLAN), n):
        if path("snap", i).exists():
            continue
        start = read(path("seed", i))
        md = MDConfig(seed_source=SeedSourceConfig(kind="paths", paths=[path("seed", i)]), timestep_fs=2.0, n_steps=STEPS, sample_every=EVERY,
                      temperature_K=start.info["temperature_K"], thermostat="npt-berendsen")
        snaps = []
        for c in _sample_seed(md, calcs[0], str(path("seed", i)), W / "traj", np.random.default_rng([f0.MASTER_SEED, 2, i])):
            if c.md_step < FIRST:
                continue
            a = c.atoms.copy()
            a.calc = None
            f = []
            for calc in calcs:
                b = a.copy()
                b.calc = calc
                f.append(b.get_forces())
            sd = np.sqrt(np.var(f, axis=0).sum(axis=1))
            d = a.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
            d -= np.round(d)
            d = (d - d.mean(0)) @ a.cell.array
            a.info = {**start.info, "seed": i, "md_step": int(c.md_step), "volume_change": float(a.get_volume() / start.get_volume() - 1),
                      "rms_displacement_A": float(np.sqrt((d**2).sum(1).mean())), "force_sd_mean": float(sd.mean()), "force_sd_max": float(sd.max()),
                      "dmin_A": float(a.get_all_distances(mic=True)[np.triu_indices(len(a), 1)].min())}
            snaps.append(a)
        if snaps:
            write(path("snap", i), snaps, format="extxyz")
        s = [a.info["force_sd_mean"] for a in snaps]
        print(i, start.get_chemical_formula(), start.info["temperature_K"], "K:", len(snaps), "snapshots, force sd", np.round([min(s), max(s)], 3) if s else "-", flush=True)
elif what == "select":
    out = Path(sys.argv[2]).resolve()
    pool = [a for p in sorted((W / "snap").glob("*.extxyz")) for a in read(p, index=":")]
    usable = [a for a in pool if a.info["dmin_A"] > 1.7 and a.info["rms_displacement_A"] < 1.0 and abs(a.info["volume_change"]) < 0.15]
    print(len(pool), "snapshots,", len(usable), "usable")
    # Each seed gives its most uncertain snapshot first; second picks go to the most uncertain ones left.
    by_seed = defaultdict(list)
    for a in sorted(usable, key=lambda a: -a.info["force_sd_mean"]):
        by_seed[a.info["seed"]].append(a)
    chosen = [v[0] for v in by_seed.values()]
    chosen = sorted(chosen, key=lambda a: -a.info["force_sd_mean"])[:N_SELECT]
    second = []
    for v in by_seed.values():
        far = [a for a in v[1:] if abs(a.info["md_step"] - v[0].info["md_step"]) >= 2 * EVERY]
        second += far[: PER_SEED - 1]
    chosen += sorted(second, key=lambda a: -a.info["force_sd_mean"])[: N_SELECT - len(chosen)]
    extra = {}
    for a in chosen:
        m = dict(a.info)
        key = f"hot2-{m['seed']:03d}-{m['md_step']}"
        b = a.copy()
        b.info = {}
        for name in list(b.arrays):
            if name not in ("numbers", "positions"):
                del b.arrays[name]
        r.structures[key] = (b, None, {"ordering": m["ordering"], "lattice": m["lattice"], "a_A": None})
        before = set(r.meta)
        r.add("2-hot2", "md", key, f"{'vac-' if m['vacancy'] else ''}hot2-t{m['temperature_K']:.0f}-p{m['md_step']}", "nm", extra={"group": "hot2-train"})
        (fid,) = set(r.meta) - before
        extra[fid] = {q: m[q] for q in ("temperature_K", "seed", "md_step", "volume_change", "rms_displacement_A", "force_sd_mean", "force_sd_max")}
    clash = set(r.meta) & f0.other_round_ids(out)
    assert not clash, sorted(clash)[:5]
    for _, a in r.frames:
        a.info["temperature_K"] = extra[a.info["frame_id"]]["temperature_K"]
    frames = f0._roundtrip([a for _, a in r.frames])
    for a in frames:
        fid = a.info["frame_id"]
        r.meta[fid].update(extra[fid], structure_sha256=f0.nq.structure_fingerprint(a))
    (out / "jobs").mkdir(parents=True)
    write(out / "structures.extxyz", frames, format="extxyz")
    ids = [a.info["frame_id"] for a in frames]
    n_jobs = -(-len(ids) // PER_JOB)
    for j in range(n_jobs):
        (out / f"frames-{j:02d}.txt").write_text("".join(f"{f}\n" for f in ids[j::n_jobs]))
    (out / "manifest.json").write_text(json.dumps(
        {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "al_hot.py", "generator_commit": f0._git_commit(),
         "master_seed": f0.MASTER_SEED, "committee": [str(m) for m in MODELS], "frames": r.meta}, indent=1, default=lambda x: x.item()) + "\n")
    (out / "al_hot.py").write_text(Path(__file__).read_text())
    sd = np.array([extra[f]["force_sd_mean"] for f in ids])
    print(len(ids), "frames in", n_jobs, "jobs; committee force sd", np.round(np.percentile(sd, [0, 50, 100]), 3))
    print("pool sd", np.round(np.percentile([a.info["force_sd_mean"] for a in usable], [0, 50, 100]), 3))
    print("by number of elements", dict(Counter(len(set(a.get_chemical_symbols())) for a in frames)))
