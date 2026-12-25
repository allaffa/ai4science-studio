"""Round 2: 200 frames for the thin spots of the corpus, 54 sites.

  python build_diverse.py md <k> <n>          MD of the multi-metal seeds k, k+n, ... scored by a model committee
  python build_diverse.py defects <k> <n>     vacancy-jump and close-pair geometries
  python build_diverse.py frames <round dir>  -> structures.extxyz, frames-{train,test}.txt, frames-NN.txt

hot    100 zero-pressure MD snapshots of W with 3-6 other metals, chosen by committee disagreement.
jump   60 frames with an atom 30-70 % along a first-neighbour jump into a vacancy, the other atoms relaxed by the model.
close  40 frames with a first-neighbour pair pushed to 1.75-2.15 A.

Cells with Cr and Hf, Ti or Ta start ferromagnetic: in the corpus Cr keeps a moment next to those, and none next to W, V or Mo.
WORK: work directory. COMMITTEE: model directories, colon-separated; the first runs MD and relaxations.
HOT_TEST: hot test extxyz; its compositions are never built. Test frames are whole element sets or whole hosts.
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
W = Path(os.environ["WORK"]).resolve()
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read, write  # noqa: E402

f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(2.93664, 4.65193), 4)
MODELS = [Path(m) for m in os.environ.get("COMMITTEE", "").split(":") if m]
STEPS, EVERY, FIRST = int(os.environ.get("MD_STEPS", 3000)), 500, 1500
N_HOT, PER_JOB = 100, 4
OTHERS = ("Ta", "Cr", "V", "Hf", "Mo", "Ti")


def with_w(share):
    """W makes up the rest of 54 sites; Cr is capped at 8 atoms."""
    share = {e: min(n, 8) if e == "Cr" else n for e, n in share.items()}
    return {"W": 54 - sum(share.values()), **share}


SEEDS = []  # (counts, temperature, SQS number, test)
for i, s in enumerate(s for size in (3, 4, 5, 6) for s in combinations(OTHERS, size)):
    amounts = {3: (6, 9, 12), 4: (6, 9), 5: (6, 4), 6: (6, 4)}[len(s)]
    temps = (600, 1200, 1800, 2300)
    if len(s) < 5:
        SEEDS.append((with_w(dict.fromkeys(s, amounts[i % len(amounts)])), temps[i % 4], 1, i % 5 == 2))
    else:
        SEEDS += [(with_w(dict.fromkeys(s, n)), temps[(i + 2 * a + b) % 4], 1 + b, i % 5 == 2) for a, n in enumerate(amounts) for b in (0, 1)]
MULTI = ({"W": 34, "Ta": 7, "Cr": 3, "V": 5, "Ti": 5}, {"W": 24, "Ta": 6, "Cr": 6, "V": 6, "Hf": 6, "Mo": 6})
BINARY = tuple(with_w({e: 8 if e == "Cr" else 14}) for e in OTHERS)
JUMPS = [({e: 54}, e, False) for e in ("W", "Ta", "Mo", "V")]
JUMPS += [(c, e, "Mo" in c) for c in BINARY for e in c] + [(c, e, c is MULTI[1]) for c in MULTI for e in ("W", "Ta")]
CLOSE = [({e: 54}, False) for e in ("W", "Ta", "V")] + [(c, "V" in c) for c in BINARY] + [(MULTI[0], True)]


def composition(symbols):
    c = Counter(symbols)
    g = reduce(gcd, c.values())
    return "".join(f"{e}{n // g}" for e, n in sorted(c.items()))


def host(r, counts, number=1):
    key = r.element(next(iter(counts)), "bcc") if len(counts) == 1 else r.alloy(counts, "sqs", number)
    atoms, a, info = r.structures[key]
    atoms = atoms.copy()
    atoms.pbc = True
    assert len(atoms) == 54, counts
    return key, atoms, a, info


def start_state(atoms):
    s = set(atoms.get_chemical_symbols())
    return "fm" if "Cr" in s and s & {"Hf", "Ti", "Ta"} else "nm"


def shortest(atoms):
    return float(atoms.get_all_distances(mic=True)[np.triu_indices(len(atoms), 1)].min())


def calculators(models):
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator

    device = os.environ.get("DEVICE", "cuda")
    return [make_mlip_calculator({"backend": "hydragnn", "logdir": str(m), "device": device, "precision": "fp64", "checkpoint": "ft_model.pk",
                                  "max_neighbours": json.loads((m / "newhead.json").read_text())["max_neighbours"],
                                  "magnetic_moments": {"Cr": 0.914202}}) for m in models]


def neighbour(atoms, i, a):
    """Index and vector of a first neighbour of site i along [111]."""
    v = a / 2 * np.ones(3)
    d = atoms.cell.scaled_positions(atoms.positions - atoms.positions[i] - v)
    d -= np.round(d)
    return int(np.argmin(np.linalg.norm(d @ atoms.cell.array, axis=1))), v


def jump(k, r, calc):
    from ase.optimize import FIRE

    counts, element, test = JUMPS[k]
    key, atoms, a, info = host(r, counts)
    rng = r.rng(key, element, "vacancy-jump")
    i = int(rng.choice([q for q, s in enumerate(atoms.get_chemical_symbols()) if s == element]))
    vacancy, v = neighbour(atoms, i, a)
    for part in (0.3, 0.4, 0.5) if len(counts) == 1 else (0.3, 0.5, 0.7):
        b = atoms.copy()
        b.positions[i] += part * v
        far = int(np.argmax(b.get_distances(i, range(54), mic=True)))
        b.set_constraint(FixAtoms([i, far]))  # the far atom keeps the crystal from drifting along with the jump
        keep = [q for q in range(54) if q != vacancy]
        b = b[keep]
        b.calc = calc
        FIRE(b, logfile=None, maxstep=0.05).run(fmax=0.05, steps=60)
        b.set_constraint()
        b.calc = None
        b.positions += rng.normal(0, 0.02, b.positions.shape)
        assert shortest(b) > 1.9, (k, part, shortest(b))
        b.info = {"kind": "jump", "variant": f"vacjump-{element.lower()}-p{round(100 * part):02d}", "ordering": info["ordering"], "a_A": info["a_A"], "test": test,
                  "group": composition(atoms.get_chemical_symbols())}
        yield b


def close(k, r):
    counts, test = CLOSE[k]
    key, atoms, a, info = host(r, counts, 2)
    rng = r.rng(key, "close-pair")
    for distance, i in zip((1.75, 1.88, 2.02, 2.15), rng.choice(54, 4, replace=False)):
        j, v = neighbour(atoms, int(i), a)
        for _ in range(100):
            b = atoms.copy()
            b.positions += rng.normal(0, 0.06, b.positions.shape)
            middle = b.positions[i] + b.get_distance(i, j, mic=True, vector=True) / 2
            u = v / np.linalg.norm(v)
            b.positions[i], b.positions[j] = middle - u * distance / 2, middle + u * distance / 2
            d = b.get_all_distances(mic=True) + 99 * np.eye(54)
            d[i, j] = d[j, i] = 99
            if d.min() > 2.1:
                break
        else:
            raise SystemExit(f"close pair {k}: no geometry")
        assert abs(shortest(b) - distance) < 1e-6
        b.info = {"kind": "close", "variant": f"close-d{round(100 * distance)}", "ordering": info["ordering"], "a_A": info["a_A"], "test": test,
                  "group": composition(atoms.get_chemical_symbols())}
        yield b


what = sys.argv[1]
r = f0.Round(f0.MASTER_SEED)
if what == "md":
    from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
    from matsim_agents.workflows.active_learning.md_sampler import _sample_seed

    assert len(MODELS) > 1, "COMMITTEE needs at least two models"
    calcs = calculators(MODELS)
    for d in ("seed", "traj", "snap"):
        (W / d).mkdir(parents=True, exist_ok=True)
    for k in range(int(sys.argv[2]), len(SEEDS), int(sys.argv[3])):
        out = W / "snap" / f"snap-{k:03d}.extxyz"
        if out.exists():
            continue
        counts, temperature, number, test = SEEDS[k]
        _, start, _, info = host(r, counts, number)
        seed = W / "seed" / f"seed-{k:03d}.extxyz"
        write(seed, start, format="extxyz")
        md = MDConfig(seed_source=SeedSourceConfig(kind="paths", paths=[seed]), timestep_fs=2.0, n_steps=STEPS, sample_every=EVERY,
                      temperature_K=float(temperature), thermostat="npt-berendsen")
        snaps = []
        for c in _sample_seed(md, calcs[0], str(seed), W / "traj", np.random.default_rng([f0.MASTER_SEED, 5, k])):
            if c.md_step < min(FIRST, STEPS):
                continue
            a = c.atoms.copy()
            forces = []
            for calc in calcs:
                b = c.atoms.copy()
                b.calc = calc
                forces.append(b.get_forces())
            a.calc = None
            d = a.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
            d -= np.round(d)
            d = (d - d.mean(0)) @ a.cell.array
            a.info = {"kind": "hot", "seed": k, "temperature_K": float(temperature), "md_step": int(c.md_step), "ordering": info["ordering"], "test": test,
                      "force_sd": float(np.sqrt(np.var(forces, axis=0).sum(1)).mean()), "rms_displacement_A": float(np.sqrt((d**2).sum(1).mean())),
                      "volume_change": float(a.get_volume() / start.get_volume() - 1), "dmin_A": shortest(a)}
            snaps.append(a)
        write(out, snaps, format="extxyz")  # empty when the run left the solid: the seed is skipped
        print(k, start.get_chemical_formula(), temperature, "K, force sd", [round(a.info["force_sd"], 3) for a in snaps], flush=True)
elif what == "defects":
    calc = calculators(MODELS[:1])[0]
    (W / "defect").mkdir(parents=True, exist_ok=True)
    jobs = [("jump", k) for k in range(len(JUMPS))] + [("close", k) for k in range(len(CLOSE))]
    for kind, k in jobs[int(sys.argv[2]) :: int(sys.argv[3])]:
        out = W / "defect" / f"{kind}-{k:02d}.extxyz"
        if not out.exists():
            write(out, list(jump(k, r, calc) if kind == "jump" else close(k, r)), format="extxyz")
            print(out.name, flush=True)
elif what == "frames":
    out = Path(sys.argv[2]).resolve()
    reserved = {composition(a.get_chemical_symbols()) for a in read(os.environ["HOT_TEST"], index=":")}
    pool = [a for p in sorted((W / "snap").glob("*.extxyz")) if p.stat().st_size for a in read(p, index=":")]
    usable = [a for a in pool if a.info["dmin_A"] > 1.8 and a.info["rms_displacement_A"] < 1.0 and abs(a.info["volume_change"]) < 0.15]
    by_seed = defaultdict(list)
    for a in sorted(usable, key=lambda a: -a.info["force_sd"]):
        by_seed[a.info["seed"]].append(a)
    # Every seed gives its most uncertain snapshot; the rest of the 100 are the most uncertain second picks.
    chosen = [v[0] for v in by_seed.values()]
    second = [b for v in by_seed.values() for b in [a for a in v[1:] if abs(a.info["md_step"] - v[0].info["md_step"]) >= 2 * EVERY][:1]]
    chosen += sorted(second, key=lambda a: -a.info["force_sd"])[: N_HOT - len(chosen)]
    for a in chosen:
        a.info.update(variant=f"hotmix-t{a.info['temperature_K']:.0f}-p{a.info['md_step']}", group="-".join(sorted(set(a.get_chemical_symbols()))))
    chosen += [a for p in sorted((W / "defect").glob("*.extxyz")) for a in read(p, index=":")]
    extra = {}
    for q, a in enumerate(chosen):
        m = dict(a.info)
        assert composition(a.get_chemical_symbols()) not in reserved, m
        b = a.copy()
        b.info = {}
        for name in set(b.arrays) - {"numbers", "positions"}:
            del b.arrays[name]
        r.structures[f"diverse-{q}"] = (b, None, {"ordering": m["ordering"], "lattice": "bcc", "a_A": m.get("a_A")})
        fid = r.add("2-diverse", "md" if m["kind"] == "hot" else "def", f"diverse-{q}", m["variant"], start_state(b), training=not m["test"], extra={"group": m["group"], "kind": m["kind"]})
        extra[fid] = {x: m[x] for x in ("temperature_K", "md_step", "force_sd", "rms_displacement_A") if x in m}
    clash = set(r.meta) & f0.other_round_ids(out)
    assert not clash, sorted(clash)[:5]
    for _, a in r.frames:
        if "temperature_K" in extra[a.info["frame_id"]]:
            a.info["temperature_K"] = extra[a.info["frame_id"]]["temperature_K"]
    frames = f0._roundtrip([a for _, a in r.frames])
    for a in frames:
        fid = a.info["frame_id"]
        r.meta[fid].update(extra[fid], structure_sha256=f0.nq.structure_fingerprint(a))
    kinds = Counter(m["kind"] for m in r.meta.values())
    assert kinds["jump"] == 60 and kinds["close"] == 40 and kinds["hot"] >= int(os.environ.get("MIN_HOT", 90)), kinds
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
        {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "build_diverse.py", "generator_commit": f0._git_commit(),
         "master_seed": f0.MASTER_SEED, "committee": [str(m) for m in MODELS], "frames": r.meta}, indent=1, default=lambda x: x.item()) + "\n")
    (out / "build_diverse.py").write_text(Path(__file__).read_text())
    print(len(pool), "snapshots,", len(usable), "usable;", dict(kinds), dict(Counter(m["mag"] for m in r.meta.values())), {s: len(v) for s, v in split.items()}, "in", n_jobs, "jobs")
