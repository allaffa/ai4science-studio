"""Round 2: magnetic Cr where it matters, next to Hf, Ti and Mo and in pure Cr. 54 sites.

  python build_magnetic.py md <k> <n>          MD of the Cr-Hf, Cr-Ti, Cr-Mo and Cr seeds k, k+n, ...
  python build_magnetic.py frames <round dir>  -> structures.extxyz, frames-{train,test}.txt, frames-NN.txt

twins  up to 50 frames of <FM_ROUND> that hold Cr with Hf or Ti and whose FM run kept a Cr moment above 0.3 muB, started AFM.
hot    the last solid snapshot of 15 zero-pressure MD runs (Cr-Hf cells soon leave bcc), each started FM and AFM.

An AFM start gives Cr atoms opposite signs on the two bcc sublattices. A twin of a test frame is a test frame.
WORK: work directory. MODEL: model directory for the MD.
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
W = Path(os.environ["WORK"]).resolve()
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.io import read, write  # noqa: E402

f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(2.93664, 4.65193), 4)
STEPS, EVERY, N_TWINS, KEPT, PER_JOB = int(os.environ.get("MD_STEPS", 3000)), 50, 50, 0.3, 4
SEEDS = [({"Cr": n, e: 54 - n}, (600, 1200)[(i + j) % 2]) for i, e in enumerate(("Hf", "Ti", "Mo")) for j, n in enumerate((40, 27, 14))]
SEEDS += [({"Cr": 40, "Hf": 14}, 1200), ({"Cr": 27, "Hf": 27}, 600), ({"Cr": 27, "Ti": 27}, 1200), ({"Cr": 40, "Ti": 14}, 600), ({"Cr": 54}, 300), ({"Cr": 54}, 900)]
TEST_SEEDS = ({"Cr": 27, "Ti": 27}, {"Cr": 14, "Mo": 40})


def host(r, counts, number=1):
    key = r.element("Cr", "bcc") if len(counts) == 1 else r.alloy(counts, "sqs", number)
    atoms, a, info = r.structures[key]
    atoms = atoms.copy()
    atoms.pbc = True
    return atoms, a, info


def afm_start(atoms, ideal, a):
    """Sublattice of the nearest ideal site; atoms keep the order of the ideal cell unless one was removed."""
    sign = f0.sublattice_sign(ideal, a)
    if len(atoms) == len(ideal):
        assert atoms.get_chemical_symbols() == ideal.get_chemical_symbols()
        site = np.arange(len(ideal))
    else:
        d = atoms.get_scaled_positions()[:, None] - ideal.get_scaled_positions()[None]
        d -= np.round(d)
        site = np.linalg.norm(d @ ideal.cell.array, axis=2).argmin(1)
    cr = np.array(atoms.get_chemical_symbols()) == "Cr"
    # At most the jumping atom is nearer to another site than its own.
    assert len(set(site)) == len(atoms) and sum(ideal.symbols[s] != x for s, x in zip(site, atoms.symbols)) <= 1
    return np.where(cr, f0.START_MAG * sign[site], 0.0)


what = sys.argv[1]
r = f0.Round(f0.MASTER_SEED)
if what == "md":
    from matsim_agents.backends.mlip.calculator import make_mlip_calculator
    from matsim_agents.workflows.active_learning.config import MDConfig, SeedSourceConfig
    from matsim_agents.workflows.active_learning.md_sampler import _sample_seed

    m = Path(os.environ["MODEL"])
    calc = make_mlip_calculator({"backend": "hydragnn", "logdir": str(m), "device": os.environ.get("DEVICE", "cuda"), "precision": "fp64", "checkpoint": "ft_model.pk",
                                 "max_neighbours": json.loads((m / "newhead.json").read_text())["max_neighbours"], "magnetic_moments": {"Cr": 0.914202}})
    for d in ("seed", "traj", "snap"):
        (W / d).mkdir(parents=True, exist_ok=True)
    for k in range(int(sys.argv[2]), len(SEEDS), int(sys.argv[3])):
        out = W / "snap" / f"snap-{k:02d}.extxyz"
        if out.exists():
            continue
        counts, temperature = SEEDS[k]
        start, _, _ = host(r, counts)
        seed = W / "seed" / f"seed-{k:02d}.extxyz"
        write(seed, start, format="extxyz")
        md = MDConfig(seed_source=SeedSourceConfig(kind="paths", paths=[seed]), timestep_fs=2.0, n_steps=STEPS, sample_every=EVERY,
                      temperature_K=float(temperature), thermostat="npt-berendsen")
        best = None
        for c in _sample_seed(md, calc, str(seed), W / "traj", np.random.default_rng([f0.MASTER_SEED, 6, k])):
            a = c.atoms.copy()
            d = a.get_scaled_positions(wrap=False) - start.get_scaled_positions(wrap=False)
            d -= np.round(d)
            d = (d - d.mean(0)) @ a.cell.array
            rms, dv = float(np.sqrt((d**2).sum(1).mean())), float(a.get_volume() / start.get_volume() - 1)
            if c.md_step >= 2 * EVERY and rms < 0.8 and abs(dv) < 0.15 and a.get_all_distances(mic=True)[np.triu_indices(54, 1)].min() > 1.8:
                best = a
                best.info = {"seed": k, "temperature_K": float(temperature), "md_step": int(c.md_step), "rms_displacement_A": rms}
        if best is None:
            print(f"seed {k} {counts}: no solid snapshot", flush=True)
            continue
        best.calc = None
        for name in set(best.arrays) - {"numbers", "positions"}:
            del best.arrays[name]
        write(out, best, format="extxyz")
        print(k, start.get_chemical_formula(), temperature, "K, step", best.info["md_step"], "rms u %.2f A" % best.info["rms_displacement_A"], flush=True)
elif what == "frames":
    out, fm_round = Path(sys.argv[2]).resolve(), Path(os.environ["FM_ROUND"])
    meta = json.loads((fm_round / "manifest.json").read_text())["frames"]
    kept, lost, waiting = [], [], []
    for a in read(fm_round / "structures.extxyz", index=":"):
        fid = a.info["frame_id"]
        if a.info["mag"] != "fm" or not {"Hf", "Ti"} & set(a.get_chemical_symbols()):
            continue
        path = fm_round / "runs" / fid / "result.json"
        rec = json.loads(path.read_text()) if path.exists() else {}
        if not rec.get("converged"):
            waiting.append(fid)
            continue
        moment = float(np.abs(rec["magmoms_muB"])[np.array(a.get_chemical_symbols()) == "Cr"].max())
        (kept if moment > KEPT else lost).append((meta[fid]["kind"] == "hot", -moment, fid, a))
    print("FM runs with Hf or Ti: kept a moment", len(kept), "lost it", len(lost), "unfinished", len(waiting))
    if len(waiting) > int(os.environ.get("MAX_WAITING", 8)):
        raise SystemExit("too many FM runs are unfinished")
    extra, one_sided = {}, []

    def add(atoms, mag, start, info, variant, family, training, more):
        key = f"magnetic-{len(r.frames)}"
        b = atoms.copy()
        b.info = {}
        for name in set(b.arrays) - {"numbers", "positions"}:
            del b.arrays[name]
        r.structures[key] = (b, None, {"ordering": info["ordering"], "lattice": "bcc", "a_A": info["a_A"]})
        fid = r.add("2-magnetic", family, key, variant, mag, start=start, training=training, extra={"group": "-".join(sorted(set(b.get_chemical_symbols())))})
        extra[fid] = more

    # Defects first, then the largest moments.
    for _, moment, fid, a in sorted(kept, key=lambda x: x[:3]):
        if len(r.frames) == N_TWINS:
            break
        m = meta[fid]
        # The group of a defect frame is the composition of its cell before an atom was removed.
        counts = m["counts"] if m["kind"] == "hot" else {e: int(n or 1) for e, n in re.findall(r"([A-Z][a-z]?)(\d*)", m["group"])}
        counts = {e: n * 54 // sum(counts.values()) for e, n in counts.items()}  # the group is a reduced formula
        ideal, lattice, info = host(r, counts, int(m["ordering"].removeprefix("sqs")))
        start = afm_start(a, ideal, lattice)
        if not start.min() < 0 < start.max():
            one_sided.append(fid)
            continue
        more = {"fm_twin": fid, "fm_moment_muB": -moment}
        if "temperature_K" in m:
            more["temperature_K"] = m["temperature_K"]
        add(a, "afm", start, info, m["variant"], m["family"], m["training"], more)
    n_twins = len(r.frames)
    print("no twin, all Cr on one sublattice:", len(one_sided))
    for k, (counts, temperature) in enumerate(SEEDS):
        if not (W / "snap" / f"snap-{k:02d}.extxyz").exists():
            print("left out, no solid snapshot:", counts, temperature, "K")
            continue
        a = read(W / "snap" / f"snap-{k:02d}.extxyz")
        ideal, lattice, info = host(r, counts)
        cr = np.array(a.get_chemical_symbols()) == "Cr"
        for mag, start in (("fm", np.where(cr, f0.START_MAG, 0.0)), ("afm", afm_start(a, ideal, lattice))):
            add(a, mag, start, info, f"hotmag-t{temperature}-p{a.info['md_step']}", "md", counts not in TEST_SEEDS, {"temperature_K": float(temperature)})
    clash = set(r.meta) & f0.other_round_ids(out)
    assert not clash, sorted(clash)[:5]
    for _, a in r.frames:
        if "temperature_K" in extra[a.info["frame_id"]]:
            a.info["temperature_K"] = extra[a.info["frame_id"]]["temperature_K"]
    frames = f0._roundtrip([a for _, a in r.frames])
    for a in frames:
        fid = a.info["frame_id"]
        r.meta[fid].update(extra[fid], structure_sha256=f0.nq.structure_fingerprint(a))
        s = a.arrays["qe_start_mag"]
        assert (s != 0).sum() == a.get_chemical_symbols().count("Cr") and (a.info["mag"] == "fm" or s.min() < 0 < s.max()), fid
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
        {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "build_magnetic.py", "generator_commit": f0._git_commit(),
         "master_seed": f0.MASTER_SEED, "fm_round": str(fm_round), "frames": r.meta}, indent=1, default=lambda x: x.item()) + "\n")
    (out / "build_magnetic.py").write_text(Path(__file__).read_text())
    print(n_twins, "AFM twins,", len(frames) - n_twins, "hot frames;", {s: len(v) for s, v in split.items()}, "in", n_jobs, "jobs")
