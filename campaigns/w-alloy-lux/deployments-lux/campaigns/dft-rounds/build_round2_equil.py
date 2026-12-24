"""Round 2 additions: pure-element displacements at other volumes, and alloy/defect cells for DFT relaxation.

  python build_round2_equil.py <engine worktree> <pure|equil> <round dir> [--dry-run]

pure   displaced atom (0.01, 0.03 A) in the 54-site cell at -2, -1, +1, +2 % linear strain; Cr is AFM (the
       state the qualification gate evaluates) and also at 0 %; Hf and Ti (hcp) also along c, also at 0 %.
equil  start cells for vc-relax, Cr-free: dilute pairs, binary and ternary SQS, defects.
"""

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

engine, what, round_dir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path[:0] = [str(engine / "scripts" / "datasets"), str(engine / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.build import bulk  # noqa: E402
from ase.io import write  # noqa: E402

TI_A, TI_C = 2.93664, 4.65193
f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
f0.A_BCC["Ti"] = round(f0.vs.bcc_a_at_hcp_volume(TI_A, TI_C), 4)
HCP = {"Hf": (f0.HCP_A, f0.HCP_C), "Ti": (TI_A, TI_C)}
r = f0.Round(f0.MASTER_SEED)


def hcp(el, solute=None):
    a, c = HCP[el]
    atoms = bulk(el, "hcp", a=a, c=c).repeat((3, 3, 3))
    atoms.pbc = True
    if solute:
        atoms.symbols[0] = solute
    key = f"{el}-hcp" + (f"-{solute}1" if solute else "")
    ordering = "hcpsub01" if solute else "hcp"
    r.structures.setdefault(key, (atoms, None, {"ordering": ordering, "lattice": "hcp", "a_A": a, "c_A": c}))
    return key


def host(el):
    return hcp(el) if el in HCP else r.element(el, "bcc")


def near(atoms, target):
    d = atoms.cell.scaled_positions(atoms.positions - target)
    d -= np.round(d)
    return int(np.argmin(np.linalg.norm(d @ atoms.cell.array, axis=1)))


def defect(base, kind, solute=None):
    """Defect at the first host atom; a solute goes on a first-neighbour site."""
    ideal, a, info = r.structures[base]
    main = Counter(ideal.get_chemical_symbols()).most_common(1)[0][0]
    atoms = ideal.copy()
    c = atoms.get_chemical_symbols().index(main)
    pc = atoms.positions[c].copy()
    if solute:
        atoms.symbols[near(atoms, pc + a / 2 * np.ones(3))] = solute
    if kind == "vac":
        del atoms[[c]]
    elif kind in ("divac1", "divac2"):
        other = near(atoms, pc + (a / 2 * np.ones(3) if kind == "divac1" else np.array([a, 0.0, 0.0])))
        del atoms[[c, other]]
    else:
        axis = np.ones(3) / np.sqrt(3) if kind == "sia111" else np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
        s = a * np.sqrt(3) / 6 if kind == "sia111" else 0.3 * a
        atoms.positions[c] = pc - s * axis
        atoms.append(main)
        atoms.positions[-1] = pc + s * axis
    key = f"{base}-{kind}" + (f"-{solute}" if solute else "")
    r.structures[key] = (atoms, a, {**info, "defect": kind, "solute": solute})
    return key


if what == "pure":
    SET = "2-phonon-volumes"
    for el in f0.ELEMENTS:
        key, mag = host(el), "afm" if el == "Cr" else "nm"
        axes = [("x", (1, 0, 0))] + ([("z", (0, 0, 1))] if el in HCP else [])
        for strain in (-2, -1, 0, 1, 2):
            for name, axis in axes:
                if strain == 0 and not (el == "Cr" or name == "z"):
                    continue  # round 2 has these
                for u in (0.01, 0.03):
                    tag = f"phonv-{f0.signed(strain)}-d{name}{round(1000 * u):03d}"
                    r.add(SET, "el", key, tag, mag, eps=f0.iso(strain / 100), disp=(0, u * np.array(axis)))
elif what == "equil":
    SET = "2-equil-start"
    els = [e for e in f0.ELEMENTS if e != "Cr"]
    for a, b in itertools.permutations(els, 2):
        key = hcp(a, b) if a in HCP else r.alloy({a: 53, b: 1}, "sub", 1)
        r.add(SET, "bin", key, "start", "nm", extra={"group": "dilute"})
    for a, b in itertools.combinations(els, 2):
        for n in (14, 27, 40):
            r.add(SET, "bin", r.alloy({a: n, b: 54 - n}, "sqs", 1), "start", "nm", extra={"group": "binary"})
    for t in itertools.combinations(els, 3):
        for counts in ((18, 18, 18), (28, 13, 13)) if "W" in t else ((18, 18, 18),):
            r.add(SET, "ter", r.alloy(dict(zip(t, counts)), "sqs", 1), "start", "nm", extra={"group": "ternary"})
    cases = [("W", k, None) for k in ("vac", "divac1", "divac2", "sia111", "sia110")]
    cases += [(e, k, None) for e in ("Ta", "Mo", "V") for k in ("vac", "sia111")] + [("Hf", "vac", None), ("Ti", "vac", None)]
    cases += [("W", "vac", s) for s in els if s != "W"]
    for el, kind, solute in cases:
        r.add(SET, "def", defect(host(el), kind, solute), f"{kind}-start", "nm", extra={"group": "defect"})
    for s in els[1:]:
        base = r.alloy({"W": 40, s: 14}, "sqs", 1)
        r.add(SET, "def", defect(base, "vac"), "vac-start", "nm", extra={"group": "defect"})
else:
    raise SystemExit("what: pure or equil")

clash = set(r.meta) & f0.other_round_ids(round_dir)
if clash:
    raise SystemExit(f"frame ids already used in another round: {sorted(clash)[:5]}")
frames = f0._roundtrip([a for _, a in r.frames])
for at in frames:
    r.meta[at.info["frame_id"]]["structure_sha256"] = f0.nq.structure_fingerprint(at)
    d = at.get_all_distances(mic=True)[np.triu_indices(len(at), 1)].min()
    if d < 1.7:
        raise SystemExit(f"{at.info['frame_id']}: atoms {d:.2f} A apart")
print(len(frames), "frames", dict(Counter(m.get("group", "pure") for m in r.meta.values())),
      "sizes", dict(Counter(len(a) for a in frames)))
if "--dry-run" in sys.argv:
    print(*[a.info["frame_id"] for a in frames], sep="\n")
    raise SystemExit(0)
round_dir.mkdir(parents=True, exist_ok=False)
(round_dir / "jobs").mkdir()
write(round_dir / "structures.extxyz", frames, format="extxyz")
manifest = {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT",
            "generator": f"build_round2_equil.py {what} (finetune_round0.Round)",
            "generator_commit": f0._git_commit(), "master_seed": f0.MASTER_SEED, "frames": r.meta}
(round_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
(round_dir / Path(__file__).name).write_text(Path(__file__).read_text())
