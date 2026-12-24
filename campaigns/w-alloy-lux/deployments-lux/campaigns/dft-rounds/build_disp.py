"""Round 2: four displaced-atom frames per DFT-relaxed cell of round-2-equil.

  python build_disp.py <relaxed round dir> <out round dir>

Covers the cells relaxed so far that no round-2-disp* round beside the relaxed round has yet.
<relaxed round>/near-relaxed.txt (optional) lists unconverged relaxations to accept.

Two atoms per cell, each moved 0.01 and 0.03 A along its own random direction. The atoms are of the two
least common species; in a defect cell the first is the atom with the most disturbed surroundings.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ENGINE = Path(os.environ["MATSIM_AGENTS_REPO"])
E, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
FT = E.parent
sys.path[:0] = [str(ENGINE / "scripts/datasets"), str(ENGINE / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.io import read, write  # noqa: E402

f0.frame_name.__defaults__ = (2,)
f0.ELEMENTS = (*f0.ELEMENTS, "Ti")
f0.FORMULA_ORDER = (*f0.ELEMENTS, "H", "He", "Re", "Os")
r = f0.Round(f0.MASTER_SEED)
meta0 = json.loads((E / "manifest.json").read_text())["frames"]
starts = {a.info["frame_id"]: a for a in read(E / "structures.extxyz", index=":")}
done = {m["relaxed_from"] for p in FT.glob("round-2-disp*/manifest.json") for m in json.loads(p.read_text())["frames"].values()}


def disturbance(atoms):
    """Spread of each atom's 8 shortest neighbour distances: zero-ish on a perfect site."""
    d = atoms.get_all_distances(mic=True)
    near = np.sort(d, axis=1)[:, 1:9]
    return near.std(axis=1) + abs(near.mean(axis=1) - np.median(near))


# The optimiser gave up within ~0.02 eV/A of the minimum: good enough to displace atoms from.
accepted = E / "near-relaxed.txt"
near_relaxed = set(accepted.read_text().split()) if accepted.exists() else set()
extra = {}
for fid, start in starts.items():
    path = E / "relax" / fid.replace("-start-", "-relax-") / "result.json"
    rec = json.loads(path.read_text()) if path.exists() else {}
    if not (rec.get("converged") or (rec.get("frame_id") in near_relaxed and rec.get("final_positions_A"))) or rec["frame_id"] in done:
        continue
    assert rec["symbols"] == start.get_chemical_symbols()
    atoms = start.copy()
    atoms.set_cell(rec["final_cell_A"])
    atoms.positions = rec["final_positions_A"]
    atoms.info, m0 = {}, meta0[fid]
    sym = np.array(atoms.get_chemical_symbols())
    rng = r.rng(rec["frame_id"], "disp")
    rare = [e for e, _ in sorted(Counter(sym).items(), key=lambda x: (x[1], x[0]))]
    if m0.get("defect"):
        first = int(np.argmax(disturbance(atoms)))
        others = [e for e in rare if e != sym[first]] or rare
        rest = np.setdiff1d(np.flatnonzero(sym == others[0]), [first])
    else:
        first = int(rng.choice(np.flatnonzero(sym == rare[0])))
        rest = np.flatnonzero(sym == rare[1])
    pair = (first, int(rng.choice(rest)))
    key = f"relaxed:{rec['frame_id']}"
    r.structures[key] = (atoms, None, {q: m0.get(q) for q in ("ordering", "lattice", "a_A", "defect", "solute")})
    tag = f"{m0['defect']}-" if m0.get("defect") else ""
    for k, i in enumerate(pair, 1):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        for u in (0.01, 0.03):
            before = set(r.meta)
            r.add("2-disp", m0["family"], key, f"{tag}rdisp{k}-u{round(1000 * u):03d}", "nm", disp=(i, u * v), extra={"group": m0["group"]})
            (new,) = set(r.meta) - before
            extra[new] = {"relaxed_from": rec["frame_id"], "relax_converged": rec["converged"], "displaced_atom": i, "displaced_element": str(sym[i])}
clash = set(r.meta) & f0.other_round_ids(out)
assert not clash, sorted(clash)[:5]
frames = f0._roundtrip([a for _, a in r.frames])
for a in frames:
    fid = a.info["frame_id"]
    r.meta[fid].update(extra[fid])
    r.meta[fid]["structure_sha256"] = f0.nq.structure_fingerprint(a)
    assert a.get_all_distances(mic=True)[np.triu_indices(len(a), 1)].min() > 1.7, fid
print(len(frames), "frames of", len(frames) // 4, "cells;", dict(Counter(m["group"] for m in r.meta.values())))
print("displaced", dict(Counter(m["displaced_element"] for m in extra.values())))
(out / "jobs").mkdir(parents=True)
write(out / "structures.extxyz", frames, format="extxyz")
(out / "frames-all.txt").write_text("".join(f"{a.info['frame_id']}\n" for a in frames))
(out / "manifest.json").write_text(json.dumps(
    {"schema": "matsim-finetune-round/1", "round": 2, "status": "ready for DFT", "generator": "build_disp.py",
     "generator_commit": f0._git_commit(), "master_seed": f0.MASTER_SEED, "frames": r.meta}, indent=1) + "\n")
(out / "build_disp.py").write_text(Path(__file__).read_text())
