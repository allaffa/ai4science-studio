"""Save the last geometry of a relaxation as its next starting point: save_geometry.py <round dir> <relax id>.

Keeps the existing restart file when pw.out has no usable newer geometry. Never deletes anything.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read

round_dir, rid = Path(sys.argv[1]), sys.argv[2]
out = round_dir / "relax" / rid / "pw.out"
lines = out.read_text(errors="replace").splitlines() if out.exists() else []
start = next(a for a in read(round_dir / "structures.extxyz", index=":") if a.info["frame_id"] == rid.replace("-relax-", "-start-"))
n = len(start)
for i in reversed([k for k, x in enumerate(lines) if x.startswith("CELL_PARAMETERS") and "angstrom" in x]):
    try:
        cell = np.array([[float(v) for v in x.split()] for x in lines[i + 1 : i + 4]])
        j = next(k for k in range(i, i + 12) if lines[k].startswith("ATOMIC_POSITIONS") and "angstrom" in lines[k])
        rows = [x.split() for x in lines[j + 1 : j + 1 + n]]
        symbols, positions = [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])
    except (ValueError, IndexError, StopIteration):
        continue  # a kill can cut a block short
    if symbols != start.get_chemical_symbols() or cell.shape != (3, 3) or positions.shape != (n, 3):
        continue
    a = start.copy()
    a.set_cell(cell)
    a.positions = positions
    dmin = a.get_all_distances(mic=True)[np.triu_indices(n, 1)].min()
    if dmin < 1.8 or abs(a.get_volume() / start.get_volume() - 1) > 0.2:
        continue
    target = round_dir / "restart" / f"{rid}.json"
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"source": f"last geometry in {out}", "symbols": symbols, "final_cell_A": cell.tolist(),
                               "final_positions_A": positions.tolist()}, indent=1) + "\n")
    os.replace(tmp, target)
    print(f"[geometry] {rid}: saved, shortest distance {dmin:.2f} A")
    break
else:
    kept = (round_dir / "restart" / f"{rid}.json").exists()
    print(f"[geometry] {rid}: no new geometry; {'keeps the earlier restart file' if kept else 'starts from the original cell'}")
