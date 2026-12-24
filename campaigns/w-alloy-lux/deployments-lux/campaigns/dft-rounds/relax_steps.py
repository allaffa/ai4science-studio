"""Labelled steps of QE relaxations (pw.out), for dft_corpus.py.

A step counts when its SCF converged and energy, forces and stress were all printed. During a cell relaxation QE keeps the
plane waves of the run's first cell; the closing SCF of a finished run uses the final cell, so it measures that error.
"""

import hashlib
import re
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.units import Bohr
from ase.units import Ry as RY_FORCE

RY = 13.605693122994  # the engine's energy unit; ase's differs by 0.04 eV on a W cell

SETTINGS = {"ecutwfc": 180.0, "ecutrho": 2160.0, "degauss": 0.01, "conv_thr": 1e-9}


def same_settings(pw_in, kpts=(6, 6, 6)):
    """Whether the input has the settings of the campaign's labels."""
    if not pw_in.exists():
        return False
    text = pw_in.read_text().replace("d", "e").replace("D", "e")
    for key, value in SETTINGS.items():
        m = re.search(rf"^\s*{key.replace('d', 'e')}\s*=\s*([\d.e+-]+)", text, re.M)
        if m is None or abs(float(m[1]) - value) > 1e-6 * value:
            return False
    k = re.search(r"K_POINTS[^\n]*\n\s*(\d+)\s+(\d+)\s+(\d+)", text)
    return k is not None and tuple(map(int, k.groups())) == kpts and "nspin" not in text


def steps(pw_out):
    """[(atoms with labels, {"step", "final_scf", "run_cell"})] of one output, also of a killed one."""
    lines = Path(pw_out).read_text(errors="replace").splitlines()
    out, n = [], None
    symbols = cell = pos = energy = forces = run_cell = alat = None
    final, i = False, 0

    def table(start, count, first, last):
        rows = [lines[j].split() for j in range(start, start + count)]
        return np.array([[float(x) for x in r[first:last]] for r in rows])

    while i < len(lines):
        s = lines[i]
        try:
            if s.startswith("     Program PWSCF"):
                symbols = cell = pos = energy = forces = run_cell = None
                final = False
            elif "number of atoms/cell" in s:
                n = int(s.split("=")[1])
            elif "lattice parameter (alat)" in s:
                alat = float(s.split("=")[1].split()[0]) * Bohr
            elif "crystal axes: (cart. coord. in units of alat)" in s and cell is None:
                cell = np.array([[float(x) for x in re.findall(r"-?\d+\.\d+", lines[i + k])] for k in (1, 2, 3)]) * alat
                run_cell = cell.copy()
            elif "positions (alat units)" in s and pos is None:
                rows = [re.match(r"\s*\d+\s+([A-Z][a-z]?)\S*\s+tau\(\s*\d+\)\s*=\s*\(([^)]*)\)", lines[i + 1 + k]) for k in range(n)]
                symbols = [r[1] for r in rows]
                pos = np.array([[float(x) for x in r[2].split()] for r in rows]) * alat
            elif s.startswith("CELL_PARAMETERS") and "angstrom" in s:
                cell = table(i + 1, 3, 0, 3)
            elif s.startswith("ATOMIC_POSITIONS") and "angstrom" in s:
                symbols = [lines[i + 1 + k].split()[0] for k in range(n)]
                pos = table(i + 1, n, 1, 4)
            elif "G-vectors are recalculated for the final unit cell" in s:
                final = True
            elif "Self-consistent Calculation" in s:
                energy = forces = None
            elif s.startswith("!") and "total energy" in s:
                energy = float(s.split("=")[1].split()[0]) * RY
            elif "convergence NOT achieved" in s:
                energy = None
            elif "Forces acting on atoms" in s and energy is not None:
                rows = [x for x in lines[i + 1 : i + n + 4] if "force =" in x][:n]
                forces = np.array([[float(v) for v in x.split("force =")[1].split()] for x in rows]) * RY_FORCE / Bohr
                if forces.shape != (n, 3):
                    forces = None
            elif "total   stress" in s and forces is not None and pos is not None:
                t = -table(i + 1, 3, 0, 3) * RY_FORCE / Bohr**3
                a = Atoms(symbols, positions=pos, cell=cell, pbc=True)
                stress = np.array([t[0, 0], t[1, 1], t[2, 2], t[1, 2], t[0, 2], t[0, 1]])
                if np.isfinite(forces).all() and np.isfinite(stress).all():
                    a.calc = SinglePointCalculator(a, energy=energy, forces=forces, stress=stress, magmoms=np.zeros(n))
                    out.append((a, {"step": len(out), "final_scf": final, "run_cell": run_cell}))
                energy = forces = None
        except (IndexError, ValueError, TypeError):
            pass  # a kill can cut a block short
        i += 1
    return out


def step_id(relax_id, atoms):
    """The same geometry keeps its id when a run folder is moved or a relaxation restarts from it."""
    key = np.round(np.vstack([atoms.cell.array, atoms.positions]), 4) + 0.0
    return f"{relax_id}-step-{hashlib.sha256(key.tobytes()).hexdigest()[:10]}"


def differs(a, b, displacement=0.05, strain=0.003):
    """Whether b shows the model something a does not: an atom moved, or the cell changed."""
    f = np.linalg.solve(a.cell.array, b.cell.array) - np.eye(3)
    d = a.get_scaled_positions(wrap=False) - b.get_scaled_positions(wrap=False)
    d = (d - np.round(d)) @ a.cell.array
    d -= d.mean(0)
    return np.abs(f + f.T).max() / 2 > strain or np.linalg.norm(d, axis=1).max() > displacement
