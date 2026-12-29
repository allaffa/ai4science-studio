"""Rigorous self-interstitial (SIA) diffusion in bcc metals with the qualified m3 model.

    python sia_diffusion_rigorous.py ELEMENT OUT_DIR --logdir MODEL --a0 A --temperatures T... [--repeat 6] [--ps 500] [--seeds 1 2 3]

Why the 12-29 runs gave no temperature dependence: a bcc <111> SIA (crowdion) glides along its axis almost without
barrier and only rarely rotates to another <111> axis. In a 4^3 cell over 300 ps it glided about 7 cell lengths, so
D_total measured fast 1D glide in a small periodic box, not the 3D migration that controls long-range transport.

What this script does instead, every part a standard method:
1. Volume per temperature: zero-pressure NPT of the perfect crystal (as before), here in the same 6^3 cell.
2. A larger cell (6^3 = 432 sites + 1 SIA, 19 A edges) so the crowdion cannot interact with its periodic image along
   the glide line as easily; the dependence on cell size is tested by running 4^3 and 6^3 at one temperature.
3. The SIA is tracked through the doubly occupied Wigner-Seitz cell, and its orientation from the axis joining the two
   atoms of that cell (projected onto the four <111> directions).
4. Its trajectory is split into segments of constant orientation. Within a segment the displacement is projected on
   the segment's axis: D_1D = <dx_par^2> / (2 t), from all segments pooled (1D glide).
5. Rotation rate: number of orientation changes per unit time, counted only for changes that persist at least
   `min_dwell_fs` (thermal flicker between neighbouring axes is not a rotation). Its Arrhenius fit gives the rotation
   barrier, to be compared with the model's NEB dumbbell-rotation barrier (0.28 eV in neb-mlip).
6. The 3D tracer D of the defect from the full unwrapped path. For 1D glide with random reorientation it should approach
   D_1D / 3 times a factor that depends on how far the crowdion glides between rotations; both are reported.
7. Several independent seeds per temperature; uncertainties are the spread between seeds (and block errors within a run).
Arrhenius fits of D_1D, of the rotation rate and of D_3D, each with its uncertainty, using the engine's fit_arrhenius.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.optimize import FIRE

from matsim_agents.backends.mlip.calculator import make_mlip_calculator
from matsim_agents.science.diffusion.arrhenius import fit_arrhenius
from matsim_agents.science.diffusion.md import DiffusionMDSettings, run_diffusion_md

A2_FS_TO_M2_S = 1e-5
AXES = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], float) / math.sqrt(3)


def calc_for(mlip):
    return make_mlip_calculator(mlip)


def bcc_fraction(atoms):
    """Fraction of atoms whose 14 nearest neighbours split 8 + 6 at the bcc ratio d2/d1 = 2/sqrt(3) (within 6 %).

    A perfect bcc crystal gives 1; hcp, fcc or a liquid give 0. Call it on time-averaged positions: instantaneous thermal
    displacements of 0.1-0.2 A alone lower it to 0.4-0.8, while averaging over a few ps keeps a crystal near 1.
    """
    from ase.neighborlist import neighbor_list

    i, d = neighbor_list("id", atoms, 1.25 * atoms.get_volume() ** (1 / 3) / round((len(atoms) / 2) ** (1 / 3)))
    good = 0
    for k in range(len(atoms)):
        r = np.sort(d[i == k])[:14]
        if len(r) < 14:
            continue
        first, second = r[:8].mean(), r[8:].mean()
        good += abs(second / first - 2 / math.sqrt(3)) < 0.06 * 2 / math.sqrt(3) and r[7] < 0.5 * (first + second) < r[8] + 0.15
    return good / len(atoms)


def lattice_at(element, a0, temperature, mlip, repeat, steps, seed):
    """Zero-pressure lattice constant of the perfect crystal; also an rms drift to detect melting."""
    atoms = bulk(element, "bcc", a=a0, cubic=True).repeat(repeat)
    atoms.calc = calc_for(mlip)
    rng = np.random.default_rng([seed, int(temperature)])
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
    Stationary(atoms)
    dyn = NPTBerendsen(atoms, timestep=2 * units.fs, temperature_K=temperature, pressure_au=0.0,
                       taut=100 * units.fs, taup=1000 * units.fs, compressibility_au=1 / (200 * units.GPa))
    a, pos = [], []
    dyn.attach(lambda: a.append(atoms.get_volume() ** (1 / 3) / repeat), interval=10)
    dyn.attach(lambda: pos.append(atoms.get_positions().copy()), interval=100)
    dyn.run(steps)
    tail = np.asarray(a[len(a) // 2:])
    half = len(pos) // 2
    drift = pos[-1] - pos[half]
    drift -= drift.mean(axis=0)
    mean = atoms.copy()
    mean.positions = np.mean(pos[-20:], axis=0)  # last 2 ps; ASE NPT does not wrap, and the cell barely changes
    return float(tail.mean()), float(np.sqrt(np.mean(np.sum(drift**2, axis=1)))), bcc_fraction(mean)


def sia_cell(element, a, repeat):
    host = bulk(element, "bcc", a=a, cubic=True).repeat(repeat)
    sites = host.positions.copy()
    i = int(np.argmin(np.linalg.norm(sites - host.cell.sum(axis=0) / 2, axis=1)))
    u = AXES[0]
    p = host.positions[i].copy()
    host += Atoms(element, positions=[p + 0.25 * a * u], cell=host.cell, pbc=True)
    host.positions[i] = p - 0.25 * a * u
    host.wrap()
    return host, sites


def track(frames, cell, sites, smooth=4):
    """Per frame: SIA centre (unwrapped, A) and axis index (0-3), or NaN / -1 where not unique."""
    inv = np.linalg.inv(cell)
    frames = np.asarray(frames)
    c = np.cumsum(np.concatenate([np.zeros_like(frames[:1]), frames]), axis=0)
    frames = (c[smooth:] - c[:-smooth]) / smooth  # ASE MD does not wrap, so frames are continuous

    def nearest(pos):
        f = (pos[:, None, :] - sites[None]) @ inv
        f -= np.round(f)
        d = f @ cell
        k = np.argmin(np.linalg.norm(d, axis=2), axis=1)
        return k, d[np.arange(len(pos)), k]

    centre, axis, prev = [], [], None
    for pos in frames:
        _, d = nearest(pos)
        shifted = pos - np.median(d, axis=0)
        k, _ = nearest(shifted)
        doubles = np.flatnonzero(np.bincount(k, minlength=len(sites)) == 2)
        if len(doubles) != 1:
            centre.append(np.full(3, np.nan)); axis.append(-1); continue
        pair = np.flatnonzero(k == doubles[0])
        bond = shifted[pair[1]] - shifted[pair[0]]
        f = bond @ inv
        f -= np.round(f)
        bond = f @ cell
        x = shifted[pair[0]] + 0.5 * bond  # midpoint of the two atoms (minimum image)
        if prev is not None:
            s = (x - prev) @ inv
            s -= np.round(s)
            x = prev + s @ cell
        centre.append(x); prev = x
        axis.append(int(np.argmax(np.abs(AXES @ (bond / np.linalg.norm(bond))))))
    return np.asarray(centre), np.asarray(axis)


def segments(axis, min_dwell):
    """Runs of constant orientation, after merging excursions shorter than min_dwell frames into their neighbours."""
    a = axis.copy()
    good = a >= 0
    idx = np.flatnonzero(good)
    a[~good] = np.interp(np.flatnonzero(~good), idx, a[idx]).round().astype(int) if len(idx) else -1
    runs = []
    start = 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[start]:
            runs.append([a[start], start, i]); start = i
    merged = []
    for r in runs:
        if merged and (r[2] - r[1] < min_dwell or r[0] == merged[-1][0]):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][2] - merged[0][1] < min_dwell:
        merged[1][1] = merged[0][1]; merged.pop(0)
    return [(int(o), s, e) for o, s, e in merged]


def analyse(centre, axis, frame_fs, min_dwell_fs=1000.0):
    ok = np.isfinite(centre).all(axis=1)
    path = centre.copy()
    for k in range(3):
        i = np.arange(len(path))
        path[:, k] = np.interp(i, i[ok], centre[ok, k])
    segs = segments(axis, max(1, int(round(min_dwell_fs / frame_fs))))
    t_total = len(path) * frame_fs
    # 1D glide: displacement along the segment axis over a lag well inside each segment.
    lag = max(2, int(round(200.0 / frame_fs)))
    num, den = 0.0, 0
    for o, s, e in segs:
        if e - s <= lag:
            continue
        dx = (path[s + lag:e] - path[s:e - lag]) @ AXES[o]
        num += float(np.sum(dx**2)); den += len(dx)
    d1 = num / den / (2 * lag * frame_fs) * A2_FS_TO_M2_S if den else float("nan")
    n_rot = len(segs) - 1
    # 3D tracer D of the defect from the whole path (block mean of the MSD slope).
    blocks = np.array_split(path, 4)
    d3 = []
    for b in blocks:
        n = len(b) // 2
        lags = np.arange(max(1, n // 5), n)
        msd = np.array([np.mean(np.sum((b[l:] - b[:-l]) ** 2, axis=1)) for l in lags])
        d3.append(np.polyfit(lags * frame_fs, msd, 1)[0] / 6 * A2_FS_TO_M2_S)
    return {"located_fraction": float(ok.mean()), "time_ps": t_total * 1e-3, "n_segments": len(segs), "n_rotations": n_rot,
            "rotation_rate_per_s": n_rot / (t_total * 1e-15) if n_rot else 0.0,
            "mean_segment_ps": float(np.mean([e - s for _, s, e in segs]) * frame_fs * 1e-3),
            "D1D_m2_s": d1, "D3D_m2_s": float(np.mean(d3)), "D3D_block_stderr_m2_s": float(np.std(d3, ddof=1) / 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("element"); ap.add_argument("out", type=Path)
    ap.add_argument("--logdir", required=True); ap.add_argument("--a0", type=float, required=True)
    ap.add_argument("--temperatures", type=float, nargs="+", required=True)
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--ps", type=float, default=500.0, help="NVE production time per run (ps)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cap = json.loads((Path(a.logdir) / "newhead.json").read_text())["max_neighbours"]
    mlip = {"backend": "hydragnn", "logdir": a.logdir, "checkpoint": "ft_model.pk", "device": a.device, "precision": "fp64",
            "max_neighbours": cap, "magnetic_moments": {"Cr": 0.914202}}
    if a.element == "Cr":
        mlip.update(moment_pattern="random_signs", moment_pattern_seed=7)
    rp = a.out / "sia-rigorous.json"
    rep = json.loads(rp.read_text()) if rp.exists() else {"element": a.element, "runs": {}}
    rep.update(model=a.logdir, repeat=a.repeat, n_atoms=2 * a.repeat**3 + 1, production_ps=a.ps, a0_A=a.a0)
    frame_fs = 50.0
    steps = int(a.ps * 1000 / 2)
    for t in a.temperatures:
        for seed in a.seeds:
            key = f"{t:g}K-r{a.repeat}-seed{seed}"
            if key in rep["runs"]:
                continue
            aT, drift, bcc_perfect = lattice_at(a.element, a.a0, t, mlip, a.repeat, 20000, seed)
            run = {"T_K": t, "seed": seed, "repeat": a.repeat, "lattice_A": aT, "perfect_rms_drift_A": drift,
                   "bcc_fraction_perfect": bcc_perfect}
            if drift > 1.0:
                run["problems"] = ["perfect crystal not solid in the model at this temperature"]
            elif bcc_perfect < 0.8:
                run["problems"] = [f"perfect crystal lost bcc order (bcc fraction {bcc_perfect:.2f}): not bcc at this temperature in the model"]
            else:
                atoms, sites = sia_cell(a.element, aT, a.repeat)
                atoms.calc = calc_for(mlip)
                FIRE(atoms, logfile=None).run(fmax=0.05, steps=300)
                settings = DiffusionMDSettings(timestep_fs=2.0, equilibration_steps=5000, production_steps=steps,
                                               sample_every=int(frame_fs / 2), equilibration_friction_inv_ps=10.0, seed=seed)
                traj = run_diffusion_md(atoms, lambda: calc_for(mlip), t, settings)
                centre, axis = track(traj.positions_A, np.asarray(traj.cells_A[0]), sites)
                run.update(analyse(centre, axis, frame_fs), mean_T_K=traj.mean_temperature_K, problems=list(traj.problems))
                last = atoms.copy()
                last.positions = np.mean(traj.positions_A[-40:], axis=0)  # last 2 ps (frames 50 fs apart)
                last.wrap()
                run["bcc_fraction_end"] = bcc_fraction(last)
                if run["bcc_fraction_end"] < 0.8:
                    run["problems"].append(f"defect cell lost bcc order during MD (bcc fraction {run['bcc_fraction_end']:.2f})")
            rep["runs"][key] = run
            rp.write_text(json.dumps(rep, indent=1) + "\n")
            print(a.element, key, {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in run.items() if k not in ("seed", "T_K")}, flush=True)
    summarise(rep)
    rp.write_text(json.dumps(rep, indent=1) + "\n")


def summarise(rep):
    by_t = {}
    for r in rep["runs"].values():
        if r.get("problems") or r.get("located_fraction", 0) < 0.9 or r.get("repeat") != rep["repeat"]:
            continue
        by_t.setdefault(r["T_K"], []).append(r)
    out = {}
    for t, rs in sorted(by_t.items()):
        row = {"runs": len(rs)}
        for q in ("D1D_m2_s", "D3D_m2_s", "rotation_rate_per_s"):
            v = np.array([r[q] for r in rs], float)
            row[q] = float(np.mean(v)); row[q + "_sem"] = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        row["rotations_total"] = int(sum(r["n_rotations"] for r in rs))
        out[f"{t:g}"] = row
    rep["per_temperature"] = out
    fits = {}
    for q in ("D1D_m2_s", "D3D_m2_s", "rotation_rate_per_s"):
        pts = [(float(t), r[q], r[q + "_sem"]) for t, r in out.items() if r[q] > 0 and (q != "rotation_rate_per_s" or r["rotations_total"] >= 5)]
        if len(pts) >= 3:
            sig = [s if math.isfinite(s) and s > 0 else 0.2 * v for _, v, s in pts]
            sig = [max(s, 0.05 * v) for (_, v, _), s in zip(pts, sig)]
            f = fit_arrhenius([p[0] for p in pts], [p[1] for p in pts], sig)
            fits[q] = {"Ea_eV": f.activation_energy_eV, "Ea_sigma_eV": f.activation_energy_sigma_eV, "prefactor": f.prefactor_m2_s,
                       "temperatures_K": f.temperatures_K, "reduced_chi2": f.reduced_chi2, "problems": f.problems}
    rep["arrhenius"] = fits
    print(rep["element"], "per T:", {t: {k: f"{v:.3g}" for k, v in r.items()} for t, r in out.items()}, flush=True)
    for q, f in fits.items():
        print(rep["element"], q, f"Ea = {f['Ea_eV']:.3f} +- {f['Ea_sigma_eV']:.3f} eV", f["problems"], flush=True)


def combine(paths, out):
    """Pool the runs of several per-seed reports of one element and cell size into one report, then fit."""
    reps = [json.loads(Path(p).read_text()) for p in paths]
    rep = {k: v for k, v in reps[0].items() if k not in ("runs", "per_temperature", "arrhenius")}
    rep["runs"] = {}
    for p, r in zip(paths, reps):
        for k, v in r["runs"].items():
            rep["runs"][f"{Path(p).parent.name}:{k}"] = v
    rep["combined_from"] = [str(p) for p in paths]
    summarise(rep)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "combine":
        sys.exit(combine(sys.argv[3:], sys.argv[2]))
    sys.exit(main())
