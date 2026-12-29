"""Self-interstitial diffusion of the bcc host elements with the qualified m3 model.

    python sia_diffusion.py ELEMENT OUT_DIR [--temperatures 1200 1600 2000 2400] [--steps N] [--seeds 1 2]

Three things the campaign's host_properties diffusion stage does not do, and why each matters:
- Volume per temperature. The stage runs every temperature at the 0 K lattice constant, which compresses the cell by
  1-2 % at 2,000 K and lowers the migration rate. Here the lattice constant at each T comes from a zero-pressure
  NPT run of the perfect crystal with the same model; the defect MD then runs in that cell.
- The defect itself is followed. Atom MSD with 1 interstitial in 128 sites is about 1/129 of the interstitial's and
  reaches the stage's diffusive threshold only after nanoseconds. Here the interstitial is located in every frame
  (the Wigner-Seitz cell of the perfect lattice holding two atoms), its path is unwrapped, and D_SIA comes from its
  MSD; the atom tracer D is reported beside it as a cross-check (it should be about D_SIA / N times a correlation
  factor).
- Repeats. Several independent trajectories per temperature (seeds), so D carries a spread between runs, not only
  the block error within one run.

Cr: disordered local moments (seeded random signs, the campaign's high-temperature Cr state; Cr's Neel temperature
is 311 K). The engine's AFM sublattice pattern cannot be put on an interstitial cell (odd cycles). Hf is skipped:
its ground state is hcp, the bcc phase is stable only above 2,016 K, and the model's bcc Hf is dynamically unstable.
The MD itself is the engine's: Langevin equilibration with a temperature check, energy-matched NVE production
(matsim_agents.science.diffusion.md); D and the Arrhenius fit use matsim_agents.science.diffusion.msd/arrhenius.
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

from matsim_agents.backends.mlip.calculator import make_mlip_calculator
from matsim_agents.science.diffusion.arrhenius import fit_arrhenius
from matsim_agents.science.diffusion.md import DiffusionMDSettings, run_diffusion_md
from matsim_agents.science.diffusion.msd import analyze_diffusion

A2_PER_FS_TO_M2_PER_S = 1e-5
REPEAT = 4  # 4x4x4 cubic cells: 128 sites + 1 interstitial


def calculator(mlip):
    return make_mlip_calculator(mlip)


def lattice_at(element, a0, temperature, mlip, steps, seed):
    """Mean lattice constant of the perfect crystal at zero pressure: NPT Berendsen, shape fixed, cubic cell."""
    atoms = bulk(element, "bcc", a=a0, cubic=True).repeat(REPEAT)
    atoms.calc = calculator(mlip)
    rng = np.random.default_rng([seed, int(temperature)])
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=rng)
    Stationary(atoms)
    # Compressibility of the model's bulk modulus (~180-300 GPa); taup 1 ps relaxes a 2 % strain in a few ps.
    dyn = NPTBerendsen(atoms, timestep=2 * units.fs, temperature_K=temperature, pressure_au=0.0,
                       taut=100 * units.fs, taup=1000 * units.fs, compressibility_au=1 / (200 * units.GPa))
    a, pos = [], []
    dyn.attach(lambda: a.append(atoms.get_volume() ** (1 / 3) / REPEAT), interval=10)
    dyn.attach(lambda: pos.append(atoms.get_positions().copy()), interval=100)
    dyn.run(steps)
    tail = np.asarray(a[len(a) // 2:])
    # A crystal keeps every atom near its site; a liquid's atoms wander off within picoseconds.
    half = len(pos) // 2
    drift = pos[-1] - pos[half] - (pos[-1] - pos[half]).mean(axis=0)
    rms = float(np.sqrt(np.mean(np.sum(drift**2, axis=1))))
    return float(tail.mean()), float(tail.std() / math.sqrt(max(1, len(tail) // 50))), rms


def sia_cell(element, a, direction=(1, 1, 1)):
    host = bulk(element, "bcc", a=a, cubic=True).repeat(REPEAT)
    sites = host.positions.copy()
    centre = host.cell.sum(axis=0) / 2
    i = int(np.argmin(np.linalg.norm(sites - centre, axis=1)))
    u = np.asarray(direction, float) / np.linalg.norm(direction)
    p = host.positions[i].copy()
    host.positions[i] = p - 0.25 * a * u
    host += Atoms(element, positions=[p + 0.25 * a * u], cell=host.cell, pbc=True)
    host.wrap()
    return host, sites


def defect_path(frames, cell, sites):
    """Centre of the doubly occupied Wigner-Seitz cell per frame, unwrapped (minimum-image steps).

    Each frame is first shifted by the median displacement of its atoms from their nearest sites, so a drift of the
    whole crystal against the reference lattice cannot move atoms into the wrong cell. A frame where vibration leaves
    no single doubly occupied cell is a gap, bridged in sia_diffusivity. ASE MD does not wrap positions, so the
    frames are continuous and can be averaged.
    """
    inv = np.linalg.inv(cell)

    def nearest(pos):
        frac = (pos[:, None, :] - sites[None, :, :]) @ inv
        frac -= np.round(frac)
        d = frac @ cell
        k = np.argmin(np.linalg.norm(d, axis=2), axis=1)
        return k, d[np.arange(len(pos)), k]

    out, prev = [], None
    # A 4-frame (100 fs) running mean of the unwrapped positions removes most of the thermal vibration before locating.
    frames = np.asarray(frames)
    kernel = 4
    smooth = np.cumsum(np.concatenate([np.zeros_like(frames[:1]), frames]), axis=0)
    frames = (smooth[kernel:] - smooth[:-kernel]) / kernel
    for pos in frames:
        _, d = nearest(pos)
        k, _ = nearest(pos - np.median(d, axis=0))
        doubles = np.flatnonzero(np.bincount(k, minlength=len(sites)) == 2)
        if len(doubles) != 1:
            out.append(np.full(3, np.nan))
            continue
        x = sites[doubles[0]]
        if prev is not None:
            step = (x - prev) @ inv
            step -= np.round(step)
            x = prev + step @ cell
        out.append(x)
        prev = x
    return np.asarray(out)


def sia_diffusivity(path, frame_fs, n_blocks=4, window=(0.2, 0.8)):
    """D of the interstitial from its MSD, fitted over the middle of the lag range per block; mean and spread."""
    ok = np.isfinite(path).all(axis=1)
    frac_ok = float(ok.mean())
    if ok.sum() < 10:
        return {"D_m2_s": float("nan"), "D_stderr_m2_s": float("nan"), "loglog_slope": float("nan"),
                "located_fraction": frac_ok, "msd_end_A2": float("nan")}
    good = path.copy()
    for k in range(3):  # bridge the few frames where the defect sits between cells
        idx = np.arange(len(good))
        good[:, k] = np.interp(idx, idx[ok], path[ok, k])
    blocks = np.array_split(good, n_blocks)
    ds, slopes = [], []
    for b in blocks:
        n = len(b) // 2
        lags = np.arange(1, n)
        msd = np.array([np.mean(np.sum((b[l:] - b[:-l]) ** 2, axis=1)) for l in lags])
        lo, hi = int(window[0] * len(lags)), int(window[1] * len(lags))
        t = lags * frame_fs
        ds.append(np.polyfit(t[lo:hi], msd[lo:hi], 1)[0] / 6 * A2_PER_FS_TO_M2_PER_S)
        slopes.append(np.polyfit(np.log(t[lo:hi]), np.log(msd[lo:hi]), 1)[0])
    ds = np.asarray(ds)
    return {"D_m2_s": float(ds.mean()), "D_stderr_m2_s": float(ds.std(ddof=1) / math.sqrt(len(ds))),
            "loglog_slope": float(np.mean(slopes)), "located_fraction": frac_ok,
            "msd_end_A2": float(np.sum((good[-1] - good[0]) ** 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("element")
    ap.add_argument("out", type=Path)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--a0", type=float, required=True, help="the model's relaxed 0 K lattice constant (A)")
    ap.add_argument("--temperatures", type=float, nargs="+", default=[1200, 1600, 2000, 2400])
    ap.add_argument("--steps", type=int, default=150000, help="NVE production steps of 2 fs per run")
    ap.add_argument("--npt-steps", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cap = json.loads((Path(a.logdir) / "newhead.json").read_text())["max_neighbours"]
    mlip = {"backend": "hydragnn", "logdir": a.logdir, "checkpoint": "ft_model.pk", "device": a.device,
            "precision": "fp64", "max_neighbours": cap, "magnetic_moments": {"Cr": 0.914202}}
    if a.element == "Cr":
        mlip.update(moment_pattern="random_signs", moment_pattern_seed=7)
    report_path = a.out / "sia-diffusion.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"element": a.element, "runs": {}}
    report.update(model=a.logdir, max_neighbours=cap, moment_pattern=mlip.get("moment_pattern", "element"),
                  a0_A=a.a0, cell=f"{REPEAT}x{REPEAT}x{REPEAT} bcc + 1 <111> interstitial", production_ps=a.steps * 2e-3)
    settings = DiffusionMDSettings(timestep_fs=2.0, equilibration_steps=5000, production_steps=a.steps, sample_every=25,
                                   equilibration_friction_inv_ps=10.0, max_equilibration_extensions=2)
    for t in a.temperatures:
        for seed in a.seeds:
            key = f"{t:g}K-seed{seed}"
            if key in report["runs"]:
                continue
            aT, aT_err, perfect_rms = lattice_at(a.element, a.a0, t, mlip, a.npt_steps, seed)
            if perfect_rms > 1.0:
                report["runs"][key] = {"T_K": t, "seed": seed, "lattice_A": aT, "perfect_rms_drift_A": perfect_rms,
                                       "md_problems": ["perfect crystal not solid at this temperature in the model"]}
                report_path.write_text(json.dumps(report, indent=1) + "\n")
                print(a.element, key, f"a={aT:.4f} perfect crystal drift {perfect_rms:.2f} A: not solid, skipped", flush=True)
                continue
            atoms, sites = sia_cell(a.element, aT)
            atoms.calc = calculator(mlip)
            from ase.optimize import FIRE
            FIRE(atoms, logfile=None).run(fmax=0.05, steps=300)
            sites = sites  # the perfect-lattice sites of this cell
            traj = run_diffusion_md(atoms, lambda: calculator(mlip), t, settings.model_copy(update={"seed": seed}))
            path = defect_path(traj.positions_A, np.asarray(traj.cells_A[0]), sites)
            sia = sia_diffusivity(path, traj.frame_interval_fs)
            tracer = analyze_diffusion(traj.positions_A, traj.cells_A, traj.frame_interval_fs, {"all": list(range(len(atoms)))},
                                       masses=traj.masses, min_msd_A2=0.02).estimates["all"]
            report["runs"][key] = {"T_K": t, "seed": seed, "lattice_A": aT, "lattice_err_A": aT_err, "perfect_rms_drift_A": perfect_rms,
                                   "mean_T_K": traj.mean_temperature_K, "md_problems": traj.problems, "sia": sia,
                                   "tracer_D_m2_s": tracer.diffusivity_m2_s, "tracer_slope": tracer.loglog_slope}
            report_path.write_text(json.dumps(report, indent=1) + "\n")
            print(a.element, key, f"a={aT:.4f} D_SIA={sia['D_m2_s']:.3e} slope={sia['loglog_slope']:.2f} "
                  f"located={sia['located_fraction']:.2f} N*D_tracer={tracer.diffusivity_m2_s * len(atoms):.3e}", flush=True)
    per_t = {}
    for r in report["runs"].values():
        # Kept: solid, defect located, linear MSD, and a path of at least 10 nearest-neighbour hops (about 75 A^2).
        if (not r["md_problems"] and r["sia"]["located_fraction"] > 0.9 and 0.8 < r["sia"]["loglog_slope"] < 1.2
                and r["sia"]["msd_end_A2"] > 75):
            per_t.setdefault(r["T_K"], []).append(r["sia"]["D_m2_s"])
    ts = sorted(per_t)
    report["per_temperature"] = {f"{t:g}": {"D_m2_s": float(np.mean(per_t[t])), "spread_m2_s": float(np.std(per_t[t])),
                                           "runs": len(per_t[t])} for t in ts}
    if len(ts) >= 3:
        ds = [np.mean(per_t[t]) for t in ts]
        sig = [max(np.std(per_t[t]) / math.sqrt(len(per_t[t])), 0.1 * np.mean(per_t[t])) for t in ts]
        fit = fit_arrhenius(ts, ds, sig)
        report["arrhenius"] = fit.model_dump(mode="json")
        print(a.element, f"Ea = {fit.activation_energy_eV:.3f} +- {fit.activation_energy_sigma_eV:.3f} eV, "
              f"D0 = {fit.prefactor_m2_s:.3e} m2/s", fit.problems, flush=True)
    else:
        report["arrhenius"] = None
        print(a.element, f"only {len(ts)} usable temperatures", flush=True)
    report_path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
