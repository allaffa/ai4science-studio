"""vc-relax the start cells of a round with QE; same arguments as finetune_round0.py relax.

FRAMES_FILE limits the run to the listed frames. Interrupted relaxations resume from their QE checkpoint.
RELAX_TRUST=ini,max sets the BFGS trust radii (bohr). <round>/restart/<relax id>.json, if present, gives the starting geometry.
"""

import argparse
import json
import os
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(os.environ["PROJECT_ROOT"])
sys.path[:0] = [str(REPO / "scripts" / "datasets"), str(REPO / "src")]
import finetune_round0 as f0  # noqa: E402
from ase.io import read  # noqa: E402
from matsim_agents.backends.dft.config import QEBackendConfig  # noqa: E402
from matsim_agents.backends.dft.qe import QEBackend  # noqa: E402
from matsim_agents.backends.dft.qe_relax import run_pw, write_pw_input  # noqa: E402
from matsim_agents.core.fileio import atomic_write_text  # noqa: E402
from matsim_agents.core.yamlio import load_yaml_mapping  # noqa: E402
from matsim_agents.execution.placement import ProcessLaunch  # noqa: E402

nq = f0.nq
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["relax"])
for name in ("--round-dir", "--qe-config"):
    ap.add_argument(name, required=True)
ap.add_argument("--host", default=socket.gethostname().split(".")[0])
ap.add_argument("--shard", default="0/1")
for name, default in (("--slots", 8), ("--ranks", 1), ("--threads", 4), ("--gpus-per-slot", 1), ("--node-devices", 8)):
    ap.add_argument(name, type=int, default=default)
args = ap.parse_args()

round_dir = Path(args.round_dir).resolve()
cfg = QEBackendConfig(**load_yaml_mapping(args.qe_config)).model_copy(update={"kpts": f0.KPTS})
settings_sha = nq.qe_settings_fingerprint(cfg)
frames = read(round_dir / "structures.extxyz", index=":", format="extxyz")
if os.environ.get("FRAMES_FILE"):
    wanted = Path(os.environ["FRAMES_FILE"]).read_text().split()
    by_id = {f.info["frame_id"]: f for f in frames}
    frames = [by_id[i] for i in wanted]
i, n = map(int, args.shard.split("/"))
frames = frames[i::n]


def result_path(f):
    return round_dir / "relax" / f.info["frame_id"].replace("-start-", "-relax-") / "result.json"


todo = []
for f in frames:
    rec = nq._read_result(result_path(f))
    if rec and (rec["start_structure_sha256"], rec["qe_settings_sha256"]) != (nq.structure_fingerprint(f), settings_sha):
        raise SystemExit(f"[relax] refused: {result_path(f)} is of another structure or QE protocol")
    if not (rec and rec["converged"]):
        todo.append(f)
print(f"[relax] {len(frames)} frames, {len(todo)} to run", flush=True)


def run(slot, f):
    wd = result_path(f).parent
    wd.mkdir(parents=True, exist_ok=True)
    magnetic = nq.magnetic_config(f)
    atoms, mcfg = magnetic if magnetic is not None else (f, None)
    geometry = round_dir / "restart" / f"{wd.name}.json"
    if geometry.exists():
        g = json.loads(geometry.read_text())
        assert g["symbols"] == atoms.get_chemical_symbols()
        atoms = atoms.copy()
        atoms.set_cell(g["final_cell_A"])
        atoms.positions = g["final_positions_A"]
    s = QEBackend(cfg)._settings_for(atoms)
    s.calculation = "vc-relax"
    s.forc_conv_thr_ry_au = 1.0e-4
    s.etot_conv_thr_ry = 1.0e-5
    s.extra_cell = {"cell_dofree": "all", "press_conv_thr": 0.2}
    if os.environ.get("RELAX_TRUST"):
        ini, top = map(float, os.environ["RELAX_TRUST"].split(","))
        s.extra_ions = {"trust_radius_ini": ini, "trust_radius_max": top}
    inp = wd / "pw.in"
    write_pw_input(atoms, s, str(inp), prefix="pwscf", outdir="./tmp", magnetic_config=mcfg)
    devices = tuple(slot * args.gpus_per_slot + k for k in range(args.gpus_per_slot))
    launch = ProcessLaunch(hosts=(args.host,), ranks_per_node=args.ranks, threads_per_rank=args.threads,
                           devices=devices, node_devices=args.node_devices)
    argv = ["bash", str(cfg.pw_wrapper), str(wd), str(cfg.pw_bin), "{input}", *launch.wrapper_args()]
    t0 = time.time()
    res = run_pw(str(inp), str(wd), argv, timeout_sec=cfg.timeout_sec, env=launch.environment(), checkpoint=cfg.checkpoint)
    try:
        final = read(wd / "pw.out", index=-1, format="espresso-out")
    except Exception:  # noqa: BLE001 - a stopped segment may end mid-step
        final = None
    old = nq._read_result(wd / "result.json") or {}
    rec = {
        "frame_id": wd.name,
        "from_frame": f.info["frame_id"],
        "mag": f.info["mag"],
        "qe_settings_sha256": settings_sha,
        "start_structure_sha256": nq.structure_fingerprint(f),
        "restart_geometry": str(geometry) if geometry.exists() else None,
        "converged": bool(res.converged),
        "checkpoint_status": res.checkpoint_status,
        "return_code": res.return_code,
        "energy_eV": res.final_energy_ev,
        "bfgs_steps": res.bfgs_steps,
        "symbols": f.get_chemical_symbols(),
        "final_cell_A": None if final is None else final.cell.array.tolist(),
        "final_positions_A": None if final is None else final.positions.tolist(),
        "total_wall_sec": old.get("total_wall_sec", 0.0) + time.time() - t0,
    }
    atomic_write_text(wd / "result.json", json.dumps(rec, indent=1) + "\n")
    print(f"[relax] {wd.name} converged={res.converged} status={res.checkpoint_status} steps={res.bfgs_steps} "
          f"t={rec['total_wall_sec'] / 3600:.2f}h", flush=True)
    return rec


with ThreadPoolExecutor(max_workers=args.slots) as pool:
    done = [x for xs in pool.map(lambda k: [run(k, f) for f in todo[k :: args.slots]], range(args.slots)) for x in xs]
bad = [x["frame_id"] for x in done if not x["converged"]]
print(f"[relax] done: {len(done) - len(bad)} converged, not converged: {bad}")
raise SystemExit(1 if bad else 0)
