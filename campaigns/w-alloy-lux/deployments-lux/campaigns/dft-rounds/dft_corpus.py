"""One cumulative record of every DFT label of the campaign. Frames are added, never dropped.

  python dft_corpus.py update <corpus dir>            add all newly converged frames
  python dft_corpus.py status <corpus dir>            per round: converged, recorded, used; exit 1 if a label is missing
  python dft_corpus.py export <corpus dir> <out dir>  update, check, then write train/validation/test sets
  python dft_corpus.py sets <corpus dir>              every exported set: time, folder, frames per split, ids file

<corpus dir>/exports.json lists every export with the frame ids of its training split (export-<time>.json);
<corpus dir>/sets/latest links to the set of the newest model, which campaign.yaml MATSIM_FT_DATA names.

<corpus dir>/sources.json:
  files    [{path, role}]          labelled extxyz; role train, validation or test:<name>
  rounds   [{path, structures?, test?}]   test: a file of held-out frame ids (text, or json with a "test" list)
  relaxations  [{path, held_out?}]        steps of <path>/relax and <path>/superseded; held_out: relax ids never trained on
  exclude  {frame id: reason}, also for a converged result that has no usable label
  ignored_rounds  {path: reason}
  extras   directory with the reference files a training set needs (linked into every export)
ledger.json has one entry per frame: source, role and, for a frame that is not trained on, the reason.
A relaxation step is trained on when an atom moved 0.05 A or the cell strained 0.3 % from every other trained step of
that relaxation; the others are recorded as similar, because training on near copies is repetition.
Every frame is used once per epoch. Owner rule (2026-12-23): entries x epochs stays below 200 per frame.
MATSIM_AGENTS_REPO: engine checkout, for its label collector.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.units import GPa

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relax_steps  # noqa: E402

HELD = ("validation", "test:")
NOT_USED = {"excluded", "duplicate", "similar"}
MAX_PRESSURE_GPA, MAX_FORCE = 100, 50  # beyond this the optimiser stepped into overlapping atoms


def same_geometry(a, b, tol=2e-3):
    if a.get_chemical_symbols() != b.get_chemical_symbols() or np.abs(a.cell.array - b.cell.array).max() > tol:
        return False
    d = a.get_scaled_positions() - b.get_scaled_positions()
    return np.abs((d - np.round(d)) @ a.cell.array).max() < tol


def moments(a):
    return np.abs(a.get_magnetic_moments()) if "magmoms" in a.calc.results else np.zeros(len(a))


def same_labels(a, b):
    return (abs(a.get_potential_energy() - b.get_potential_energy()) / len(a) < 2e-4
            and np.abs(a.get_forces() - b.get_forces()).max() < 2e-3 and np.abs(moments(a) - moments(b)).max() < 0.05)


class Corpus:
    def __init__(self, ledger=None, frames=()):
        self.ledger = dict(ledger or {})
        self.frames = list(frames)
        if len(self.frames) != len(self.ledger) or {a.info["frame_id"] for a in self.frames} != set(self.ledger):
            raise ValueError("frames and ledger do not match")
        self.by_id = {a.info["frame_id"]: a for a in self.frames}
        self.by_formula = defaultdict(list)
        for a in self.frames:
            self.by_formula[a.get_chemical_formula()].append(a)

    def role(self, a):
        return self.ledger[a.info["frame_id"]]["role"]

    def add(self, a, source, role="train", exclude=None):
        """Record one labelled frame; a known id keeps its first label and role."""
        fid = a.info["frame_id"]
        if fid in self.ledger:
            if not same_labels(a, self.by_id[fid]):
                self.ledger[fid].setdefault("other_results", {})[source] = "label differs from the recorded one"
            return False
        entry = {"source": source, "role": role, "added": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        twins = [b for b in self.by_formula[a.get_chemical_formula()] if same_geometry(a, b)]
        trained = [b for b in twins if self.role(b) == "train"]
        held = [b for b in twins if self.role(b).startswith(HELD)]
        if exclude or not np.isfinite(a.get_forces()).all():
            entry.update(role="excluded", reason=exclude or "forces are not finite")
        elif role != "train" and trained:
            entry.update(role="excluded", reason=f"held-out frame with the geometry of training frame {trained[0].info['frame_id']}")
        elif role == "train" and held:
            entry.update(role="excluded", reason=f"geometry of held-out frame {held[0].info['frame_id']}")
        elif role == "train" and (same := next((b for b in trained if same_labels(a, b)), None)) is not None:
            entry.update(role="duplicate", reason=f"same calculation as {same.info['frame_id']}")
        self.ledger[fid] = entry
        self.frames.append(a)
        self.by_id[fid] = a
        self.by_formula[a.get_chemical_formula()].append(a)
        return True

    def select(self, role):
        return [a for a in self.frames if self.role(a) == role]


def write_atomic(path, text=None, frames=None):
    tmp = path.with_name(path.name + ".tmp")
    if frames is None:
        tmp.write_text(text)
    else:
        write(tmp, frames, format="extxyz")
    os.replace(tmp, path)


def load(root):
    if not (root / "ledger.json").exists():
        return Corpus()
    return Corpus(json.loads((root / "ledger.json").read_text()), read(root / "frames.extxyz", index=":"))


def save(root, corpus):
    old = json.loads((root / "ledger.json").read_text()) if (root / "ledger.json").exists() else {}
    if lost := set(old) - set(corpus.ledger):
        raise ValueError(f"refused: {len(lost)} recorded frames would be lost, e.g. {sorted(lost)[:3]}")
    write_atomic(root / "frames.extxyz", frames=corpus.frames)
    if {a.info["frame_id"] for a in read(root / "frames.extxyz", index=":")} != set(corpus.ledger):
        raise ValueError("frames.extxyz was not written completely")
    write_atomic(root / "ledger.json", json.dumps(corpus.ledger, indent=0) + "\n")


def round_paths(r):
    root = Path(r["path"])
    return Path(r["structures"]) if "structures" in r else root / "structures.extxyz", root / "runs"


def converged_ids(runs):
    out = set()
    for p in runs.glob("*/result.json"):
        try:
            if json.loads(p.read_text()).get("converged") is True:
                out.add(p.parent.name)
        except ValueError:
            continue  # being written
    return out


def test_ids(r):
    if "test" not in r:
        return set()
    text = Path(r["test"]).read_text()
    return set(json.loads(text)["test"]) if r["test"].endswith(".json") else set(text.split())


def collect(r, scratch):
    """Labelled frames of one round, checked against their structure and settings fingerprints by the engine."""
    engine = Path(os.environ["MATSIM_AGENTS_REPO"])
    structures, runs = round_paths(r)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        out = Path(tmp) / "labelled.extxyz"
        p = subprocess.run([sys.executable, str(engine / "scripts/datasets/near_equilibrium_qe.py"), "collect", "--structures", str(structures),
                            "--workdir", str(runs), "--out", str(out)], capture_output=True, text=True, check=False,
                           env={**os.environ, "PYTHONPATH": str(engine / "src")})
        if not out.exists():
            raise RuntimeError(f"{r['path']}: {(p.stdout + p.stderr)[-600:]}")
        return read(out, index=":") if out.stat().st_size else []


def relaxation_steps(r):
    """[(relax id, atoms)] of every labelled step, the closing SCF of a finished run first."""
    root, out = Path(r["path"]), []
    for p in sorted([*root.glob("relax/*/pw.out"), *root.glob("superseded/*/*/pw.out")]):
        if not relax_steps.same_settings(p.parent / "pw.in"):
            continue
        rid = re.split(r"\.(?:try|\d{4}T)", p.parent.name)[0]
        out += [(not m["final_scf"], rid, m["step"], a) for a, m in relax_steps.steps(p)]
    seen, unique = set(), []
    for _, rid, _, a in sorted(out, key=lambda x: x[:3]):
        fid = relax_steps.step_id(rid, a)
        if fid not in seen:
            seen.add(fid)
            unique.append((rid, fid, a))
    return unique


def add_relaxations(corpus, r):
    settings = {json.loads(p.read_text()).get("qe_settings_sha256") for p in Path(r["path"]).glob("relax/*/result.json")} - {None}
    if len(settings) > 1:
        raise ValueError(f"{r['path']}: relaxations with different DFT settings")
    kept = defaultdict(list)
    for a in corpus.frames:
        if "-step-" in a.info["frame_id"] and corpus.role(a) == "train":
            kept[a.info["frame_id"].split("-step-")[0]].append(a)
    for rid, fid, a in relaxation_steps(r):
        if fid in corpus.ledger:
            continue
        a.info.update(frame_id=fid, family=rid.split("-")[1], set="2-relax-steps", mag="nm", kpts="6 6 6", dft_backend="qe",
                      qe_settings_sha256=next(iter(settings)))
        near = next((b for b in kept[rid] if not relax_steps.differs(b, a)), None)
        reason = None
        held = next((b for b in corpus.by_formula[a.get_chemical_formula()] if corpus.role(b).startswith(HELD)
                     and a.get_chemical_symbols() == b.get_chemical_symbols() and not relax_steps.differs(b, a)), None)
        if rid in r.get("held_out", []):
            reason = "relaxation of a cell whose displaced frames are a test set"
        elif held is not None:
            reason = f"nearly the geometry of held-out frame {held.info['frame_id']}"
        elif abs(a.get_stress()[:3].mean()) / GPa > MAX_PRESSURE_GPA or np.abs(a.get_forces()).max() > MAX_FORCE:
            reason = "overlapping atoms in a failed optimiser step"
        corpus.add(a, r["path"], "train", reason)
        entry = corpus.ledger[fid]
        if entry["role"] == "train" and near is not None:
            entry.update(role="similar", reason=f"nearly the geometry of {near.info['frame_id']}")
        elif entry["role"] == "train":
            kept[rid].append(a)


def update(root):
    src = json.loads((root / "sources.json").read_text())
    corpus = load(root)
    exclude = src.get("exclude", {})
    before = len(corpus.ledger)
    # Held-out files first, so that no training frame can take their geometry.
    for f in sorted(src.get("files", []), key=lambda f: f["role"] == "train"):
        for a in read(f["path"], index=":"):
            corpus.add(a, f["path"], f["role"], exclude.get(a.info["frame_id"]))
    for r in src.get("rounds", []):
        if converged_ids(round_paths(r)[1]) <= set(corpus.ledger):
            continue
        name, held = Path(r["path"]).name, test_ids(r)
        frames = collect(r, root)
        for a in sorted(frames, key=lambda a: a.info["frame_id"] not in held):
            fid = a.info["frame_id"]
            corpus.add(a, r["path"], f"test:{name}" if fid in held else "train", exclude.get(fid))
    for r in src.get("relaxations", []):
        add_relaxations(corpus, r)
    if len(corpus.ledger) > before or not (root / "ledger.json").exists():
        save(root, corpus)
    print(f"{len(corpus.ledger) - before} new frames, {len(corpus.ledger)} recorded:", dict(Counter(e["role"] for e in corpus.ledger.values())))
    return corpus


def status(root, corpus=None):
    """Print the account of every round; returns the converged frames that are not recorded."""
    src = json.loads((root / "sources.json").read_text())
    corpus = corpus or load(root)
    lost = []
    for r in src.get("rounds", []):
        structures, runs = round_paths(r)
        ids = converged_ids(runs)
        roles = Counter(corpus.ledger[f]["role"].split(":")[0] for f in ids if f in corpus.ledger)
        lost += (gone := sorted(ids - set(corpus.ledger) - set(src.get("exclude", {}))))
        print(f"{Path(r['path']).name:26s} runs {sum(1 for _ in runs.glob('*')):5d}  converged {len(ids):5d}  {dict(roles)}" + (f"  NOT RECORDED {len(gone)}" if gone else ""))
    for r in src.get("relaxations", []):
        ids = [fid for _, fid, _ in relaxation_steps(r)]
        lost += (gone := [f for f in ids if f not in corpus.ledger])
        print(f"{Path(r['path']).name:26s} relaxation steps {len(ids)}  {dict(Counter(corpus.ledger[f]['role'] for f in ids if f in corpus.ledger))}" + (f"  NOT RECORDED {len(gone)}" if gone else ""))
    known = {str(Path(r["path"]).resolve()) for r in [*src.get("rounds", []), *src.get("relaxations", [])]} | {str(Path(p).resolve()) for p in src.get("ignored_rounds", {})}
    for parent in sorted({Path(r["path"]).resolve().parent for r in src.get("rounds", [])}):
        for d in sorted(parent.glob("round-*")):
            if str(d.resolve()) not in known and (n := converged_ids(d / "runs")):
                print(f"{d.name:26s} NOT IN sources.json, {len(n)} converged")
                lost += sorted(n - set(corpus.ledger))
    print("not recorded:", len(lost), lost[:5])
    return lost


def export(root, out):
    for _ in range(5):  # jobs may finish frames between collecting and checking
        corpus = update(root)
        if not (lost := status(root, corpus)):
            break
    if lost:
        raise SystemExit("refused: converged DFT frames are missing from the corpus")
    train = corpus.select("train")
    ids = [a.info["frame_id"] for a in train]
    history = json.loads((root / "exports.json").read_text()) if (root / "exports.json").exists() else []
    if history and (lost := set(json.loads((root / history[-1]["ids"]).read_text())) - set(ids)):
        raise SystemExit(f"refused: {len(lost)} frames of the last training set are missing, e.g. {sorted(lost)[:3]}")
    out.mkdir(parents=True)
    src = json.loads((root / "sources.json").read_text())
    if "extras" in src:
        for item in Path(src["extras"]).iterdir():
            if not item.name.startswith(("train.", "validation.")):
                (out / item.name).symlink_to(item.resolve())
    for role in sorted({e["role"] for e in corpus.ledger.values()} - NOT_USED):
        name = role.removeprefix("test:") + ("-test" if role.startswith("test:") else "")
        path = out / f"{name}.extxyz"
        write(path, corpus.select(role), format="extxyz")
        side = Path(src.get("extras", "")) / f"{name}.extxyz.manifest.json"
        record = json.loads(side.read_text()) if side.exists() else {}
        record.update(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      augmentation={"rule": "every frame once per epoch", "corpus": str(root.resolve()), "frames": len(corpus.select(role))})
        write_atomic(out / f"{name}.extxyz.manifest.json", json.dumps(record, indent=2) + "\n")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_atomic(root / f"export-{stamp}.json", json.dumps(sorted(ids)) + "\n")
    history.append({"time": stamp, "out": str(out.resolve()), "train": len(ids), "ids": f"export-{stamp}.json"})
    write_atomic(root / "exports.json", json.dumps(history, indent=1) + "\n")
    print(f"exported {len(ids)} training frames to {out}" + (f" (last time {history[-2]['train']})" if len(history) > 1 else ""))


def sets(root):
    """[(time, folder, {split: frames}, ids file)] of every export; a moved or deleted folder shows as missing."""
    out = []
    for e in json.loads((root / "exports.json").read_text()) if (root / "exports.json").exists() else []:
        folder = Path(e["out"])
        counts = {}
        for m in sorted(folder.glob("*.extxyz.manifest.json")):
            counts[m.name.removesuffix(".extxyz.manifest.json")] = json.loads(m.read_text()).get("augmentation", {}).get("frames")
        out.append((e["time"], folder, counts or "missing", root / e["ids"]))
    return out


if __name__ == "__main__":
    what, root = sys.argv[1], Path(sys.argv[2])
    if what == "update":
        update(root)
    elif what == "sets":
        for row in sets(root):
            print(*row, sep="  ")
    elif what == "status":
        raise SystemExit(1 if status(root) else 0)
    elif what == "export":
        export(root, Path(sys.argv[3]))
    else:
        raise SystemExit(__doc__)
