import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROUNDS = Path(__file__).parents[1] / "campaigns/w-alloy-lux/deployments-lux/campaigns/dft-rounds"

try:
    import numpy as np
    from ase.build import bulk
    from ase.calculators.singlepoint import SinglePointCalculator
except ImportError:
    np = None


@unittest.skipIf(np is None, "needs ase")
class TrainingSetTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("build_training_set", ROUNDS / "build_training_set.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def frame(self, fid, shift=0.0, moment=0.0, force=0.0):
        a = bulk("Cr", "bcc", a=2.85, cubic=True)
        a.positions[0, 0] += shift
        a.calc = SinglePointCalculator(a, energy=-1.0, forces=np.full((2, 3), force), magmoms=np.array([moment, -moment]))
        a.info["frame_id"] = fid
        return a

    def test_one_calculation_under_two_names_is_kept_once(self):
        kept, dropped = self.mod.merge([self.frame("a"), self.frame("b"), self.frame("a", 0.1), self.frame("c", 0.2)], [])
        self.assertEqual([a.info["frame_id"] for a in kept], ["a", "c"])
        self.assertEqual(dropped, [["b", "a"], ["a", "a"]])

    def test_another_magnetic_state_is_not_a_repeat(self):
        kept, _ = self.mod.merge([self.frame("nm"), self.frame("afm", moment=1.0)], [])
        self.assertEqual(len(kept), 2)

    def test_a_test_frame_is_refused_by_id_and_by_geometry(self):
        for leak in (self.frame("held", 0.3), self.frame("renamed", 0.1, force=0.5)):
            with self.assertRaisesRegex(ValueError, "test frames"):
                self.mod.merge([self.frame("a"), leak], [self.frame("held", 0.1)])

    def test_non_finite_forces_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not finite"):
            self.mod.merge([self.frame("a", force=float("nan"))], [])


class SubmitTests(unittest.TestCase):
    def test_submit_scripts_only_print_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            for name, body in (("sbatch", f"touch {root}/submitted"), ("squeue", "true")):
                (root / "bin" / name).write_text(f"#!/bin/bash\n{body}\n")
                (root / "bin" / name).chmod(0o755)
            (root / "round").mkdir()
            (root / "round/structures.extxyz").write_text("x\n")
            (root / "frames.txt").write_text("r2-bin-W53Ta1-sub01-start-nm\n")
            env = {**os.environ, "PATH": f"{root}/bin:{os.environ['PATH']}", "USER": "tester", "ACCOUNT": "acct", "MATSIM_PY": "python3",
                   "MATSIM_AGENTS_REPO": directory, "MATSIM_PSEUDO_DIR": directory, "PW_BIN": "/bin/true"}
            env.pop("SUBMIT", None)
            for script, extra in (("submit_relax.sh", []), ("submit_label.sh", ["job"])):
                p = subprocess.run(["bash", str(ROUNDS / script), str(root / "round"), str(root / "frames.txt"), *extra],
                                   env=env, capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn("r2-bin-W53Ta1" if script == "submit_relax.sh" else "1 frames", p.stdout)
            self.assertFalse((root / "submitted").exists())
            self.assertEqual(sorted(x.name for x in (root / "round").iterdir()), ["structures.extxyz"])


if __name__ == "__main__":
    unittest.main()
