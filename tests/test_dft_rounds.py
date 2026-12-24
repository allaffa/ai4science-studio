import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROUNDS = Path(__file__).parents[1] / "campaigns/w-alloy-lux/deployments-lux/campaigns/dft-rounds"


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
