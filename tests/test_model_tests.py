import csv
import importlib.util
import unittest
from pathlib import Path

CAMPAIGN = Path(__file__).parents[1] / "campaigns/w-alloy-lux"

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError:
    np = None


@unittest.skipIf(np is None, "needs numpy and torch")
class RefitTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("refit_cutoff", CAMPAIGN / "deployments-lux/campaigns/model-tests/refit_cutoff.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.old = np.random.default_rng(0).normal(size=(6, 5))

    def difference(self, rc, n):
        C, _ = self.mod.refit(self.old, 4, 5.0, n, rc)
        d = np.linspace(1.0, rc, 500)
        want = self.mod.design(d, 4, 5.0) @ self.old.T
        return np.abs(self.mod.design(d, n, rc) @ C - want).max() / np.abs(want).max()

    def test_the_same_cutoff_keeps_the_filter_exactly(self):
        self.assertLess(self.difference(5.0, 16), 1e-14)

    def test_a_longer_cutoff_starts_at_the_old_filter(self):
        self.assertLess(self.difference(6.0, 16), 0.01)
        self.assertLess(self.difference(7.0, 16), 0.01)


class StudyRecordTests(unittest.TestCase):
    def test_the_chosen_setup_in_the_document_matches_the_results(self):
        docs = CAMPAIGN / "docs"
        rows = {r["model"]: r for r in csv.DictReader((docs / "m3-model-study-2026-12/results.csv").open())}
        value = " / ".join(f"{float(rows[f'ft-r6-s{s}']['val_force_mae']) + 1e-9:.3f}" for s in (3, 4))
        self.assertIn(f"**{value}**", (docs / "M3_MODEL_STUDY_2026-12.md").read_text())


if __name__ == "__main__":
    unittest.main()
