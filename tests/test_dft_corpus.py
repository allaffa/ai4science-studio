import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).parents[1] / "campaigns/w-alloy-lux/deployments-lux/campaigns/dft-rounds/dft_corpus.py"

try:
    import numpy as np
    from ase.build import bulk
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
except ImportError:
    np = None


@unittest.skipIf(np is None, "needs ase")
class CorpusTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("dft_corpus", PATH)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.root = self.dir / "corpus"
        self.root.mkdir()

    def frame(self, fid, shift=0.0, moment=0.0):
        a = bulk("Cr", "bcc", a=2.85, cubic=True)
        a.positions[0, 0] += shift
        a.calc = SinglePointCalculator(a, energy=-1.0, forces=np.zeros((2, 3)), stress=np.zeros(6), magmoms=np.array([moment, -moment]))
        a.info["frame_id"] = fid
        return a

    def sources(self, train, held=()):
        write(self.dir / "train.extxyz", train, format="extxyz")
        files = [{"path": str(self.dir / "train.extxyz"), "role": "train"}]
        if held:
            write(self.dir / "test.extxyz", held, format="extxyz")
            files.append({"path": str(self.dir / "test.extxyz"), "role": "test:hot"})
        (self.root / "sources.json").write_text(json.dumps({"files": files}))

    def roles(self):
        return {k: v["role"] for k, v in json.loads((self.root / "ledger.json").read_text()).items()}

    def test_old_frames_stay_when_a_source_no_longer_has_them(self):
        self.sources([self.frame("old")])
        self.mod.update(self.root)
        self.sources([self.frame("new", 0.1)])
        self.mod.update(self.root)
        self.assertEqual(self.roles(), {"old": "train", "new": "train"})
        self.mod.export(self.root, self.dir / "out")
        self.assertEqual({a.info["frame_id"] for a in read(self.dir / "out/train.extxyz", index=":")}, {"old", "new"})

    def test_every_frame_not_trained_on_has_a_reason(self):
        self.sources([self.frame("a"), self.frame("copy"), self.frame("afm", moment=1.0), self.frame("leak", 0.3)], [self.frame("held", 0.3)])
        self.mod.update(self.root)
        self.assertEqual(self.roles(), {"held": "test:hot", "a": "train", "copy": "duplicate", "afm": "train", "leak": "excluded"})
        ledger = json.loads((self.root / "ledger.json").read_text())
        self.assertTrue(all("reason" in e for e in ledger.values() if e["role"] in ("duplicate", "excluded")))

    def test_saving_fewer_frames_is_refused(self):
        self.sources([self.frame("a"), self.frame("b", 0.1)])
        corpus = self.mod.update(self.root)
        smaller = self.mod.Corpus({"a": corpus.ledger["a"]}, [corpus.by_id["a"]])
        with self.assertRaisesRegex(ValueError, "would be lost"):
            self.mod.save(self.root, smaller)

    def test_export_is_refused_when_the_last_training_set_had_more(self):
        self.sources([self.frame("a"), self.frame("b", 0.1)])
        self.mod.update(self.root)
        self.mod.export(self.root, self.dir / "one")
        ledger = json.loads((self.root / "ledger.json").read_text())
        ledger["b"].update(role="excluded", reason="edited by hand")
        (self.root / "ledger.json").write_text(json.dumps(ledger))
        with self.assertRaisesRegex(SystemExit, "last training set are missing"):
            self.mod.export(self.root, self.dir / "two")

    def test_export_is_refused_when_a_converged_result_is_not_recorded(self):
        self.sources([self.frame("a")])
        run = self.dir / "round-9/runs/lost"
        run.mkdir(parents=True)
        (run / "result.json").write_text('{"converged": true}')
        src = json.loads((self.root / "sources.json").read_text())
        self.mod.update(self.root)
        self.mod.collect = lambda r, scratch: []
        (self.root / "sources.json").write_text(json.dumps({**src, "rounds": [{"path": str(self.dir / "round-9")}]}))
        with self.assertRaisesRegex(SystemExit, "missing from the corpus"):
            self.mod.export(self.root, self.dir / "out")


if __name__ == "__main__":
    unittest.main()
