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

    def test_every_export_stays_listed_with_its_folder_and_frame_counts(self):
        self.sources([self.frame("a")], [self.frame("held", 0.3)])
        self.mod.export(self.root, self.dir / "one")
        self.sources([self.frame("a"), self.frame("b", 0.1)], [self.frame("held", 0.3)])
        self.mod.export(self.root, self.dir / "two")
        rows = self.mod.sets(self.root)
        self.assertEqual([(r[1].name, r[2]) for r in rows], [("one", {"hot-test": 1, "train": 1}), ("two", {"hot-test": 1, "train": 2})])
        self.assertEqual(json.loads(rows[1][3].read_text()), ["a", "b"])

    def test_export_collects_again_when_a_frame_finishes_meanwhile(self):
        self.sources([self.frame("a")])
        found = iter([["late"], []])
        self.mod.status = lambda root, corpus: next(found)
        self.mod.export(self.root, self.dir / "out")
        self.assertTrue((self.dir / "out/train.extxyz").exists())


STEP = """     Self-consistent Calculation
{scf}
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.01000000    0.00000000    0.00000000
     atom    2 type  1   force =    -0.01000000    0.00000000    0.00000000

     Total force =     0.014142     Total SCF correction =     0.000001
          total   stress  (Ry/bohr**3)                   (kbar)     P=        1.00
   0.00000680   0.00000000   0.00000000            1.00        0.00        0.00
   0.00000000   0.00000680   0.00000000            0.00        1.00        0.00
   0.00000000   0.00000000   0.00000680            0.00        0.00        1.00
"""
DONE = "!    total energy              =    -100.00000000 Ry\n     convergence has been achieved in  9 iterations"
HEAD = """     Program PWSCF v.7.4 starts
     lattice parameter (alat)  =       6.0000  a.u.
     number of atoms/cell      =            2
     crystal axes: (cart. coord. in units of alat)
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.000000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )
     site n.     atom                  positions (alat units)
         1           W   tau(   1) = (   0.0000000   0.0000000   0.0000000  )
         2           W   tau(   2) = (   0.5000000   0.5000000   0.5000000  )
"""


def moved(x):
    return f"CELL_PARAMETERS (angstrom)\n 3.2 0.0 0.0\n 0.0 3.2 0.0\n 0.0 0.0 3.2\n\nATOMIC_POSITIONS (angstrom)\nW 0.0 0.0 0.0\nW {x} 1.6 1.6\n"


@unittest.skipIf(np is None, "needs ase")
class RelaxationStepTests(CorpusTests):
    def write_run(self, name, text):
        d = self.dir / "round-x" / name
        d.mkdir(parents=True)
        (d / "pw.out").write_text(text)
        (d / "pw.in").write_text("ecutwfc = 1.8d+02\necutrho = 2.16d+03\ndegauss = 1.0d-02\nconv_thr = 1.0d-09\nK_POINTS automatic\n 6 6 6 0 0 0\n")
        (d / "result.json").write_text('{"qe_settings_sha256": "abc"}')

    def test_steps_carry_their_own_geometry_and_a_cut_or_unconverged_step_is_left_out(self):
        step = STEP.format(scf=DONE)
        bad = STEP.format(scf="!    total energy = -90.0 Ry\n     convergence NOT achieved after 300 iterations: stopping")
        self.write_run("relax/a", HEAD + step + moved(1.7) + step + moved(1.9) + bad + moved(1.8) + step[: step.index("   0.00000680")])
        got = self.mod.relax_steps.steps(self.dir / "round-x/relax/a/pw.out")
        self.assertEqual(len(got), 2)
        self.assertAlmostEqual(got[0][0].cell[0, 0], 6 * 0.529177, places=4)
        self.assertAlmostEqual(got[1][0].positions[1, 0], 1.7)
        self.assertAlmostEqual(got[1][0].get_potential_energy(), -1360.5693, places=3)
        self.assertAlmostEqual(got[1][0].get_stress()[0], -0.000006 * 91.8, delta=1e-4)

    def test_near_copies_are_recorded_but_not_trained_on(self):
        step = STEP.format(scf=DONE)
        self.write_run("relax/r2-bin-W2-x-relax-nm", HEAD + step + moved(1.7) + step + moved(1.71) + step)
        self.write_run("superseded/watchdog/r2-bin-W2-x-relax-nm.try1-5", HEAD + step + moved(1.9) + step)
        self.write_run("relax/r2-bin-W2-y-relax-nm", HEAD + moved(1.75) + step)
        src = {"relaxations": [{"path": str(self.dir / "round-x"), "held_out": ["r2-bin-W2-y-relax-nm"]}]}
        (self.root / "sources.json").write_text(json.dumps(src))
        self.mod.update(self.root)
        self.assertEqual(sorted(self.roles().values()), ["excluded", "similar", "train", "train", "train"])
        self.assertEqual(self.mod.status(self.root), [])
        self.mod.update(self.root)
        self.assertEqual(len(self.roles()), 5)

    def test_a_step_close_to_a_validation_frame_is_not_trained_on(self):
        self.write_run("relax/r2-bin-W2-x-relax-nm", HEAD + STEP.format(scf=DONE) + moved(1.71) + STEP.format(scf=DONE))
        held = self.mod.relax_steps.steps(self.dir / "round-x/relax/r2-bin-W2-x-relax-nm/pw.out")[1][0]
        held.positions[1, 0] -= 0.01
        held.info["frame_id"] = "held"
        write(self.dir / "val.extxyz", held, format="extxyz")
        src = {"files": [{"path": str(self.dir / "val.extxyz"), "role": "validation"}], "relaxations": [{"path": str(self.dir / "round-x")}]}
        (self.root / "sources.json").write_text(json.dumps(src))
        self.mod.update(self.root)
        self.assertEqual(sorted(self.roles().values()), ["excluded", "train", "validation"])


if __name__ == "__main__":
    unittest.main()
