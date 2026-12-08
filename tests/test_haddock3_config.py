"""
HADDOCK3 workflow configuration.

The important test here is the last one: it asks the installed HADDOCK3
whether the generated workflow is valid, rather than asserting against a
string we also wrote. A config is a contract with another program, and only
that program can say whether we honoured it.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import haddock3_config as H

HADDOCK3_VENV = Path(cluster_settings.HADDOCK3_VENV).expanduser()
HAVE_HADDOCK3 = (HADDOCK3_VENV / "bin" / "haddock3").is_file()
SMOKE_PDB = Path.home() / "scratch/af2-smoke/out/0__MONOMER/ranked_0.pdb"


def stage(directory) -> dict:
    """Two distinct PDBs and a restraints file, as a case would have."""
    directory = Path(directory)
    source = SMOKE_PDB.read_text()
    antibody = directory / "ab.pdb"
    antibody.write_text(source)

    renamed = []
    for line in source.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) > 21:
            line = line[:21] + "B" + line[22:]
        renamed.append(line)
    antigen = directory / "ag.pdb"
    antigen.write_text("\n".join(renamed) + "\n")

    from ln3d_pipeline.connectors.antibody import restraint_spec, write_ambig_tbl
    tbl = write_ambig_tbl(
        restraint_spec(paratope=[28, 29, 31, 32, 33],
                       antigen_passive=[45, 46, 47, 48, 50, 51],
                       antibody_chain="A", antigen_chain="B"),
        directory / "ambig.tbl",
    )
    return {"antibody_pdb": antibody, "antigen_pdb": antigen, "ambig_tbl": tbl}


class ContentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        for name in ("ab.pdb", "ag.pdb", "ambig.tbl"):
            (self.work / name).write_text("x\n")
        self.args = dict(
            antibody_pdb=self.work / "ab.pdb",
            antigen_pdb=self.work / "ag.pdb",
            ambig_tbl=self.work / "ambig.tbl",
            run_dir=self.work / "run1",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_restraints_are_repeated_at_every_stage_that_needs_them(self):
        """HADDOCK3 does not inherit restraints down the workflow.

        A refinement stage without them is free to drift off the interface
        the rigid-body stage found -- and it still produces output, so
        nothing looks wrong.
        """
        text = H.build_config(**self.args)
        self.assertEqual(text.count("ambig_fname"), len(H.RESTRAINED_MODULES))

    def test_paths_are_absolute(self):
        """HADDOCK3 resolves relative paths against its own working
        directory, which is not where a farm runner writes this file. A
        restraints path that silently fails to resolve is the worst case
        here, because docking without restraints still succeeds."""
        text = H.build_config(**self.args)
        for line in text.splitlines():
            if "fname" in line or line.startswith(("molecules", "run_dir")):
                self.assertNotIn('"./', line)
                self.assertIn(str(self.work), line)

    def test_the_antibody_comes_first(self):
        """The restraints are written against this order; swapping the two
        docks the wrong residues with no error."""
        text = H.build_config(**self.args)
        molecules = [l for l in text.splitlines() if l.startswith("molecules")][0]
        self.assertLess(molecules.index("ab.pdb"), molecules.index("ag.pdb"))

    def test_caprieval_is_not_included_by_default(self):
        """It scores against a reference complex, which is the answer.
        Defaulting it on invites the information leakage that flatters
        published antibody-antigen docking numbers."""
        self.assertNotIn("caprieval", H.build_config(**self.args))

    def test_selecting_more_models_than_were_sampled_is_refused(self):
        with self.assertRaises(H.ConfigInvalid) as caught:
            H.build_config(sampling=10, select=50, **self.args)
        self.assertIn("exceeds sampling", str(caught.exception))

    def test_a_missing_input_is_named(self):
        self.args["antibody_pdb"] = self.work / "absent.pdb"
        with self.assertRaises(H.ConfigInvalid) as caught:
            H.build_config(**self.args)
        self.assertIn("antibody", str(caught.exception))


@unittest.skipUnless(HAVE_HADDOCK3, "haddock3 virtualenv not installed")
@unittest.skipUnless(SMOKE_PDB.is_file(), "no structure to build a case from")
class RealHaddock3ValidationTest(unittest.TestCase):
    """Ask HADDOCK3 whether our workflow is valid. Nothing else can.

    `--setup` parses the config and checks module ordering without running
    any docking, so this is cheap enough for the normal suite.
    """

    def test_the_generated_workflow_is_accepted(self):
        with TemporaryDirectory() as tmp:
            paths = stage(tmp)
            config = H.write_config(
                Path(tmp) / "dock.cfg",
                run_dir=Path(tmp) / "run1",
                sampling=40, select=10, ncores=1,
                **paths,
            )
            output = H.validate_config(config)
        self.assertIn("Workflow module order validated", output)

    def test_a_workflow_with_a_bad_module_is_rejected(self):
        """Proves the validation is real rather than always passing."""
        with TemporaryDirectory() as tmp:
            paths = stage(tmp)
            config = H.write_config(
                Path(tmp) / "dock.cfg",
                run_dir=Path(tmp) / "run1",
                sampling=40, select=10, ncores=1,
                extra_modules=("not_a_real_module",),
                **paths,
            )
            with self.assertRaises(H.ConfigInvalid):
                H.validate_config(config)


if __name__ == "__main__":
    unittest.main()
