"""
Tests for `ln3dp-check`, the input validator that runs nothing.

Two properties matter more than the report's contents, and both are easy to
break without noticing:

1. **It writes nothing.** The whole reason the command exists is that the
   only previous way to validate an input was to start a real run, which
   creates a run directory and generates every YAML. A checker that litters
   is a checker nobody runs.
2. **It agrees with a real run.** It reuses Stage A's own chain rather than
   reimplementing the filter rules, because a second copy of the rules would
   drift and then confidently report the wrong answer -- worse than having no
   checker, since people would trust it.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_check -v
"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.check import check, main, render

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "mini_databases"
EXAMPLE_CSV = EXAMPLES / "example_database.csv"


class ExampleDatabaseTest(unittest.TestCase):
    """Against the database the repository ships, whose contents are known."""

    @classmethod
    def setUpClass(cls):
        cls.report = check(EXAMPLE_CSV, use_ledger=False)

    def test_every_row_is_read(self):
        self.assertEqual(self.report.rows_read, 12)

    def test_the_over_length_target_is_dropped_with_a_reason(self):
        """P00519 carries 1130 residues against a 1000-residue limit. The
        point of the command is that you learn this in seconds rather than
        after a run has started."""
        self.assertEqual(self.report.would_run, 11)
        reasons = " ".join(self.report.dropped)
        self.assertIn("longer than", reasons)

    def test_a_dropped_row_is_named_not_just_counted(self):
        for count, examples in self.report.dropped.values():
            self.assertTrue(examples, "a reason with no example cannot be acted on")

    def test_every_ligand_type_in_the_example_is_recognised(self):
        self.assertEqual(
            set(self.report.ligand_types),
            {"small_molecule", "protein", "antibody", "dna", "rna"},
        )

    def test_routing_is_reported_per_backend(self):
        """Everything goes to Boltz-2 -- including the antibody, because the
        example is cAb-Lys3, a camelid VHH.

        That is not an accident of the fixture, it is the routing decision
        working: a single-domain antibody has no light chain, so ProABC-2
        cannot produce the restraints HADDOCK3 would need, and the row goes
        to Boltz-2 instead. A paired antibody in the same column would go to
        HADDOCK3 -- see AntibodyRoutingTest in tests/test_connectors.py, and
        the nanobody case in tests/test_pipeline_smoke.py which asserts the
        same thing on real Stage A grouping.
        """
        self.assertEqual(self.report.backends, {"boltz": 11})

    def test_the_antibody_split_is_reported_not_just_applied(self):
        """A user whose nanobody went to Boltz-2 should see why in the report,
        rather than having to read the routing table to find out."""
        self.assertEqual(self.report.antibody_formats, {"single_domain": 1})

    def test_the_printed_report_names_the_antibody_format(self):
        from ln3d_pipeline.check import render

        text = "\n".join(render(self.report))
        self.assertIn("single-domain", text)
        self.assertIn("boltz", text, "the per-backend counts say where it went")

    def test_the_format_line_does_not_claim_a_backend(self):
        """It used to print "conventional -> HADDOCK3" flatly.

        That stopped being true when routing became information-conditional:
        a conventional antibody goes to HADDOCK3 only when its row knows an
        epitope, and to Boltz-2 otherwise. A report that states the old rule
        is worse than one that states none, because people act on it.
        """
        from ln3d_pipeline.check import render

        for line in render(self.report):
            if "antibodies" in line and "of those are" in line:
                self.assertNotIn("HADDOCK3", line)

    def test_an_unusable_epitope_is_reported_not_dropped(self):
        """A single-domain row naming an epitope has supplied information the
        run will ignore. Saying so is the point: silently ignoring supplied
        information is the failure mode this pipeline keeps finding."""
        from ln3d_pipeline.check import CheckReport, render

        report = CheckReport(source="x", rows_read=1, would_run=1)
        report.ligand_types = {"antibody": 1}
        report.backends = {"boltz": 1}
        report.antibody_formats = {"single_domain": 1}
        report.unused_epitopes = 1
        text = "\n".join(render(report))
        self.assertIn("will NOT be used", text)

    def test_conformer_work_is_counted_per_ligand_not_per_pair(self):
        self.assertEqual(self.report.unique_small_molecules, 6)

    def test_an_input_that_would_run_is_called_usable(self):
        self.assertTrue(self.report.usable)
        self.assertEqual(self.report.problems, [])


class FormatEquivalenceTest(unittest.TestCase):
    """The same database in four formats must produce the same verdict.

    This is also the regression guard for a real bug: an early version passed
    `run_ledger=None` into `apply_filters`, which requires a real ledger and
    raised inside the filter. Every format then reported zero runnable rows --
    and a comparison that only looked at whether the formats *agreed* called
    four identical failures a success. So this asserts the value, not just
    the agreement.
    """

    def test_all_formats_agree_and_agree_on_the_right_number(self):
        seen = {}
        for path in sorted(EXAMPLES.iterdir()):
            if path.suffix not in (".csv", ".tsv", ".json", ".xml", ".xlsx"):
                continue
            report = check(path, use_ledger=False)
            self.assertEqual(report.problems, [], f"{path.name} reported problems")
            seen[path.suffix] = (report.rows_read, report.would_run,
                                 tuple(sorted(report.backends.items())))

        self.assertGreaterEqual(len(seen), 3, "expected several formats to test")
        self.assertEqual(len(set(seen.values())), 1, f"formats disagree: {seen}")
        self.assertEqual(
            next(iter(seen.values()))[:2], (12, 11),
            "agreeing on zero is not agreement -- see this class's docstring",
        )


class LedgerTest(unittest.TestCase):
    def test_ignoring_the_ledger_does_not_empty_the_run(self):
        """'Ignore the ledger' must mean an empty ledger, not a missing one.
        Passing None where a RunLedger is required raised inside the filter,
        which surfaced as though the user's input were at fault."""
        report = check(EXAMPLE_CSV, use_ledger=False)
        self.assertEqual(report.problems, [])
        self.assertGreater(report.would_run, 0)

    def test_consulting_the_real_ledger_also_works(self):
        report = check(EXAMPLE_CSV, use_ledger=True)
        self.assertEqual(report.problems, [])
        self.assertGreater(report.would_run, 0)


class WritesNothingTest(unittest.TestCase):
    def test_no_files_are_left_behind(self):
        """A run directory, yamls/, conformers -- none of it should appear."""
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            before = set(work.rglob("*"))
            cwd = os.getcwd()
            os.chdir(work)
            try:
                check(EXAMPLE_CSV, use_ledger=False)
            finally:
                os.chdir(cwd)
            self.assertEqual(set(work.rglob("*")), before)


class BadInputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _csv(self, text: str) -> Path:
        path = self.work / "input.csv"
        path.write_text(text)
        return path

    def test_a_missing_required_column_is_reported_not_raised(self):
        report = check(self._csv("Ligand ID,Target ID\nDB1,P1\n"), use_ledger=False)
        self.assertTrue(report.problems)
        self.assertIn("Target Sequence", " ".join(report.problems))
        self.assertFalse(report.usable)

    def test_a_file_with_no_rows_says_so(self):
        report = check(
            self._csv("Ligand ID,Target ID,Target Sequence\n"), use_ledger=False
        )
        self.assertIn("no rows", " ".join(report.problems))

    def test_a_file_that_does_not_exist_is_a_problem_not_a_traceback(self):
        report = check(self.work / "absent.csv", use_ledger=False)
        self.assertTrue(report.problems)
        self.assertFalse(report.usable)

    def test_every_report_renders_without_raising(self):
        """render() runs on half-filled reports, so it must not assume any
        particular field was reached before the walk stopped."""
        for source in (self._csv("Ligand ID\nDB1\n"), self.work / "absent.csv"):
            self.assertTrue(render(check(source, use_ledger=False)))


class ExitCodeTest(unittest.TestCase):
    """The command is meant to be usable from a shell script."""

    def test_a_usable_input_exits_zero(self):
        self.assertEqual(main_with([str(EXAMPLE_CSV), "--ignore-ledger"]), 0)

    def test_an_unusable_input_exits_one(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("Ligand ID,Target ID\nDB1,P1\n")
            self.assertEqual(main_with([str(bad)]), 1)


def main_with(argv):
    """Call the CLI with argv, swallowing its printed report."""
    import contextlib
    import io
    import sys

    saved = sys.argv
    sys.argv = ["ln3dp-check"] + argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return main()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    unittest.main()


class OnlineCrossCheckTest(unittest.TestCase):
    """The --online half. Network-free: the PubChem comparison itself is
    covered in tests/test_metadata.py, so what matters here is the wiring."""

    def test_it_is_off_by_default(self):
        """Every other check in this command costs nothing; this one costs a
        request per compound, so it has to be asked for."""
        report = check(EXAMPLE_CSV, use_ledger=False)
        self.assertEqual(report.compounds_checked, 0)
        self.assertEqual(report.metadata_disagreements, {})

    def test_a_disagreement_is_advisory_and_does_not_block_a_run(self):
        """What to do about a formula that differs from PubChem is a curation
        decision for whoever maintains the database, not grounds for refusing
        to model anything."""
        from ln3d_pipeline.check import CheckReport

        report = CheckReport(source="x", rows_read=10, would_run=10)
        report.compounds_checked = 4
        report.metadata_disagreements = {"ABC-D-E": ["Ligand Molecular Formula"]}
        self.assertTrue(report.usable)
        self.assertEqual(report.problems, [])

    def test_disagreements_are_rendered_with_the_fields_that_differ(self):
        from ln3d_pipeline.check import CheckReport

        report = CheckReport(source="x", rows_read=10, would_run=10)
        report.compounds_checked = 4
        report.metadata_disagreements = {"ABC-D-E": ["Ligand Molecular Weight"]}
        text = "\n".join(render(report))
        self.assertIn("PubChem", text)
        self.assertIn("ABC-D-E", text)
        self.assertIn("Ligand Molecular Weight", text)
        self.assertIn("advisory", text)


class BackendSelectionTest(unittest.TestCase):
    """Choosing a backend per row, which AlphaFold2 made necessary.

    Before it there was one backend per ligand type and the route was a
    lookup. A protein complex can now go to Boltz-2 or AlphaFold2, so the
    input has to be able to say which, and an impossible pairing has to be
    caught here rather than inside a farm job hours later.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, rows: str) -> Path:
        path = self.dir / "input.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand SMILES,Ligand Sequence,Target ID,"
            "Target Sequence,Prediction Backend\n" + rows
        )
        return path

    def test_a_row_can_name_its_backend(self):
        report = check(self._write(
            "L1,protein,,MKTAYIAK,P00698,KVFGRCELAA,alphafold2\n"
            "L2,protein,,MKTAYIAK,P00519,MLEICLKLVG,\n"
        ), use_ledger=False)
        self.assertEqual(report.backends, {"alphafold2": 1, "boltz": 1})
        self.assertTrue(report.usable)

    def test_asking_alphafold2_for_a_small_molecule_is_a_problem(self):
        """AlphaFold2 has no ligand pathway, so this is impossible rather
        than merely unwise."""
        report = check(self._write(
            "L1,small_molecule,CCO,,P00698,KVFGRCELAA,alphafold2\n"
        ), use_ledger=False)
        self.assertFalse(report.usable)
        self.assertTrue(any("small_molecule" in p for p in report.problems))

    def test_an_unroutable_row_makes_the_exit_code_non_zero(self):
        """The report said the run was not usable while exiting 0, which
        told a script the opposite of what it told a reader."""
        import sys
        from unittest.mock import patch
        from ln3d_pipeline.check import main

        path = self._write("L1,small_molecule,CCO,,P00698,KVFGRCELAA,alphafold2\n")
        with patch.object(sys, "argv", ["ln3dp-check", str(path), "--ignore-ledger"]):
            self.assertEqual(main(), 1)

    def test_a_clean_input_still_exits_zero(self):
        import sys
        from unittest.mock import patch
        from ln3d_pipeline.check import main

        path = self._write("L1,protein,,MKTAYIAK,P00698,KVFGRCELAA,alphafold2\n")
        with patch.object(sys, "argv", ["ln3dp-check", str(path), "--ignore-ledger"]):
            self.assertEqual(main(), 0)

    def test_an_input_with_no_backend_column_behaves_as_before(self):
        """The column is optional and nothing that predates it may change."""
        path = self.dir / "legacy.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand Sequence,Target ID,Target Sequence\n"
            "L1,protein,MKTAYIAK,P00698,KVFGRCELAA\n"
        )
        report = check(path, use_ledger=False)
        self.assertEqual(report.backends, {"boltz": 1})


class StructureSurveyTest(unittest.TestCase):
    """--structures: how much of a dataset the section 2.4 hierarchy covers.

    Network-free. The hierarchy itself is covered in tests/test_structures.py;
    what matters here is that the survey asks about the rows that would
    actually be modelled, and that it never turns a usable input into an
    unusable one.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_it_is_off_by_default(self):
        report = check(EXAMPLE_CSV, use_ledger=False)
        self.assertEqual(report.structure_coverage, {})
        self.assertEqual(report.structures_sampled, 0)

    def test_coverage_is_advisory_and_never_blocks_a_run(self):
        """A target with no solved structure gets predicted. That is the
        pipeline working, not a broken input."""
        from ln3d_pipeline.check import CheckReport

        report = CheckReport(source="x", rows_read=5, would_run=5)
        report.structure_coverage = {"surveyed": 5, "resolved": 0, "unresolved": 5,
                                     "unchecked": 0, "sources": {}, "bands": {},
                                     "median_coverage": None, "mean_coverage": None,
                                     "judged_against_uniprot": 0}
        self.assertTrue(report.usable)
        self.assertEqual(report.problems, [])

    def test_the_report_separates_having_a_structure_from_it_being_usable(self):
        """The two numbers are easy to conflate, and a dataset can be 99%
        resolved and still mostly fragments."""
        from ln3d_pipeline.check import CheckReport

        report = CheckReport(source="x", rows_read=10, would_run=10)
        report.distinct_targets = 10
        report.structures_sampled = 10
        report.structure_coverage = {
            "surveyed": 10, "resolved": 10, "unresolved": 0, "unchecked": 0,
            "sources": {"pdb": 7, "afdb": 3},
            "bands": {"complete (>=95%)": 2, "fragment (<50%)": 8},
            "median_coverage": 0.41, "mean_coverage": 0.44,
            "judged_against_uniprot": 0,
        }
        text = "\n".join(render(report))
        self.assertIn("already have a structure", text)
        self.assertIn("fragment", text)
        self.assertIn("41.0%", text, "the median must be visible, not just counts")
        self.assertIn("pdb", text)

    def test_a_uniprot_judged_dataset_says_so(self):
        """An 'exact' fit against a canonical entry is a weaker claim than
        one against the construct being modelled."""
        from ln3d_pipeline.check import CheckReport

        report = CheckReport(source="x", rows_read=3, would_run=3)
        report.distinct_targets = 3
        report.structures_sampled = 3
        report.structure_coverage = {
            "surveyed": 3, "resolved": 3, "unresolved": 0, "unchecked": 0,
            "sources": {"pdb": 3}, "bands": {"complete (>=95%)": 3},
            "median_coverage": 1.0, "mean_coverage": 1.0,
            "judged_against_uniprot": 3,
        }
        text = "\n".join(render(report))
        self.assertIn("canonical UniProt sequence", text)

    def test_an_unreachable_service_leaves_the_input_usable(self):
        """A survey is a convenience. Failing one must not condemn a
        database that is perfectly fine."""
        from unittest.mock import patch
        import ln3d_pipeline.retrieve as R

        path = self.dir / "input.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand Sequence,Target ID,Target Sequence\n"
            "L1,protein,MKTAYIAK,P00698,KVFGRCELAA\n"
        )
        with patch.object(R, "resolve_many", side_effect=RuntimeError("no internet")):
            report = check(path, use_ledger=False, structures=True)
        self.assertTrue(report.usable)
        self.assertEqual(report.structure_coverage, {})

    def test_the_sample_is_deterministic(self):
        """The same input must give the same answer twice, or nobody can
        tell a real change in coverage from the sampler's mood."""
        from unittest.mock import patch
        import ln3d_pipeline.retrieve as R

        rows = "".join(
            f"L{i},protein,MKTAYIAK,P{i:05d},KVFGRCELAA\n" for i in range(10)
        )
        path = self.dir / "many.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand Sequence,Target ID,Target Sequence\n" + rows
        )
        seen = []

        def capture(targets, cache_dir=None, **kw):
            seen.append(sorted(targets))
            return []

        with patch.object(R, "resolve_many", side_effect=capture):
            check(path, use_ledger=False, structures=True, structure_sample=4)
            check(path, use_ledger=False, structures=True, structure_sample=4)
        self.assertEqual(len(seen[0]), 4)
        self.assertEqual(seen[0], seen[1])


class UnimplementedBackendTest(unittest.TestCase):
    """Routing to a backend we have not finished is a blocking problem.

    `write_runner` is called once per farm during Stage B, so a single row
    routed to an unimplemented backend fails the whole run -- after Stage A
    has already written every YAML. The trap is specific and recent: filling
    in `Epitope Residues`, which the README tells you to fill, is what sends
    a row to HADDOCK3.
    """

    def test_every_registered_backend_can_now_run(self):
        """HADDOCK3 was the exception until its runner landed.

        The mechanism stays: a future backend that is routable before it is
        runnable sets runner_implemented = False and ln3dp-check refuses
        inputs that reach it, rather than letting a run die at Stage B after
        Stage A has written every YAML.
        """
        from ln3d_pipeline.connectors import PREDICTORS

        for name, predictor in PREDICTORS.items():
            with self.subTest(backend=name):
                self.assertTrue(predictor.runner_implemented)

    def test_an_epitope_row_makes_the_input_unusable_rather_than_ready(self):
        import csv as _csv
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.check import check

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "ab.csv"
            with open(source, "w", newline="") as handle:
                w = _csv.writer(handle)
                w.writerow(["Ligand ID", "Ligand Type", "Ligand Sequence",
                            "Target ID", "Target Sequence", "Epitope Residues"])
                w.writerow(["AB1", "antibody",
                            "QVQLVESGGGLVQPGGSLRLSCAAS|DIQMTQSPSSLSASVGDRVTITC",
                            "P1", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "12-18"])
            report = check(source, use_ledger=False)

        self.assertEqual(report.backends.get("haddock3"), 1,
                         "the epitope must route it to HADDOCK3")
        self.assertTrue(
            report.usable,
            f"the docking route is implemented now; got {report.problems}",
        )
        self.assertFalse(
            any("cannot run yet" in p for p in report.problems),
            "the unimplemented-backend guard must no longer fire for HADDOCK3",
        )


class MsaProviderReportTest(unittest.TestCase):
    """Which provider a run would use, and what that costs this input.

    Two different questions, and only one of them is about the input. The
    provider is a property of the deployment, so it is reported for every
    check; whether that choice *matters* depends on whether this input has
    complexes in it, which is why the count is computed from the rows.
    """

    def test_the_report_says_which_provider_a_run_would_use(self):
        report = check(EXAMPLE_CSV, use_ledger=False)
        self.assertEqual(report.msa_provider, "colabfold")
        self.assertFalse(report.msa_runs_as_a_job)
        self.assertIn("colabfold", "\n".join(render(report)))

    def test_where_the_stage_would_run_is_rendered(self):
        """A local search moves the MSA stage out of the login-node script
        and into its own job. Someone running this before a 400,000-case
        run should see that before it happens, not from squeue."""
        report = check(EXAMPLE_CSV, use_ledger=False)
        report.msa_provider = "mmseqs2"
        report.msa_runs_as_a_job = True
        text = "\n".join(render(report))
        self.assertIn("its own Slurm job", text)

    def test_complexes_are_counted_because_a3m_cannot_pair_them(self):
        """The example database has two protein ligands and one antibody,
        all co-folded by Boltz-2 -- three structures where chain pairing is
        what the alignment is for."""
        report = check(EXAMPLE_CSV, use_ledger=False)
        self.assertEqual(report.paired_complex_rows, 3)

    def test_a_provider_that_cannot_pair_reports_the_degradation(self):
        report = check(EXAMPLE_CSV, use_ledger=False)
        report.msa_provider = "mmseqs2"
        report.msa_pairs_chains = False
        text = "\n".join(render(report))
        self.assertIn("no taxonomy", text)
        self.assertIn("LN3DP_MSA_PROVIDER=colabfold", text)

    def test_the_degradation_is_a_number_not_a_refusal(self):
        """a3m alignments are not wrong, they are worse for one class of
        case -- and perfectly correct for an input with no complexes. An
        advisory that blocked a run would be the checker overreaching."""
        report = check(EXAMPLE_CSV, use_ledger=False)
        report.msa_pairs_chains = False
        self.assertTrue(report.usable)

    def test_a_configured_provider_that_cannot_run_is_a_problem(self):
        """Not advisory: resolve_provider raises only when a provider was
        named explicitly and is not installed, and a run configured that
        way does not degrade -- bin/submit_pipeline.sh refuses to start."""
        from ln3d_pipeline.config import cluster_settings as cs

        saved = (cs.MSA_PROVIDER, cs.MSA_DATABASES, cs.MSA_MMSEQS2_VENV)
        cs.MSA_PROVIDER = "mmseqs2"
        cs.MSA_DATABASES = "/nonexistent/databases"
        cs.MSA_MMSEQS2_VENV = "/nonexistent/venv"
        try:
            report = check(EXAMPLE_CSV, use_ledger=False)
        finally:
            cs.MSA_PROVIDER, cs.MSA_DATABASES, cs.MSA_MMSEQS2_VENV = saved

        self.assertFalse(report.usable)
        self.assertTrue(
            any("ln3dp-doctor" in p for p in report.problems),
            f"the problem must name the remedy; got {report.problems}",
        )
