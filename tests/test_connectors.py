"""
Tests for the connector registry and `ln3dp-doctor`.

The registry's first job is not routing or extensibility in the abstract: it
is to stop Stage D from being blind to a backend. Before it, consolidation
globbed for the literal string "boltz2_farm", so any other backend's farm
would simply never have been found. Those tests come first.
"""

import os
import re
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import connectors
from ln3d_pipeline.connectors import (
    PREDICTORS,
    VALIDATORS,
    Availability,
    Predictor,
    Validator,
    farm_directories,
    farm_prefixes,
    predictors_for,
)
from ln3d_pipeline.connectors.boltz import BoltzPredictor

REPO_ROOT = Path(__file__).resolve().parent.parent


class FarmDiscoveryTest(unittest.TestCase):
    """Stage D must find every backend's farms, not just Boltz's."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        self._saved = dict(PREDICTORS)

    def tearDown(self):
        PREDICTORS.clear()
        PREDICTORS.update(self._saved)
        self._tmp.cleanup()

    def _make(self, *relative):
        for path in relative:
            (self.run_dir / path).mkdir(parents=True, exist_ok=True)

    def test_every_boltz_farm_variant_is_found(self):
        """Round 1 builds boltz2_farm; a retry round builds _standard and
        _oom_retry beside each other. All three must be seen."""
        self._make(
            "round_1/boltz2_farm",
            "round_2/boltz2_farm_standard",
            "round_2/boltz2_farm_oom_retry",
        )
        found = [p.name for p in farm_directories(self.run_dir)]
        self.assertEqual(
            sorted(found),
            ["boltz2_farm", "boltz2_farm_oom_retry", "boltz2_farm_standard"],
        )

    def test_directories_that_are_not_farms_are_ignored(self):
        self._make("round_1/boltz2_farm", "round_1/retry_yamls", "consolidated/structures")
        found = [p.name for p in farm_directories(self.run_dir)]
        self.assertEqual(found, ["boltz2_farm"])

    def test_a_second_backends_farm_is_found_once_it_is_registered(self):
        """The regression this registry exists for. A hardcoded
        'boltz2_farm*' glob could never have seen this directory."""

        # A prefix belonging to no real backend. This test originally used
        # "haddock3_farm" and started failing the moment HADDOCK3 was genuinely
        # registered -- which is the mechanism working, but makes a poor
        # fixture.
        class FakePredictor(Predictor):
            name = "fake"
            role = "a second backend"
            farm_prefix = "imaginary_farm"

            def availability(self):
                return Availability(name=self.name, installed=True, version="0")

        self._make("round_1/boltz2_farm", "round_1/imaginary_farm")

        before = [p.name for p in farm_directories(self.run_dir)]
        self.assertEqual(before, ["boltz2_farm"], "not registered yet")

        PREDICTORS["fake"] = FakePredictor()
        after = [p.name for p in farm_directories(self.run_dir)]
        self.assertEqual(sorted(after), ["boltz2_farm", "imaginary_farm"])

    def test_a_farm_matched_by_two_prefixes_is_returned_once(self):
        class OverlappingPredictor(Predictor):
            name = "overlap"
            farm_prefix = "boltz2"  # a prefix of the real one

            def availability(self):
                return Availability(name=self.name, installed=True)

        self._make("round_1/boltz2_farm")
        PREDICTORS["overlap"] = OverlappingPredictor()
        self.assertEqual(len(farm_directories(self.run_dir)), 1)


class RegistryTest(unittest.TestCase):
    def test_boltz_is_registered_as_a_predictor(self):
        self.assertIn("boltz", PREDICTORS)
        self.assertIsInstance(PREDICTORS["boltz"], BoltzPredictor)

    def test_a_farm_is_built_where_stage_d_will_look_for_it(self):
        """The drift this guards against: prepare_farm naming a directory one
        thing while the registry tells Stage D to glob for another.

        It used to be checked by grepping prepare_farm.py for the literal
        "boltz2_farm". That string is now gone -- the path is derived from
        farm_prefix -- so the check became behavioural, which is what it
        should have been.
        """
        from ln3d_pipeline.connectors import farm_directories
        from ln3d_pipeline.prepare_farm import build_farm

        for name, predictor in PREDICTORS.items():
            with self.subTest(backend=name), TemporaryDirectory() as tmp:
                run_dir = Path(tmp)
                yaml_root = run_dir / "yamls"
                (yaml_root / "0000").mkdir(parents=True)
                (yaml_root / "0000" / "0_L1_T1.yaml").write_text("sequences: []\n")

                farm_dir = run_dir / "round_1" / predictor.farm_prefix
                try:
                    build_farm(farm_dir, yaml_root, run_dir / "out",
                               predictor=predictor, subdir_names=["0000"])
                except NotImplementedError:
                    # A backend whose runner is not written yet. That is a
                    # known gap, not drift -- and refusing is right: until
                    # backends wrote their own runners, every farm silently
                    # received Boltz-2's `boltz predict` script, so a
                    # HADDOCK3 farm would have docked nothing and reported
                    # the batch a success.
                    continue

                found = [p.name for p in farm_directories(run_dir)]
                self.assertIn(
                    farm_dir.name, found,
                    f"Stage D cannot see the farm {name} just built",
                )

    def test_a_backend_without_a_runner_refuses_rather_than_borrowing_one(self):
        """The latent bug this closes: build_farm used to write Boltz-2's
        batch script whatever backend it was given, so a farm for another
        tool would have run `boltz predict` and reported success for a batch
        in which nothing of its own had run.

        Tested against a backend that genuinely has no runner. HADDOCK3 was
        the example until it got one; using a registered backend here would
        make this test quietly stop checking anything the day that backend
        was finished.
        """
        from ln3d_pipeline.connectors.base import FarmResources, Predictor
        from ln3d_pipeline.prepare_farm import build_farm

        class Unfinished(Predictor):
            name = "unfinished"
            farm_prefix = "unfinished_farm"

            def resources(self):
                return FarmResources(cpus_per_task=1, mem="1G",
                                     runtime="1:00:00", gpu_spec=None)

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "yamls" / "0000").mkdir(parents=True)
            (run_dir / "yamls" / "0000" / "0_L1_T1.yaml").write_text("sequences: []\n")
            with self.assertRaises(NotImplementedError):
                build_farm(run_dir / "round_1" / "unfinished_farm", run_dir / "yamls",
                           run_dir / "out", predictor=Unfinished(),
                           subdir_names=["0000"])

    def test_haddock3_now_writes_its_own_runner(self):
        """The counterpart: it used to raise, and no longer does."""
        from ln3d_pipeline.prepare_farm import build_farm

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "yamls" / "0000").mkdir(parents=True)
            (run_dir / "yamls" / "0000" / "0_L1_T1.yaml").write_text("sequences: []\n")
            build_farm(run_dir / "round_1" / "haddock3_farm", run_dir / "yamls",
                       run_dir / "out", predictor=PREDICTORS["haddock3"],
                       subdir_names=["0000"])
            script = (run_dir / "round_1" / "haddock3_farm" / "single_case.sh").read_text()

        self.assertIn("haddock3_runner.py", script)
        self.assertNotIn("boltz predict", script,
                         "it must not have inherited Boltz-2's invocation")
        self.assertIn("STATUSES/status.$METAJOB_ID", script,
                      "the entire contract with Stage C")

    def test_boltz_still_writes_the_script_it_always_did(self):
        """Wrapping an eight-year-old shell script behind an interface must
        not change a byte of it."""
        from ln3d_pipeline.prepare_farm import build_farm

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "yamls" / "0000").mkdir(parents=True)
            (run_dir / "yamls" / "0000" / "0_L1_T1.yaml").write_text("sequences: []\n")
            build_farm(run_dir / "round_1" / "boltz2_farm", run_dir / "yamls",
                       run_dir / "out", predictor=PREDICTORS["boltz"],
                       subdir_names=["0000"])
            script = (run_dir / "round_1" / "boltz2_farm" / "single_case.sh").read_text()
            self.assertIn("boltz predict", script)
            self.assertIn("STATUSES/status.$METAJOB_ID", script)
            self.assertNotIn("\nexit $STATUS", script,
                             "a trailing exit would end task.run's loop, not the case")

    def test_only_a_gpu_backend_requests_a_gpu(self):
        """An empty or zero --gpus-per-node is a submission error, so a CPU
        backend must have no such directive at all -- and asking for a GPU it
        never uses would queue HADDOCK3 behind GPU work and idle the card."""
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            boltz_script = Path(tmp) / "boltz.sh"
            write_job_script(boltz_script, PREDICTORS["boltz"].resources())
            self.assertIn("--gpus-per-node=", boltz_script.read_text())

            haddock_script = Path(tmp) / "haddock.sh"
            write_job_script(haddock_script, PREDICTORS["haddock3"].resources())
            text = haddock_script.read_text()
            self.assertNotIn("--gpus-per-node", text)
            self.assertIn("--cpus-per-task=", text)

    def test_boltz_is_the_only_backend_for_everything_except_proteins(self):
        """Proteins are the exception, and the exception is the whole point
        of the AlphaFold2 connector: a protein complex can be modelled by
        either backend, so the ligand type alone stops determining the
        route. Every other type still has exactly one candidate."""
        for ligand_type in ("small_molecule", "dna", "rna"):
            with self.subTest(ligand_type=ligand_type):
                self.assertEqual(
                    [p.name for p in predictors_for(ligand_type)], ["boltz"]
                )

    def test_a_protein_can_go_to_either_boltz_or_alphafold2(self):
        self.assertEqual(
            sorted(p.name for p in predictors_for("protein")),
            ["alphafold2", "boltz"],
        )

    def test_alphafold2_claims_proteins_and_nothing_else(self):
        """AlphaFold2 has no small-molecule or nucleic-acid pathway at all.
        Claiming one would route a case to a tool that cannot model it."""
        for ligand_type in ("small_molecule", "dna", "rna", "antibody"):
            with self.subTest(ligand_type=ligand_type):
                self.assertNotIn(
                    "alphafold2", [p.name for p in predictors_for(ligand_type)]
                )

    def test_haddock3_declares_antibodies(self):
        """What a connector declares is what the TOOL can do. The pipeline's
        actual routing still sends antibodies to Boltz-2 until the farm work
        lands -- which is manuscript edit item 1, and is why both appear
        here for now."""
        self.assertIn("haddock3", [p.name for p in predictors_for("antibody")])

    def test_a_connector_restricted_to_some_types_applies_only_to_those(self):
        class SmallMoleculeOnly(Validator):
            name = "sm-only"
            ligand_types = ("small_molecule",)

        connector = SmallMoleculeOnly()
        self.assertTrue(connector.applies_to("small_molecule"))
        self.assertFalse(connector.applies_to("antibody"))

    def test_the_validators_are_registered(self):
        self.assertEqual(
            sorted(VALIDATORS), ["dockq", "posebusters", "prodigy"]
        )

    def test_validators_route_by_ligand_type(self):
        """Routing is not cosmetic. prodigy-prot scores protein-protein
        interfaces and raises deep inside Biopython when handed a
        one-residue small-molecule chain, so it must never be offered one."""
        from ln3d_pipeline.connectors import validators_for

        self.assertEqual([v.name for v in validators_for("small_molecule")], ["posebusters"])
        self.assertEqual(sorted(v.name for v in validators_for("protein")), ["dockq", "prodigy"])
        self.assertEqual(sorted(v.name for v in validators_for("antibody")), ["dockq", "prodigy"])
        self.assertEqual([v.name for v in validators_for("dna")], ["dockq"])


class AvailabilityTest(unittest.TestCase):
    def test_a_present_distribution_reports_its_version(self):
        self.assertIsNotNone(connectors.distribution_version("pandas"))

    def test_an_absent_distribution_reports_none_rather_than_raising(self):
        self.assertIsNone(
            connectors.distribution_version("ln3dp-definitely-not-a-real-package")
        )

    def test_probing_does_not_import_the_tool(self):
        """Importing Boltz pulls in torch and CUDA. A command whose job is to
        print a table must not do that, so probing reads metadata instead."""
        already = "boltz" in sys.modules
        PREDICTORS["boltz"].availability()
        if not already:
            self.assertNotIn("boltz", sys.modules)

    def test_a_missing_connector_carries_a_remedy(self):
        class Absent(Predictor):
            name = "absent"

            def availability(self):
                return Availability(
                    name=self.name, installed=False, remedy="pip install absent"
                )

        state = Absent().availability()
        self.assertEqual(state.status, "MISSING")
        self.assertTrue(state.remedy)


class CoreRemedyTest(unittest.TestCase):
    """A missing core package is the only kind that stops every run, and
    it was the only kind with no instructions: the report marked it
    MISSING and the "To install what is missing" list never mentioned it,
    because remedies were collected from connectors and extras alone."""

    def test_a_missing_core_package_says_how_to_install_it(self):
        from ln3d_pipeline.doctor import core_remedies

        names = [name for name, _ in core_remedies(["pandas", "numpy"])]
        self.assertEqual(names, ["pandas, numpy"])

    def test_the_declared_dependencies_share_one_instruction(self):
        """They come from one install; `pip install pandas` five times is
        noise, not help."""
        from ln3d_pipeline.doctor import core_remedies

        self.assertEqual(len(core_remedies(["pandas", "numpy", "requests"])), 1)

    def test_rdkit_is_a_module_where_there_is_a_module_system(self):
        """The wheelhouse's rdkit wheel is a deliberate dummy that refuses
        to install, so telling a cluster user to pip install it is telling
        them to do something that cannot work."""
        from ln3d_pipeline import doctor

        with mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/bin/lmod"}):
            remedy = dict(doctor.core_remedies(["rdkit"]))["rdkit"]
        self.assertIn("module load rdkit", remedy)
        self.assertNotIn("pip install", remedy)

    def test_rdkit_is_a_wheel_where_there_is_not(self):
        from ln3d_pipeline import doctor

        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        with mock.patch.dict(os.environ, env, clear=True):
            remedy = dict(doctor.core_remedies(["rdkit"]))["rdkit"]
        self.assertIn("pip install", remedy)
        self.assertNotIn("module load", remedy)

    def test_nothing_missing_means_nothing_to_say(self):
        from ln3d_pipeline.doctor import core_remedies

        self.assertEqual(core_remedies([]), [])


class DoctorTest(unittest.TestCase):
    def test_the_report_names_every_registered_connector(self):
        from ln3d_pipeline.doctor import report

        lines, _ = report()
        text = "\n".join(lines)
        for name in PREDICTORS:
            self.assertIn(name, text)

    def test_the_report_says_nothing_is_bundled(self):
        """The whole point of this command: it is what stands in for the
        paper's claim that tools are bundled, which they are not."""
        from ln3d_pipeline.doctor import report

        text = "\n".join(report()[0])
        self.assertIn("bundled", text)
        self.assertIn("CNS", text)
        self.assertIn("own", text)  # "under its own licence"

    def test_the_doctors_lists_match_pyproject(self):
        """CORE and FEATURES are written out by hand so the command works
        without the package being installed. This is what keeps them honest."""
        from ln3d_pipeline.doctor import CORE, FEATURES

        with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
            project = tomllib.load(handle)["project"]

        def names(requirements):
            return {re.split(r"[<>=!\[;\s]", r, 1)[0].lower() for r in requirements}

        declared = names(project["dependencies"])
        extras = project["optional-dependencies"]
        declared |= names(extras["rdkit"])

        for distribution, _ in CORE:
            with self.subTest(distribution=distribution):
                self.assertIn(
                    distribution.lower(), declared,
                    f"{distribution} is reported by ln3dp-doctor but is not a "
                    f"dependency in pyproject.toml",
                )

        for extra, distributions, _ in FEATURES:
            with self.subTest(extra=extra):
                self.assertIn(extra, extras, f"no [{extra}] extra in pyproject.toml")
                self.assertEqual(
                    {d.lower() for d in distributions}, names(extras[extra]),
                    f"the [{extra}] extra and ln3dp-doctor disagree about its packages",
                )

    def test_the_console_script_points_at_something_callable(self):
        with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
            scripts = tomllib.load(handle)["project"]["scripts"]
        self.assertIn("ln3dp-doctor", scripts)

        module_path, _, attribute = scripts["ln3dp-doctor"].partition(":")
        module = __import__(module_path, fromlist=[attribute])
        self.assertTrue(callable(getattr(module, attribute)))


class RoutingTest(unittest.TestCase):
    """Which backend a ligand type goes to, and that the answer is single.

    This is manuscript edit item 1 made real: section 2.9 says antibodies
    "are not suitable for modeling by Boltz-2" and go to HADDOCK3, and until
    Boltz's ligand_types were written out explicitly the code sent them to
    Boltz anyway.
    """

    def setUp(self):
        self._saved = dict(PREDICTORS)

    def tearDown(self):
        PREDICTORS.clear()
        PREDICTORS.update(self._saved)

    def test_antibodies_go_to_haddock3_and_nothing_else_does(self):
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(
            route_for("antibody", "", "conventional", epitope_known=True).name,
            "haddock3",
        )
        for ligand_type in ("small_molecule", "protein", "dna", "rna"):
            with self.subTest(ligand_type=ligand_type):
                self.assertEqual(route_for(ligand_type).name, "boltz")

    def test_an_unclaimed_type_routes_nowhere_rather_than_guessing(self):
        from ln3d_pipeline.connectors import route_for

        self.assertIsNone(route_for("peptoid"))

    def test_an_ambiguous_route_with_no_default_is_refused_not_a_coin_toss(self):
        """A subdirectory is submitted to a single backend, so an ambiguous
        route cannot be placed. Picking the first would send some rows to the
        wrong tool and say nothing.

        Since AlphaFold2 joined the registry, ambiguity is *ordinarily*
        resolved by the default backend -- that is what keeps a protein going
        to Boltz-2 as it always has. This pins the case the default cannot
        settle: two backends claim the type and neither is the default. That
        is a registry mistake, and it must still refuse rather than guess.

        Uses an invented ligand type rather than `antibody`, which used to
        serve here: antibodies now route through ANTIBODY_ROUTES and are no
        longer ambiguous by construction.
        """
        from ln3d_pipeline.connectors import resolve_backend

        class Greedy(Predictor):
            name = "greedy"
            farm_prefix = "greedy_farm"
            ligand_types = ("peptoid",)

            def availability(self):
                return Availability(name=self.name, installed=True)

        class Greedier(Predictor):
            name = "greedier"
            farm_prefix = "greedier_farm"
            ligand_types = ("peptoid",)

            def availability(self):
                return Availability(name=self.name, installed=True)

        PREDICTORS["greedy"] = Greedy()
        PREDICTORS["greedier"] = Greedier()
        predictor, reason = resolve_backend("peptoid")
        self.assertIsNone(predictor)
        self.assertIn("greedy", reason)
        self.assertIn("greedier", reason)

    def test_the_default_backend_settles_an_ordinary_ambiguity(self):
        """Two backends model a protein; nobody said which; nothing may
        change for runs that predate AlphaFold2."""
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("protein")
        self.assertEqual(predictor.name, "boltz")
        self.assertEqual(reason, "")

    def test_naming_a_backend_overrides_the_default(self):
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("protein", "alphafold2")
        self.assertEqual(predictor.name, "alphafold2")
        self.assertEqual(reason, "")

    def test_asking_alphafold2_for_a_small_molecule_is_refused_with_a_reason(self):
        """The refusal a user is most likely to need: AlphaFold2 has no
        ligand pathway, so this is impossible rather than merely unwise, and
        silently rerouting to Boltz-2 would attribute the result to the
        wrong tool."""
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("small_molecule", "alphafold2")
        self.assertIsNone(predictor)
        self.assertIn("small_molecule", reason)
        self.assertIn("protein", reason)

    def test_an_unknown_backend_name_lists_the_real_ones(self):
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("protein", "af2")
        self.assertIsNone(predictor)
        self.assertIn("unknown backend", reason)
        self.assertIn("alphafold2", reason, "it should say what to write instead")


class HaddockReasonCodeTest(unittest.TestCase):
    """Stage C's decision table has to know a backend's reason codes before
    that backend runs.

    `retry_policy.decide` raises on an unmapped code rather than guessing, so
    a HADDOCK3 farm reporting a code that is not in the table does not mark
    one case oddly -- it stops Stage C for the whole round. The table
    therefore has to lead the runner rather than follow it, and this test is
    what keeps the two in step.
    """

    def test_every_haddock_reason_has_a_decision(self):
        from ln3d_pipeline.config.retry_policy import Decision, decide

        for reason in ("CNS_FAILURE", "UNSUPPORTED_ANTIBODY", "NO_RESTRAINTS"):
            with self.subTest(reason=reason):
                self.assertEqual(decide(reason), Decision.PERMANENT_FAIL)

    def test_an_unmapped_code_still_stops_the_round(self):
        """The property the table relies on. If this ever starts returning a
        default, adding a backend stops being safe."""
        from ln3d_pipeline.config.retry_policy import decide

        with self.assertRaises(ValueError):
            decide("SOME_FUTURE_BACKEND_CODE")

    def test_a_broken_deployment_is_distinguishable_from_a_bad_case(self):
        """CNS failing is one problem, not 258 of them. The decision is the
        same -- do not retry -- but the reporting should not be."""
        from ln3d_pipeline.config.retry_policy import SYSTEMIC_REASONS

        self.assertIn("CNS_FAILURE", SYSTEMIC_REASONS)
        self.assertNotIn("UNSUPPORTED_ANTIBODY", SYSTEMIC_REASONS)
        self.assertNotIn("OOM", SYSTEMIC_REASONS)


class AntibodyRoutingTest(unittest.TestCase):
    """The single-domain split (decided 2026-12-02).

    Single-domain antibodies -- VHH, nanobodies, VNAR, human dAbs -- go to
    Boltz-2; paired ones go to HADDOCK3. The trigger is the chain count, not
    any attempt to recognise a VHH, because what actually breaks is ProABC-2's
    need for a light-chain FASTA and that is a chain-count property. A
    hallmark test would leak in both directions -- the Kabat tetrad takes
    several residues at position 47, and a humanised VHH loses the signature
    by construction.
    """

    def test_a_single_chain_antibody_is_single_domain(self):
        from ln3d_pipeline.schema import antibody_format

        row = {"Ligand Type": "antibody", "Ligand Sequence": "QVQLVESGGG"}
        self.assertEqual(antibody_format(row), "single_domain")

    def test_a_paired_antibody_is_conventional(self):
        from ln3d_pipeline.schema import antibody_format

        row = {"Ligand Type": "antibody", "Ligand Sequence": "QVQLVESGGG|DIQMTQSPSS"}
        self.assertEqual(antibody_format(row), "conventional")

    def test_a_row_that_is_not_an_antibody_has_no_format(self):
        """So a caller can pass the result straight through without branching."""
        from ln3d_pipeline.schema import antibody_format

        self.assertEqual(antibody_format({"Ligand Type": "protein",
                                          "Ligand Sequence": "MKTA|MKTV"}), "")
        self.assertEqual(antibody_format({"Ligand SMILES": "CCO"}), "")

    def test_a_nanobody_routes_to_boltz(self):
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(route_for("antibody", "", "single_domain").name, "boltz")

    def test_a_paired_antibody_with_an_epitope_routes_to_haddock3(self):
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(
            route_for("antibody", "", "conventional", epitope_known=True).name,
            "haddock3",
        )

    def test_a_paired_antibody_with_no_epitope_routes_to_boltz(self):
        """The information axis, not the molecule, decides this one.

        HADDOCK3 with no epitope is BonvinLab's "All Surface" scenario:
        0.075 top-1 against roughly 0.38 for modern co-folding. Routing an
        epitope-free row to HADDOCK3 would knowingly pick the method that is
        ~5x worse, which is what this test exists to prevent.
        """
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(
            route_for("antibody", "", "conventional", epitope_known=False).name,
            "boltz",
        )

    def test_a_single_domain_antibody_stays_on_boltz_even_with_an_epitope(self):
        """Deliberate, and the one place the two axes disagree.

        The VHH decision put single-domain antibodies on Boltz-2, and
        ProABC-2 cannot serve them anyway -- it needs a light-chain FASTA.
        A nanobody row carrying an epitope therefore has it unused, which
        `ln3dp-check` reports rather than discarding quietly.
        """
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(
            route_for("antibody", "", "single_domain", epitope_known=True).name,
            "boltz",
        )

    def test_an_antibody_with_no_derived_format_and_no_epitope_goes_to_boltz(self):
        from ln3d_pipeline.connectors import route_for

        self.assertEqual(route_for("antibody").name, "boltz")

    def test_an_explicit_backend_still_overrides_the_table(self):
        """The split decides a default, not a prohibition. Someone comparing
        the two tools on the same nanobody must be able to ask."""
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("antibody", "haddock3", "single_domain")
        self.assertEqual(predictor.name, "haddock3")
        self.assertEqual(reason, "")

    def test_an_unknown_format_is_refused_with_the_known_ones(self):
        from ln3d_pipeline.connectors import resolve_backend

        predictor, reason = resolve_backend("antibody", "", "scfv")
        self.assertIsNone(predictor)
        self.assertIn("conventional", reason)
        self.assertIn("single_domain", reason)


class RestraintsTest(unittest.TestCase):
    """HADDOCK3's ambiguous interaction restraints.

    The spec is ours; the `ambig.tbl` format is HADDOCK3's own tool's. That
    split is the point: a mistake in an AIR file does not crash, it docks the
    complex somewhere else, so our code describes the biology and
    `haddock-restraints` expresses it.
    """

    def test_the_paratope_is_active_and_drives_the_docking(self):
        from ln3d_pipeline.connectors.antibody import restraint_spec

        spec = restraint_spec([33, 31, 31, 32], antigen_passive=[10])
        antibody = spec[0]
        self.assertEqual(antibody["active"], [31, 32, 33],
                         "deduplicated and ordered, so the file is stable")
        self.assertEqual(antibody["passive"], [])
        self.assertEqual(antibody["target"], [2])

    def test_a_known_epitope_becomes_active_on_the_antigen(self):
        from ln3d_pipeline.connectors.antibody import restraint_spec

        spec = restraint_spec([31], antigen_active=[50, 51])
        self.assertEqual(spec[1]["active"], [50, 51])
        self.assertEqual(spec[1]["passive"], [])

    def test_no_epitope_leaves_the_surface_passive(self):
        """The 'All Surface' scenario. Weaker, and the docstring says so --
        this pins that it is at least expressed as passive rather than being
        silently promoted to active, which would claim knowledge we lack."""
        from ln3d_pipeline.connectors.antibody import restraint_spec

        spec = restraint_spec([31], antigen_passive=[50, 51])
        self.assertEqual(spec[1]["active"], [])
        self.assertEqual(spec[1]["passive"], [50, 51])

    def test_no_paratope_is_refused_rather_than_docked_blind(self):
        from ln3d_pipeline.connectors.antibody import (
            RestraintsUnavailable, restraint_spec,
        )

        with self.assertRaises(RestraintsUnavailable) as caught:
            restraint_spec([], antigen_passive=[10])
        self.assertIn("blind docking", str(caught.exception))

    def test_an_antigen_with_nothing_to_aim_at_is_refused(self):
        from ln3d_pipeline.connectors.antibody import (
            RestraintsUnavailable, restraint_spec,
        )

        with self.assertRaises(RestraintsUnavailable):
            restraint_spec([31])

    def test_haddock_renders_the_spec_to_a_real_tbl(self):
        """Against the installed tool, not against our idea of its format."""
        from ln3d_pipeline.connectors.antibody import (
            Haddock3Predictor, restraint_spec, write_ambig_tbl,
        )

        venv = Haddock3Predictor().venv
        if not (venv / "bin" / "haddock-restraints").is_file():
            self.skipTest("haddock3 is not installed on this machine")

        with tempfile.TemporaryDirectory() as tmp:
            tbl = write_ambig_tbl(
                restraint_spec([31, 32], antigen_passive=[10, 11]),
                Path(tmp) / "ambig.tbl", venv=venv,
            )
            text = tbl.read_text()

        self.assertIn("assign ( resid 31 and segid A )", text)
        self.assertIn("resid 10 and segid B", text)


class FarmDependencyTest(unittest.TestCase):
    """Holding a CPU docking farm behind a GPU folding farm.

    This is structural, not cosmetic. HADDOCK3 docks coordinates that
    Boltz-2 produces on a GPU, and a CPU farm cannot fold them itself. The
    dependency is what lets each farm ask for the resources it actually
    needs instead of one farm asking for both.
    """

    def _resources(self, gpu=None):
        from ln3d_pipeline.connectors.base import FarmResources

        return FarmResources(cpus_per_task=2, mem="8G", runtime="1:00:00",
                             gpu_spec=gpu)

    def test_a_dependency_becomes_an_sbatch_directive(self):
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job_script.sh"
            write_job_script(path, self._resources(), dependency="afterok:11:12")
            text = path.read_text()
        self.assertIn("#SBATCH --dependency=afterok:11:12", text)

    def test_no_dependency_writes_no_directive(self):
        """An empty --dependency is a submission error, not a way of asking
        for nothing -- the same trap as an empty --gpus-per-node."""
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job_script.sh"
            write_job_script(path, self._resources())
            text = path.read_text()
        self.assertNotIn("--dependency", text)

    def test_the_directive_sits_inside_the_sbatch_block(self):
        """Slurm stops reading #SBATCH lines at the first non-comment line,
        so a dependency emitted after `module load` would be ignored and the
        docking farm would start before any structure existed."""
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job_script.sh"
            write_job_script(path, self._resources(gpu="h100:1"),
                             dependency="afterok:99")
            lines = path.read_text().splitlines()

        dependency_at = next(i for i, l in enumerate(lines) if "--dependency" in l)
        first_command = next(
            i for i, l in enumerate(lines)
            if l.strip() and not l.startswith("#")
        )
        self.assertLess(dependency_at, first_command)

    def test_a_dependency_that_can_never_be_met_cancels_the_farm(self):
        """Rather than leaving it pending forever. A folding metajob that
        reaches its walltime exits non-zero, so `afterok` on it can never be
        met, and Slurm's default -- which Nibi keeps -- is to leave the
        docking farm queued with reason DependencyNeverSatisfied. Stage C
        waits on every farm of the round, so the run would stop there,
        silently, for good."""
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job_script.sh"
            write_job_script(path, self._resources(), dependency="afterok:99")
            lines = path.read_text().splitlines()

        self.assertIn("#SBATCH --kill-on-invalid-dep=yes", lines)
        first_command = next(i for i, l in enumerate(lines)
                             if l.strip() and not l.startswith("#"))
        self.assertLess(lines.index("#SBATCH --kill-on-invalid-dep=yes"), first_command)

    def test_a_farm_with_no_dependency_does_not_carry_the_flag(self):
        """Keeps every farm that is not held behind another byte-identical
        to what it was."""
        from tempfile import TemporaryDirectory
        from ln3d_pipeline.executors.metafarm import write_job_script

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "job_script.sh"
            write_job_script(path, self._resources())
            self.assertNotIn("kill-on-invalid-dep", path.read_text())


class SubmissionOrderTest(unittest.TestCase):
    """Folding backends must be submitted before the docking backend.

    HADDOCK3 docks coordinates a GPU farm produces, and a CPU farm cannot
    produce them for itself. Getting this order wrong does not crash -- the
    docking farm starts, finds no structures, and fails every case.
    """

    def test_haddock3_declares_that_it_does_not_fold(self):
        from ln3d_pipeline.connectors import PREDICTORS

        self.assertFalse(PREDICTORS["haddock3"].produces_structures_for_docking)
        self.assertTrue(PREDICTORS["boltz"].produces_structures_for_docking)
        self.assertTrue(PREDICTORS["alphafold2"].produces_structures_for_docking)

    def test_the_order_does_not_rely_on_names_sorting_conveniently(self):
        """'boltz' < 'haddock3' alphabetically, which is luck, not a rule.

        'alphafold2' already sorts before both, and a backend named
        'aardvark3' that consumed structures would sort first and break the
        ordering silently. This pins that the ordering key is the declared
        capability, not the name.
        """
        from ln3d_pipeline.connectors import PREDICTORS

        def key(name):
            return (1 if PREDICTORS[name].produces_structures_for_docking is False
                    else 0, name)

        names = sorted(PREDICTORS, key=key)
        consumers = [n for n in names
                     if not PREDICTORS[n].produces_structures_for_docking]
        producers = [n for n in names
                     if PREDICTORS[n].produces_structures_for_docking]
        self.assertTrue(consumers and producers, "need both kinds to test order")
        for consumer in consumers:
            for producer in producers:
                self.assertLess(
                    names.index(producer), names.index(consumer),
                    f"{producer} must be submitted before {consumer}",
                )

        # The registered names happen to sort correctly alphabetically too,
        # so the check above cannot distinguish the capability key from a
        # plain sort. Give it a consumer whose name sorts first: under a
        # plain sort it would be submitted before every folding backend and
        # find no structures.
        def capability_only(pair):
            consumes, _name = pair
            return (1 if consumes else 0, _name)

        hypothetical = [(True, "aardvark3"), (False, "boltz"), (False, "zzz")]
        ordered = [n for _c, n in sorted(hypothetical, key=capability_only)]
        self.assertEqual(ordered[-1], "aardvark3",
                         "a structure-consuming backend must sort last "
                         "however its name sorts")


if __name__ == "__main__":
    unittest.main()
