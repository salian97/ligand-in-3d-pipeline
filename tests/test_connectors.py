"""
Tests for the connector registry and `ln3dp-doctor`.

The registry's first job is not routing or extensibility in the abstract: it
is to stop Stage D from being blind to a backend. Before it, consolidation
globbed for the literal string "boltz2_farm", so any other backend's farm
would simply never have been found. Those tests come first.
"""

import re
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
                build_farm(farm_dir, yaml_root, run_dir / "out",
                           predictor=predictor, subdir_names=["0000"])

                found = [p.name for p in farm_directories(run_dir)]
                self.assertIn(
                    farm_dir.name, found,
                    f"Stage D cannot see the farm {name} just built",
                )

    def test_only_a_gpu_backend_requests_a_gpu(self):
        """An empty or zero --gpus-per-node is a submission error, so a CPU
        backend must have no such directive at all -- and asking for a GPU it
        never uses would queue HADDOCK3 behind GPU work and idle the card."""
        from ln3d_pipeline.prepare_farm import write_job_script

        with TemporaryDirectory() as tmp:
            boltz_script = Path(tmp) / "boltz.sh"
            write_job_script(boltz_script, PREDICTORS["boltz"].resources())
            self.assertIn("--gpus-per-node=", boltz_script.read_text())

            haddock_script = Path(tmp) / "haddock.sh"
            write_job_script(haddock_script, PREDICTORS["haddock3"].resources())
            text = haddock_script.read_text()
            self.assertNotIn("--gpus-per-node", text)
            self.assertIn("--cpus-per-task=", text)

    def test_only_boltz_handles_the_non_antibody_types(self):
        for ligand_type in ("small_molecule", "protein", "dna", "rna"):
            with self.subTest(ligand_type=ligand_type):
                self.assertEqual(
                    [p.name for p in predictors_for(ligand_type)], ["boltz"]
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


if __name__ == "__main__":
    unittest.main()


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

        self.assertEqual(route_for("antibody").name, "haddock3")
        for ligand_type in ("small_molecule", "protein", "dna", "rna"):
            with self.subTest(ligand_type=ligand_type):
                self.assertEqual(route_for(ligand_type).name, "boltz")

    def test_an_unclaimed_type_routes_nowhere_rather_than_guessing(self):
        from ln3d_pipeline.connectors import route_for

        self.assertIsNone(route_for("peptoid"))

    def test_two_backends_claiming_one_type_is_an_error_not_a_coin_toss(self):
        """A subdirectory is submitted to a single backend, so an ambiguous
        route cannot be placed. Picking the first would send some antibodies
        to the wrong tool and say nothing."""
        from ln3d_pipeline.connectors import route_for

        class Greedy(Predictor):
            name = "greedy"
            farm_prefix = "greedy_farm"
            ligand_types = ("antibody",)

            def availability(self):
                return Availability(name=self.name, installed=True)

        PREDICTORS["greedy"] = Greedy()
        with self.assertRaises(ValueError) as caught:
            route_for("antibody")
        self.assertIn("haddock3", str(caught.exception))
        self.assertIn("greedy", str(caught.exception))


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
