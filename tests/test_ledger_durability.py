"""
The run ledger is the only cross-run record of what this pipeline has ever
produced, and of where each structure lives. Two ways it can be destroyed:

1. **Downgrade.** Stage D writes a QA row for *every* pair in the run,
   including pairs it never attempted because a previous run had already
   settled them. Those arrive as ``FILTERED_OUT`` with no ``cif_path``. Writing
   them back rewrites history: a ``SUCCESS`` from a previous run becomes
   ``FILTERED_OUT`` and the path to its structure is lost.

2. **A torn write.** ``save()`` rewrites the file in place. Interrupted -- by a
   kill, a full filesystem or an inode quota -- it leaves a *valid-looking*
   shorter CSV, so every pair past the cut silently reads as "never attempted".

Both are about not losing what earlier runs proved. Neither is about what the
current run computed, which is still free to overwrite anything it did attempt.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_ledger_durability -v
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline.consolidate_and_qa import update_run_ledger
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.schema import LIGAND_ID_COLUMN, TARGET_ID_COLUMN

QA_FIELDS = [LIGAND_ID_COLUMN, TARGET_ID_COLUMN, "status", "reason", "round"]

SETTLED_REASON = "pair already settled in run_ledger.csv from a previous run"


class LedgerDowngradeTest(unittest.TestCase):
    """A pair this run never attempted must keep the record it already had."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run-under-test"
        self.run_dir.mkdir(parents=True)
        self.ledger_path = Path(self._tmp.name) / "run_ledger.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def _ledger_with(self, rows):
        """A ledger on disk holding the given (ligand, target, status, cif) rows."""
        ledger = RunLedger(self.ledger_path)
        for ligand, target, status, cif in rows:
            ledger.set(
                ligand, target,
                status=status, reason="", round="",
                cif_path=cif, run_id="an-earlier-run",
            )
        ledger.save()
        return RunLedger(self.ledger_path)

    def _qa_report(self, rows):
        """A Stage D QA report naming (ligand, target, status, reason)."""
        path = self.run_dir / "qa_report.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=QA_FIELDS)
            writer.writeheader()
            for ligand, target, status, reason in rows:
                writer.writerow({
                    LIGAND_ID_COLUMN: ligand,
                    TARGET_ID_COLUMN: target,
                    "status": status,
                    "reason": reason,
                    "round": "",
                })
        return path

    def test_a_previous_success_survives_being_filtered_out(self):
        """The whole of D-01: a re-run must not erase an earlier SUCCESS.

        Stage A drops the pair precisely *because* the ledger says SUCCESS, so
        the QA report calls it FILTERED_OUT. Writing that back would destroy the
        one record of where the structure is.
        """
        ledger = self._ledger_with([
            ("DB001", "P00001", "SUCCESS", "/structures/DB001_P00001.cif"),
        ])
        qa = self._qa_report([
            ("DB001", "P00001", "FILTERED_OUT", SETTLED_REASON),
        ])

        update_run_ledger(self.run_dir, qa, ledger, cif_paths={})

        row = RunLedger(self.ledger_path).get("DB001", "P00001")
        self.assertEqual(row["status"], "SUCCESS")
        self.assertEqual(row["cif_path"], "/structures/DB001_P00001.cif")

    def test_a_previous_permanent_fail_is_not_relabelled_either(self):
        """Any terminal status is a result; FILTERED_OUT is the absence of one."""
        ledger = self._ledger_with([
            ("DB002", "P00002", "PERMANENT_FAIL_HISTORICAL", ""),
        ])
        qa = self._qa_report([
            ("DB002", "P00002", "FILTERED_OUT", SETTLED_REASON),
        ])

        update_run_ledger(self.run_dir, qa, ledger, cif_paths={})

        row = RunLedger(self.ledger_path).get("DB002", "P00002")
        self.assertEqual(row["status"], "PERMANENT_FAIL_HISTORICAL")

    def test_this_run_may_still_record_what_it_actually_did(self):
        """The guard protects history; it must not freeze the ledger.

        A pair this run really folded overwrites whatever was there before --
        including a previous failure, which is the point of retrying.
        """
        ledger = self._ledger_with([
            ("DB003", "P00003", "PERMANENT_FAIL_OOM", ""),
        ])
        qa = self._qa_report([("DB003", "P00003", "SUCCESS", "")])

        update_run_ledger(
            self.run_dir, qa, ledger,
            cif_paths={("DB003", "P00003"): "/structures/DB003_P00003.cif"},
        )

        row = RunLedger(self.ledger_path).get("DB003", "P00003")
        self.assertEqual(row["status"], "SUCCESS")
        self.assertEqual(row["cif_path"], "/structures/DB003_P00003.cif")
        self.assertEqual(row["run_id"], "run-under-test")

    def test_a_genuinely_new_pair_is_recorded_as_filtered_out(self):
        """FILTERED_OUT is still the right answer for a pair with no history."""
        ledger = self._ledger_with([])
        qa = self._qa_report([
            ("DB004", "P00004", "FILTERED_OUT", "no usable ligand representation"),
        ])

        update_run_ledger(self.run_dir, qa, ledger, cif_paths={})

        row = RunLedger(self.ledger_path).get("DB004", "P00004")
        self.assertEqual(row["status"], "FILTERED_OUT")

    def test_a_recorded_structure_path_is_never_blanked(self):
        """Second guard: this run producing no file must not erase the old path.

        Distinct from the status guard -- it holds even when the status is one
        this run is entitled to write.
        """
        ledger = self._ledger_with([
            ("DB005", "P00005", "SUCCESS", "/structures/DB005_P00005.cif"),
        ])
        qa = self._qa_report([("DB005", "P00005", "SUCCESS", "")])

        update_run_ledger(self.run_dir, qa, ledger, cif_paths={})

        row = RunLedger(self.ledger_path).get("DB005", "P00005")
        self.assertEqual(row["cif_path"], "/structures/DB005_P00005.cif")

    def test_the_whole_historical_record_survives_a_rerun_that_folds_nothing(self):
        """The real shape of the hazard: many settled pairs, one new one.

        This is what a ledger-aware re-run looks like -- almost every pair is
        dropped as settled, so almost every QA row is FILTERED_OUT.
        """
        settled = [
            (f"DB{i:04d}", f"P{i:05d}", "SUCCESS", f"/structures/s{i}.cif")
            for i in range(50)
        ]
        ledger = self._ledger_with(settled)
        qa = self._qa_report(
            [(lig, tgt, "FILTERED_OUT", SETTLED_REASON) for lig, tgt, _, _ in settled]
        )

        update_run_ledger(self.run_dir, qa, ledger, cif_paths={})

        after = RunLedger(self.ledger_path)
        survivors = [
            after.get(lig, tgt) for lig, tgt, _, _ in settled
        ]
        self.assertTrue(
            all(r["status"] == "SUCCESS" for r in survivors),
            "a re-run that folded nothing rewrote settled rows",
        )
        self.assertTrue(
            all(r["cif_path"] for r in survivors),
            "a re-run that folded nothing blanked recorded structure paths",
        )


class LedgerAtomicWriteTest(unittest.TestCase):
    """An interrupted save must leave the previous file, not half of one."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name) / "run_ledger.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def _populated(self, count):
        ledger = RunLedger(self.path)
        for i in range(count):
            ledger.set(
                f"DB{i:04d}", f"P{i:05d}",
                status="SUCCESS", reason="", round="",
                cif_path=f"/structures/s{i}.cif", run_id="an-earlier-run",
            )
        ledger.save()
        return ledger

    def test_a_save_that_dies_midway_leaves_the_old_file_intact(self):
        """D-02: no truncate-in-place.

        The failure is injected in the row writer, so it happens *after* the
        write has begun -- exactly the window a kill or a quota error hits.
        """
        self._populated(40)
        before = self.path.read_text()

        ledger = RunLedger(self.path)
        ledger.set(
            "DB9999", "P99999",
            status="SUCCESS", reason="", round="",
            cif_path="/structures/new.cif", run_id="the-interrupted-run",
        )

        real_writerow = csv.DictWriter.writerow
        calls = {"n": 0}

        def die_partway(self_writer, row):
            calls["n"] += 1
            if calls["n"] > 10:
                raise OSError(28, "No space left on device")
            return real_writerow(self_writer, row)

        with mock.patch.object(csv.DictWriter, "writerow", die_partway):
            with self.assertRaises(OSError):
                ledger.save()

        self.assertEqual(
            self.path.read_text(), before,
            "an interrupted save left a truncated ledger in place",
        )

    def test_a_completed_save_still_replaces_the_file(self):
        """The atomic path must actually publish the new contents."""
        ledger = self._populated(5)
        ledger.set(
            "DB9999", "P99999",
            status="SUCCESS", reason="", round="",
            cif_path="/structures/new.cif", run_id="a-later-run",
        )
        ledger.save()

        reread = RunLedger(self.path)
        self.assertEqual(len(reread), 6)
        self.assertEqual(reread.get("DB9999", "P99999")["run_id"], "a-later-run")

    def test_no_stray_temporary_file_is_left_behind(self):
        """A temp+rename must not litter the state directory."""
        ledger = self._populated(3)
        ledger.save()
        siblings = sorted(p.name for p in self.path.parent.iterdir())
        self.assertEqual(siblings, ["run_ledger.csv"])


class OrchestrationStateAtomicityTest(unittest.TestCase):
    """The run's own state file, which Stage C reads to resume the run.

    Unlike the ledger this is recreated per run, so losing it costs one run
    rather than the project's history -- but it *grows* with every round, and
    a torn write leaves JSON that will not parse at all. Stage C then cannot
    find the farms it must classify or the jobs it must chain behind, and the
    run stalls with no way to resume it.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        self.run_dir.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _state(self, rounds):
        from ln3d_pipeline import orchestration_state as state_mod

        state = state_mod.init(self.run_dir, run_id="a-run", max_rounds=3)
        for n in range(rounds):
            state_mod.append_round(
                self.run_dir, state,
                round_num=n + 1,
                farm_dirs=[f"round_{n + 1}/boltz2_farm"],
                job_ids=[str(1000 + n)],
                n_cases=10,
            )
        return state

    def test_a_write_that_dies_midway_leaves_the_previous_state(self):
        from ln3d_pipeline import orchestration_state as state_mod

        state = self._state(2)
        before = state_mod.state_path(self.run_dir).read_text()

        state["rounds"].append({"round": 3, "farm_dirs": [], "job_ids": []})

        # Injected at the publish step. This distinguishes the two
        # implementations in both directions: the old one never called
        # os.replace, so it would not raise here at all -- and by the time
        # it could have, it had already truncated the destination.
        # The truncation window itself is covered at the helper level, in
        # AtomicWriteTest below.
        def die(*_args, **_kwargs):
            raise OSError(28, "No space left on device")

        with mock.patch("ln3d_pipeline.atomic.os.replace", side_effect=die):
            with self.assertRaises(OSError):
                state_mod.save(self.run_dir, state)

        self.assertEqual(
            state_mod.state_path(self.run_dir).read_text(), before,
            "an interrupted save left the run's state unreadable",
        )

    def test_a_completed_save_replaces_the_file(self):
        from ln3d_pipeline import orchestration_state as state_mod

        self._state(1)
        state = state_mod.load(self.run_dir)
        self.assertEqual(len(state["rounds"]), 1)

        state_mod.append_round(
            self.run_dir, state,
            round_num=2, farm_dirs=["round_2/boltz2_farm"],
            job_ids=["2000"], n_cases=5,
        )

        self.assertEqual(len(state_mod.load(self.run_dir)["rounds"]), 2)

    def test_no_stray_temporary_file_is_left_behind(self):
        from ln3d_pipeline import orchestration_state as state_mod

        self._state(2)
        strays = [p.name for p in self.run_dir.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(strays, [])


class AtomicWriteTest(unittest.TestCase):
    """The shared helper both of the above now go through."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name) / "nested" / "file.txt"

    def tearDown(self):
        self._tmp.cleanup()

    def test_it_creates_the_parent_directory(self):
        from ln3d_pipeline.atomic import write_text_atomic

        write_text_atomic(self.path, "hello")
        self.assertEqual(self.path.read_text(), "hello")

    def test_a_failure_leaves_no_file_where_there_was_none(self):
        from ln3d_pipeline.atomic import atomic_write

        with self.assertRaises(ValueError):
            with atomic_write(self.path) as f:
                f.write("partial")
                raise ValueError("boom")

        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_a_failure_leaves_an_existing_file_untouched(self):
        from ln3d_pipeline.atomic import atomic_write, write_text_atomic

        write_text_atomic(self.path, "original")

        with self.assertRaises(ValueError):
            with atomic_write(self.path) as f:
                f.write("replacement")
                raise ValueError("boom")

        self.assertEqual(self.path.read_text(), "original")

    def test_a_keyboard_interrupt_also_cleans_up(self):
        """BaseException, not Exception: a Ctrl-C mid-write is the common case."""
        from ln3d_pipeline.atomic import atomic_write

        with self.assertRaises(KeyboardInterrupt):
            with atomic_write(self.path) as f:
                f.write("partial")
                raise KeyboardInterrupt

        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
