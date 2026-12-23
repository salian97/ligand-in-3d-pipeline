"""
The gate that keeps cases with no alignment out of the folding farm.

This pipeline folds in Mode 2 exclusively: there is no `--use_msa_server`
fallback at predict time. A case whose protein has no precomputed MSA
therefore does not fail loudly -- it folds a single sequence with no
alignment and produces a confident-looking structure of nothing. The gate is
the only thing standing between a failed alignment and that outcome, so what
it matches on has to be right.

It matched the wrong thing. `subdirectory_key.csv` names each subdirectory's
*target id* (`P00374`), while `msa_precompute_failures.log` is keyed by
`msa_key` -- a hash of the sequence (`f01679b357e85183`). The two sets cannot
intersect, so the gate excluded nothing, ever, and `msa_excluded_subdirs.csv`
was always empty while the message pointing users at it was always wrong.

A sequence hash is also the only key that can work here: a case may hold more
than one protein chain, and a protein *ligand* has no entry in the target
column at all.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_msa_gate -v
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.framework.msa_handler import msa_key
from ln3d_pipeline.prepare_farm import gate_msa_failures

TARGET_A = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGLDPQ"
TARGET_B = "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQ"
LIGAND_PROTEIN = "GIVEQCCTSICSLYQLENYCNAAKFESNFNTQATNRNTD"


class MsaGateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        (self.run_dir / "yamls").mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def _case(self, subdir, target_id, sequences):
        """One case on disk, with a protein block per sequence."""
        folder = self.run_dir / "yamls" / subdir
        folder.mkdir(parents=True, exist_ok=True)
        blocks = ["sequences:\n"]
        for chain_id, sequence in zip("ABCD", sequences):
            blocks.append("- protein:\n")
            blocks.append(f"    id: {chain_id}\n")
            blocks.append(f"    sequence: {sequence}\n")
        (folder / f"{subdir}_case.yaml").write_text("".join(blocks))
        self._key_rows.append((subdir, target_id))

    def _build(self, cases, failed_sequences):
        """A run directory: cases, the key file, and a failure log."""
        self._key_rows = []
        for subdir, target_id, sequences in cases:
            self._case(subdir, target_id, sequences)

        with open(self.run_dir / "subdirectory_key.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["subdir_code", "target_id", "backend"])
            for subdir, target_id in self._key_rows:
                writer.writerow([subdir, target_id, "boltz"])

        if failed_sequences is not None:
            lines = [
                f"{msa_key(seq)}\tconnection refused after 5 attempts\n"
                for seq in failed_sequences
            ]
            (self.run_dir / "msa_precompute_failures.log").write_text("".join(lines))

    def _excluded_csv(self):
        path = self.run_dir / "msa_excluded_subdirs.csv"
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def test_a_case_whose_target_alignment_failed_is_excluded(self):
        """D-05, at its simplest.

        Without this the case is submitted and folds with no alignment --
        silently, since nothing downstream distinguishes "folded badly" from
        "folded with no MSA".
        """
        self._build(
            cases=[("00", "PA", [TARGET_A]), ("01", "PB", [TARGET_B])],
            failed_sequences=[TARGET_A],
        )

        excluded = gate_msa_failures(self.run_dir)

        self.assertEqual(excluded, ["00"])

    def test_a_case_whose_alignments_all_succeeded_is_kept(self):
        self._build(
            cases=[("00", "PA", [TARGET_A]), ("01", "PB", [TARGET_B])],
            failed_sequences=[],
        )

        self.assertEqual(gate_msa_failures(self.run_dir), [])

    def test_a_protein_ligand_failing_excludes_the_case_too(self):
        """A protein ligand needs an alignment as much as the target does,
        and it appears in no target column -- so a gate keyed on target id
        could not have caught this one even in principle."""
        self._build(
            cases=[("00", "PA", [TARGET_A, LIGAND_PROTEIN])],
            failed_sequences=[LIGAND_PROTEIN],
        )

        self.assertEqual(gate_msa_failures(self.run_dir), ["00"])

    def test_two_cases_sharing_one_failed_sequence_are_both_excluded(self):
        """The cache is keyed by sequence, so one failure can span cases."""
        self._build(
            cases=[("00", "PA", [TARGET_A]), ("01", "PA", [TARGET_A])],
            failed_sequences=[TARGET_A],
        )

        self.assertEqual(gate_msa_failures(self.run_dir), ["00", "01"])

    def test_the_report_names_the_subdirectory_and_its_target(self):
        """Stage D reads this file to attribute FAILED_MSA_PRECOMPUTE per pair."""
        self._build(
            cases=[("00", "PA", [TARGET_A])],
            failed_sequences=[TARGET_A],
        )

        gate_msa_failures(self.run_dir)

        rows = self._excluded_csv()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["subdir_code"], "00")
        self.assertEqual(rows[0]["target_id"], "PA")

    def test_no_failure_log_means_nothing_is_excluded(self):
        """The ordinary case: every alignment succeeded, so there is no log."""
        self._build(
            cases=[("00", "PA", [TARGET_A])],
            failed_sequences=None,
        )

        self.assertEqual(gate_msa_failures(self.run_dir), [])
        self.assertEqual(self._excluded_csv(), [])


if __name__ == "__main__":
    unittest.main()
