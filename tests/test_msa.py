"""
Tests for the precomputed-MSA round trip: the generator records every
protein chain it writes, and the patcher gives each one its own MSA.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_msa -v
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml as pyyaml

import ln3d_pipeline.config.cluster_settings as cs
from ln3d_pipeline.framework.msa_handler import msa_key
from ln3d_pipeline.framework.patch_msa_references import (
    patch_yaml_file,
    protein_sequence_lines,
)

TARGET_A = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGLDPQ"
TARGET_B = "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQ"
LIGAND_PROTEIN = "GIVEQCCTSICSLYQLENYCNAAKFESNFNTQATNRNTD"


class MSAChainTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._orig = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.MAX_PROTEIN_LENGTH = 500

        self.run_dir = self.work / "run"
        db = self.work / "db.csv"
        with open(db, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand SMILES",
                             "Ligand Sequence", "Target ID", "Target Sequence"])
            writer.writerows([
                ("LIG001", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", "", "PA", TARGET_A),
                ("LIG002", "protein", "", LIGAND_PROTEIN, "PB", TARGET_B),
            ])

        from ln3d_pipeline.generate_yamls import run as stage_a_run
        self.stats = stage_a_run(self.run_dir, db)
        self.msa_dir = self.run_dir / "msa_cache"
        self.msa_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH = self._orig
        self._tmp.cleanup()

    def _yamls(self):
        return sorted((self.run_dir / "yamls").rglob("*.yaml"))

    def _write_fake_msas(self, sequences, fmt="csv"):
        """Put an alignment in the cache in the format a provider would write.

        ColabFold writes `.csv`; the local MMseqs2 search writes `.a3m`. The
        patcher has to find either, which is the whole of D-06.
        """
        body = "fake,msa\n" if fmt == "csv" else ">query\nMKV\n"
        for sequence in sequences:
            (self.msa_dir / f"{msa_key(sequence)}.{fmt}").write_text(body)

    def test_the_generator_records_every_protein_chain_including_the_ligand(self):
        """A protein ligand needs an MSA as much as a target does, and it has
        no entry in subdirectory_key.csv, which records one target per
        subdirectory."""
        with open(self.run_dir / "protein_chains.csv") as f:
            rows = list(csv.DictReader(f))

        recorded = {r["sequence"] for r in rows}
        self.assertEqual(recorded, {TARGET_A, TARGET_B, LIGAND_PROTEIN})
        self.assertEqual(self.stats["distinct_protein_sequences"], 3)
        for row in rows:
            self.assertEqual(row["msa_key"], msa_key(row["sequence"]))

    def test_each_protein_chain_is_patched_with_its_own_msa(self):
        self._write_fake_msas([TARGET_A, TARGET_B, LIGAND_PROTEIN])

        statuses = [patch_yaml_file(y, self.msa_dir, dry_run=False) for y in self._yamls()]
        self.assertEqual(set(statuses), {"patched"})

        protein_protein = [
            y for y in self._yamls()
            if len(protein_sequence_lines(y.read_text().splitlines(keepends=True))) == 2
        ]
        self.assertEqual(len(protein_protein), 1, "expected one protein-protein case")

        data = pyyaml.safe_load(protein_protein[0].read_text())
        proteins = [e["protein"] for e in data["sequences"] if "protein" in e]
        self.assertEqual(len(proteins), 2)
        for chain in proteins:
            # Each chain's msa must be the one for that chain's own sequence,
            # not the one for whichever protein happened to come first.
            self.assertEqual(
                Path(chain["msa"]).name, f"{msa_key(chain['sequence'])}.csv"
            )
        self.assertNotEqual(proteins[0]["msa"], proteins[1]["msa"])

    def test_an_a3m_cache_is_patched_just_like_a_csv_one(self):
        """D-06: the local MMseqs2 search writes .a3m, not .csv.

        Looking only for .csv made every case report `missing_msa`, which is a
        benign status, so the stage exited 0 and the entire run folded with no
        alignment at all -- the one provider that exists *for* large runs lost
        100% of every run, with every stage reporting green.
        """
        self._write_fake_msas([TARGET_A, TARGET_B, LIGAND_PROTEIN], fmt="a3m")

        statuses = [patch_yaml_file(y, self.msa_dir, dry_run=False) for y in self._yamls()]
        self.assertEqual(set(statuses), {"patched"})

        for y in self._yamls():
            data = pyyaml.safe_load(y.read_text())
            for entry in data["sequences"]:
                if "protein" not in entry:
                    continue
                chain = entry["protein"]
                self.assertEqual(
                    Path(chain["msa"]).name, f"{msa_key(chain['sequence'])}.a3m"
                )

    def test_a_cache_holding_both_formats_still_patches_each_chain_once(self):
        """A cache can hold both if a run changed provider; either is valid."""
        self._write_fake_msas([TARGET_A, TARGET_B, LIGAND_PROTEIN], fmt="csv")
        self._write_fake_msas([TARGET_A], fmt="a3m")

        statuses = [patch_yaml_file(y, self.msa_dir, dry_run=False) for y in self._yamls()]
        self.assertEqual(set(statuses), {"patched"})

        for y in self._yamls():
            text = y.read_text()
            self.assertEqual(
                text.count("msa:"),
                len(protein_sequence_lines(text.splitlines(keepends=True))),
                "each protein chain gets exactly one msa line",
            )

    def test_patching_is_idempotent(self):
        self._write_fake_msas([TARGET_A, TARGET_B, LIGAND_PROTEIN])
        for y in self._yamls():
            patch_yaml_file(y, self.msa_dir, dry_run=False)
        before = {y: y.read_text() for y in self._yamls()}

        statuses = [patch_yaml_file(y, self.msa_dir, dry_run=False) for y in self._yamls()]
        self.assertEqual(set(statuses), {"already_patched"})
        for y, text in before.items():
            self.assertEqual(y.read_text(), text)

    def test_a_case_is_left_whole_when_one_of_its_chains_has_no_msa(self):
        """Patching one chain and not the other leaves a file that looks done
        but still auto-generates an MSA for the chain that was skipped."""
        self._write_fake_msas([TARGET_A, TARGET_B])  # ligand protein missing

        results = {
            y.name: patch_yaml_file(y, self.msa_dir, dry_run=False) for y in self._yamls()
        }
        self.assertIn("missing_msa", results.values())
        self.assertIn("patched", results.values())

        for y in self._yamls():
            chains = protein_sequence_lines(y.read_text().splitlines(keepends=True))
            if len(chains) == 2:
                self.assertNotIn("msa:", y.read_text(),
                                 "a case missing one MSA must not be half-patched")

    def test_dna_and_rna_chains_are_never_given_an_msa(self):
        """They carry a `sequence:` too, but Boltz takes an MSA on proteins only."""
        from ln3d_pipeline.framework.yaml_builder import YAMLBuilder

        case = YAMLBuilder.build_complex(
            [YAMLBuilder.build_entity("protein", "A", sequence=TARGET_A, msa_path="/x.csv")],
            [YAMLBuilder.build_entity("dna", "B", sequence="GGTTGGTGTGGTTGG", msa_path="/y.csv")],
        )
        path = self.work / "dna_case.yaml"
        path.write_text(pyyaml.dump(case, sort_keys=False, default_flow_style=False))

        self.assertNotIn("msa", case["sequences"][1]["dna"])
        self.assertEqual(
            len(protein_sequence_lines(path.read_text().splitlines(keepends=True))), 1
        )


if __name__ == "__main__":
    unittest.main()
