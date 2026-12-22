"""
Main YAML generator for Boltz-2 input files.
Orchestrates the generation of YAML files from protein-ligand pair CSV files.
"""

import os
import pandas as pd
import yaml
from typing import Callable, List, Dict, Any, Optional

from .config import BoltzConfig
from .data_processor import DataProcessor
from .yaml_builder import YAMLBuilder, entity_key_for_ligand_type
from .msa_handler import MSAHandler, msa_key, precomputed_msa_path


#: Internal column added to the working frame to carry each row's backend.
#: Underscore-prefixed so it cannot collide with a heading from a source
#: database, whose extras are normalised to spaces rather than underscores.
BACKEND_COLUMN = "_backend"

#: Each row's position in the canonical input.csv, carried through grouping
#: so the case manifest can name it. get_grouped_data resets the index, so
#: without an explicit column the original position is gone by the time a
#: case is written -- and `(Ligand ID, Target ID)` is not a safe substitute,
#: because an input may legitimately repeat a pair.
ROW_INDEX_COLUMN = "_row_index"


class BoltzYAMLGenerator:
    """
    Generates Boltz-2 input YAML files from protein-ligand pair CSV data.
    
    Supports chunking (pilot files with MSA generation), output organization,
    and flexible configuration.
    """
    
    def __init__(self, config: BoltzConfig):
        """
        Initialize YAML generator.
        
        Args:
            config: BoltzConfig instance with generation parameters
        """
        self.config = config
        self.data_processor = None
        self.generated_files: List[str] = []
        self.subdirectory_key: List[Dict[str, Any]] = []
        #: One entry per case: which batch it belongs to, what it is called,
        #: and which input row it came from. See
        #: BoltzConfig.get_case_manifest_path for why a name cannot be
        #: re-derived later.
        self.case_manifest: List[Dict[str, Any]] = []
        #: {protein sequence: how many chains were written with it}. Every
        #: protein chain needs an MSA, wherever in the case it sits, so this
        #: is what the MSA precompute pass works from.
        self.protein_chains: Dict[str, int] = {}
        
        # Validate MSA template if provided
        if config.msa_template and not MSAHandler.validate_template(config.msa_template):
            raise ValueError(
                f"MSA template must contain '{{pilot_head}}' placeholder: "
                f"{config.msa_template}"
            )
    
    def load_data(self) -> 'BoltzYAMLGenerator':
        """
        Load protein-ligand pair data from CSV.
        
        Returns:
            Self for method chaining
        """
        # A SMILES is no longer required: a ligand may equally be a CCD code
        # or a sequence, depending on its type. Which representation a given
        # row needs is a per-row rule, enforced upstream in Stage A's
        # filtering so that a row lacking one is reported rather than dropped.
        required_columns = [
            self.config.protein_id_column,
            self.config.protein_seq_column,
            self.config.ligand_id_column,
        ]
        
        self.data_processor = DataProcessor(
            self.config.input_csv,
            required_columns
        )

        # Stamped here, immediately after the read and *before* filter_data,
        # which drops rows and calls reset_index(drop=True). This is the only
        # moment the frame corresponds one-to-one with input.csv, which is
        # what the case manifest's row_index has to mean: input.csv is the
        # run's immutable record of what was read, so a farm job can open it
        # and take row N without re-running filtering.
        self.data_processor.df[ROW_INDEX_COLUMN] = range(len(self.data_processor.df))

        if self.config.verbose:
            print(f"Loaded {len(self.data_processor)} protein-ligand pairs from CSV")
        
        return self
    
    def filter_data(self, column_filters: Optional[dict] = None) -> 'BoltzYAMLGenerator':
        """
        Filter loaded data.
        
        Args:
            column_filters: Dict mapping column names to values
            
        Returns:
            Self for method chaining
        """
        # `is None`, not truthiness. DataProcessor defines __len__, so an
        # empty frame is falsy and would be reported as "load_data() was
        # never called" -- untrue, and pointing at the wrong half of the
        # pipeline. See generate() for the real-world case.
        if self.data_processor is None:
            raise RuntimeError("Must call load_data() first")
        
        if column_filters:
            self.data_processor.filter_rows(column_filters)
        
        # Always remove invalid rows
        # Per-row requirements, not the table's. A row with no ligand is
        # valid -- it folds one partner alone -- while a table with no
        # Ligand ID column at all is still rejected when it is opened.
        from ln3d_pipeline.schema import ROW_REQUIRED_COLUMNS
        self.data_processor.remove_invalid_rows(ROW_REQUIRED_COLUMNS)
        
        if self.config.verbose:
            print(f"After filtering: {len(self.data_processor)} rows remain")
        
        return self
    
    @staticmethod
    def _cell(row: Any, column: str) -> str:
        """One cell as stripped text, with every flavour of empty as "".

        pandas hands back the float NaN for an empty cell unless it is told
        not to, and `str(nan)` is the string "nan", which would otherwise read
        as a ligand type named "nan". Callers should not have to know that.
        """
        value = row.get(column, "")
        if value is None or (isinstance(value, float) and value != value):
            return ""
        return str(value).strip()

    def _chains(self, cell: Any) -> List[str]:
        """Split one sequence cell into its chains.

        A single sequence is the normal case; the separator is there for a
        ligand or target that is genuinely several chains, such as an
        antibody's heavy and light chains.
        """
        if cell is None or (isinstance(cell, float) and cell != cell):
            cell = ""
        text = str(cell)
        separator = self.config.chain_separator
        parts = text.split(separator) if separator else [text]
        return [part.strip() for part in parts if part.strip()]

    def _modifications(self, row: Any, column: str, n_chains: int) -> List[List]:
        """One list of modified residues per chain, for `column`.

        Padded to the chain count so a cell naming only the first chain's
        modifications -- every single-chain case -- needs no special handling
        downstream. More groups than chains is an error rather than a silent
        truncation: it means the curator and the sequence column disagree
        about how many chains this molecule has, and guessing which is right
        would model the wrong molecule.
        """
        from ln3d_pipeline.schema import modifications_by_chain

        groups = modifications_by_chain(
            self._cell(row, column), self.config.chain_separator)
        if len(groups) > n_chains:
            raise ValueError(
                f"{column} describes {len(groups)} chains but the sequence has "
                f"{n_chains}; separate a chain's modifications with "
                f"{self.config.chain_separator!r}, as the sequence does"
            )
        return groups + [[] for _ in range(n_chains - len(groups))]

    def _build_case(
        self, row: Any, msa_lookup: Callable[[str], Optional[str]]
    ) -> Dict[str, Any]:
        """Turn one input row into a complete Boltz-2 case.

        Chain identifiers are allocated in order across the whole case --
        target chains first, then the ligand's -- so a plain
        one-protein/one-ligand row is still chains A and B.
        """
        target_sequences = self._chains(row[self.config.protein_seq_column])
        if not target_sequences:
            raise ValueError(f"no {self.config.protein_seq_column} in row")

        from ln3d_pipeline.schema import (
            LIGAND_MODIFICATIONS_COLUMN, TARGET_MODIFICATIONS_COLUMN,
        )

        target_ids = YAMLBuilder.chain_ids(len(target_sequences))
        target_mods = self._modifications(
            row, TARGET_MODIFICATIONS_COLUMN, len(target_sequences))
        targets = [
            YAMLBuilder.build_entity(
                "protein", chain_id, sequence=sequence,
                msa_path=self._note_protein_chain(sequence, msa_lookup),
                modifications=modifications,
            )
            for chain_id, sequence, modifications
            in zip(target_ids, target_sequences, target_mods)
        ]

        declared = self._cell(row, self.config.ligand_type_column)

        # A row that names no ligand and describes none has no ligand: fold
        # the target alone. Checked before the back-compat rule below,
        # because that rule would otherwise read an apo row as a
        # small-molecule row with its SMILES missing.
        #
        # The test is deliberately "nothing at all", matching filtering's:
        # a row carrying a Ligand ID but no description is a mistake and was
        # already dropped, so anything reaching here with a blank type and a
        # blank id genuinely has no ligand.
        from ln3d_pipeline.schema import (
            LIGAND_CCD_COLUMN, LIGAND_ID_COLUMN, LIGAND_INCHI_COLUMN,
            LIGAND_SEQUENCE_COLUMN, LIGAND_SMILES_COLUMN,
        )
        if not declared and not self._cell(row, LIGAND_ID_COLUMN) and not any(
            self._cell(row, column) for column in (
                LIGAND_SMILES_COLUMN, LIGAND_CCD_COLUMN,
                LIGAND_INCHI_COLUMN, LIGAND_SEQUENCE_COLUMN,
            )
        ):
            return YAMLBuilder.build_complex(targets, [], include_affinity=False)

        # A blank type means small molecule: that is what every row was before
        # the column existed, so an older input file keeps its old meaning.
        entity_key = entity_key_for_ligand_type(declared or "small_molecule")
        if entity_key is None:
            raise ValueError(f"unknown {self.config.ligand_type_column}: {declared!r}")

        start = len(targets)
        if entity_key == "ligand":
            smiles = self._cell(row, self.config.ligand_smiles_column)
            ccd = self._cell(row, self.config.ligand_ccd_column)
            if not smiles and not ccd:
                raise ValueError(
                    f"small-molecule row has neither {self.config.ligand_smiles_column} "
                    f"nor {self.config.ligand_ccd_column}"
                )
            chain_id = YAMLBuilder.chain_ids(1, start=start)[0]
            # A row carrying both is taken at its SMILES: it is the more
            # specific of the two, and Boltz rejects an entry with both.
            # Passed rather than dropped so that modifications on a
            # small-molecule row are refused: Boltz reads the field for
            # polymers only, so ignoring them here would model the drug
            # unmodified without saying so.
            ligands = [
                YAMLBuilder.build_entity(
                    "ligand", chain_id,
                    smiles=smiles or None,
                    ccd=None if smiles else ccd,
                    modifications=self._modifications(
                        row, LIGAND_MODIFICATIONS_COLUMN, 1)[0],
                )
            ]
        else:
            sequences = self._chains(row.get(self.config.ligand_sequence_column, ""))
            if not sequences:
                raise ValueError(
                    f"{declared or entity_key} ligand has no "
                    f"{self.config.ligand_sequence_column}"
                )
            chain_ids = YAMLBuilder.chain_ids(len(sequences), start=start)
            ligand_mods = self._modifications(
                row, LIGAND_MODIFICATIONS_COLUMN, len(sequences))
            ligands = [
                YAMLBuilder.build_entity(
                    entity_key, chain_id, sequence=sequence,
                    # A protein ligand needs its own MSA just as the target
                    # does; dna/rna entities take none, and build_entity drops
                    # the argument for them.
                    msa_path=(
                        self._note_protein_chain(sequence, msa_lookup)
                        if entity_key == "protein" else None
                    ),
                    modifications=modifications,
                )
                for chain_id, sequence, modifications
                in zip(chain_ids, sequences, ligand_mods)
            ]

        return YAMLBuilder.build_complex(
            targets, ligands, include_affinity=self.config.enable_affinity
        )

    def _note_protein_chain(
        self, sequence: str, msa_lookup: Callable[[str], Optional[str]]
    ) -> Optional[str]:
        """Record that a protein chain with this sequence was written, and
        return the MSA path it should reference."""
        self.protein_chains[sequence] = self.protein_chains.get(sequence, 0) + 1
        return msa_lookup(sequence)

    def _write_protein_chains(self) -> str:
        """Write the manifest the MSA precompute pass reads."""
        path = self.config.get_protein_chains_file_path()
        rows = [
            {"msa_key": msa_key(sequence), "n_chains": count, "sequence": sequence}
            for sequence, count in sorted(
                self.protein_chains.items(), key=lambda kv: -kv[1]
            )
        ]
        pd.DataFrame(rows, columns=["msa_key", "n_chains", "sequence"]).to_csv(
            path, index=False
        )
        return path

    def _assign_backends(self) -> None:
        """Label every row with the backend that will run it.

        Done once, up front, so an unroutable row is a clear error before any
        YAML is written rather than a confusing failure inside a farm hours
        later.

        Keyed on `(ligand type, requested backend)` rather than ligand type
        alone. Since AlphaFold2 joined the registry a ligand type no longer
        determines a backend on its own -- a protein complex can go to
        Boltz-2 or to AlphaFold2 -- so a row's `Prediction Backend` is part
        of its route. Rows that name nothing keep the behaviour they have
        always had.
        """
        from ln3d_pipeline.connectors import resolve_backend
        from ln3d_pipeline.schema import (
            LIGAND_SEQUENCE_COLUMN,
            LIGAND_TYPE_COLUMN,
            EPITOPE_COLUMN,
            PREDICTION_BACKEND_COLUMN,
            antibody_format,
            epitope_known,
        )

        frame = self.data_processor.df
        types = frame[self.config.ligand_type_column].fillna("").astype(str)
        if PREDICTION_BACKEND_COLUMN in frame.columns:
            requested = frame[PREDICTION_BACKEND_COLUMN].fillna("").astype(str).str.strip()
        else:
            requested = types.map(lambda _: "")

        # Antibodies are the one type a ligand type does not settle, and two
        # things decide them: what the antibody is, and what the row knows
        # about the interface. Both are derived here rather than declared --
        # the format from the chain count (schema.antibody_format), and the
        # epitope from the input column. An antibody row with no epitope goes
        # to Boltz-2, because HADDOCK3 without one scores 0.075 top-1 against
        # roughly 0.38 for co-folding. See connectors.ANTIBODY_ROUTES.
        if self.config.ligand_sequence_column in frame.columns:
            sequences = frame[self.config.ligand_sequence_column].fillna("").astype(str)
        else:
            sequences = types.map(lambda _: "")
        formats = [
            antibody_format({LIGAND_TYPE_COLUMN: kind, LIGAND_SEQUENCE_COLUMN: sequence})
            for kind, sequence in zip(types, sequences)
        ]

        if EPITOPE_COLUMN in frame.columns:
            epitopes = [
                epitope_known({EPITOPE_COLUMN: cell})
                for cell in frame[EPITOPE_COLUMN].fillna("").astype(str)
            ]
        else:
            epitopes = [False] * len(frame)

        keys = list(zip(types, requested, formats, epitopes))
        routes = {}
        refusals = {}
        for key in set(keys):
            predictor, reason = resolve_backend(key[0], key[1], key[2], key[3])
            if predictor is None:
                refusals[key] = reason
            else:
                routes[key] = predictor.name

        if refusals:
            detail = "; ".join(
                f"ligand type {t!r} with backend {b!r}: {why}" if b
                else f"ligand type {t!r}: {why}"
                for (t, b, _, _), why in sorted(refusals.items())
            )
            raise ValueError(
                f"no backend will run some rows -- {detail}. Registered backends "
                f"and what they take are listed by `ln3dp-doctor`."
            )

        frame[BACKEND_COLUMN] = [routes[key] for key in keys]

    def generate(self) -> Dict[str, Any]:
        """
        Generate YAML files from protein-ligand pairs.
        
        Returns:
            Statistics dictionary with generation results
        """
        # `is None`, not truthiness: DataProcessor defines __len__, so an
        # empty frame is falsy. A run whose every row was filtered out then
        # reported "Must call load_data() first", which is both untrue and
        # points at the wrong half of the pipeline. Seen for real on
        # 2026-12-09: a 40-row input whose pairs were all already settled in
        # the ledger failed Stage A with that message and no mention of the
        # ledger, while filtered_out.csv sat beside it holding the answer.
        if self.data_processor is None:
            raise RuntimeError("Must call load_data() first")

        if len(self.data_processor) == 0:
            raise RuntimeError(
                "No rows left to generate after filtering: every input row was "
                "dropped. filtered_out.csv in the run directory gives the reason "
                "against each one. A common cause is that the pairs were all "
                "settled by a previous run, which the run ledger records; "
                "`ln3dp-check --ignore-ledger` shows what would run if the "
                "ledger were disregarded."
            )
        
        # Ensure output directories exist
        yaml_output_dir = self.config.get_full_yaml_output_path()
        os.makedirs(yaml_output_dir, exist_ok=True)
        
        df = self.data_processor.get_data()
        global_file_count = 0
        folder_counter = 0
        padding_width = len(str(len(df)))
        sequences_with_msa = set()
        sequences_without_msa = set()

        if self.config.verbose:
            print(f"Generating Boltz YAML files...")

        # Group by backend AND target, not target alone. A subdirectory is
        # submitted to one backend, so mixing an antibody (HADDOCK3) with a
        # small molecule (Boltz-2) for the same target would make the chunk
        # unsubmittable. Grouping by target alone did exactly that until
        # antibodies gained their own route.
        self._assign_backends()
        for (backend, target_id), group in self.data_processor.get_grouped_data(
            [BACKEND_COLUMN, self.config.protein_id_column]
        ):
            if global_file_count >= self.config.cap:
                break

            num_ligands = len(group)
            
            # Process ligands in chunks
            for chunk_start in range(0, num_ligands, self.config.chunk_size):
                if global_file_count >= self.config.cap:
                    break
                
                # Create subdirectory
                folder_name = str(folder_counter).zfill(padding_width)
                current_save_dir = os.path.join(yaml_output_dir, folder_name)
                if self.config.write_yaml_files:
                    os.makedirs(current_save_dir, exist_ok=True)
                
                # Record subdirectory mapping. `backend` is what lets
                # prepare_farm build one farm per backend rather than one
                # farm for everything.
                self.subdirectory_key.append({
                    'subdir_code': folder_name,
                    'target_id': target_id,
                    'backend': backend,
                })
                
                chunk_end = min(chunk_start + self.config.chunk_size, num_ligands)
                chunk_slice = group.iloc[chunk_start:chunk_end]
                
                is_first_in_chunk = True
                pilot_head = ""
                
                # Generate YAML for each protein-ligand pair
                for _, row in chunk_slice.iterrows():
                    if global_file_count >= self.config.cap:
                        break
                    
                    # Extract data from row
                    protein_seq = row[self.config.protein_seq_column]
                    ligand_id = row[self.config.ligand_id_column]
                    
                    # Construct filename
                    file_id = str(global_file_count).zfill(padding_width)
                    suffix = self.config.pilot_suffix if is_first_in_chunk else self.config.regular_suffix
                    filename = f"{file_id}_{ligand_id}_{target_id}{suffix}"

                    # Recorded here, where the name is decided, rather than
                    # recovered later by listing the directory: a run that
                    # materialises its YAMLs per batch has no directory to
                    # list, and the name depends on global_file_count, which
                    # only this loop knows.
                    self.case_manifest.append({
                        'subdir_code': folder_name,
                        'case_stem': os.path.splitext(filename)[0],
                        'row_index': int(row[ROW_INDEX_COLUMN]),
                        'is_pilot': int(bool(is_first_in_chunk)),
                    })

                    if is_first_in_chunk:
                        pilot_head = os.path.splitext(filename)[0]
                    
                    # Resolve an MSA per protein chain. A precomputed MSA is
                    # keyed by sequence, so it covers every chain carrying that
                    # sequence -- target or protein ligand -- pilot file
                    # included. With no precomputed cache the legacy
                    # pilot-generates/regular-references scheme still applies,
                    # and only to the target.
                    def msa_lookup(
                        sequence: str,
                        _target: str = protein_seq,
                        _pilot_head: str = pilot_head,
                        _is_pilot: bool = is_first_in_chunk,
                    ) -> Optional[str]:
                        if not self.config.enable_msa:
                            return None
                        if self.config.precomputed_msa_dir:
                            candidate = precomputed_msa_path(
                                self.config.precomputed_msa_dir, sequence
                            )
                            if os.path.isfile(candidate):
                                sequences_with_msa.add(sequence)
                                return candidate
                            sequences_without_msa.add(sequence)
                            return None
                        if sequence == _target:
                            return MSAHandler.get_msa_path(
                                self.config.msa_template, _pilot_head,
                                is_pilot=_is_pilot,
                            )
                        return None

                    # Built even when it is not written: this is what proves
                    # the row can produce a valid case, and finding out
                    # otherwise hours later inside a farm job is exactly what
                    # Stage A exists to prevent. _note_protein_chain also
                    # runs here, which is how protein_chains.csv -- and so
                    # the whole MSA precompute pass -- stays correct for a
                    # run that writes no YAML at all.
                    yaml_data = self._build_case(row, msa_lookup)

                    file_path = os.path.join(current_save_dir, filename)
                    if self.config.write_yaml_files:
                        with open(file_path, 'w') as f:
                            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

                    self.generated_files.append(file_path)
                    
                    is_first_in_chunk = False
                    global_file_count += 1
                    
                    if self.config.verbose and global_file_count % self.config.progress_interval == 0:
                        print(f"Progress: {global_file_count} files generated.")
                
                folder_counter += 1
        
        # Save subdirectory key
        key_df = pd.DataFrame(self.subdirectory_key)
        key_path = self.config.get_key_file_path()
        key_df.to_csv(key_path, index=False)

        manifest_path = self.config.get_case_manifest_path()
        pd.DataFrame(
            self.case_manifest,
            columns=['subdir_code', 'case_stem', 'row_index', 'is_pilot'],
        ).to_csv(manifest_path, index=False)

        stats = {
            'total_files': global_file_count,
            'total_folders': folder_counter,
            'output_dir': yaml_output_dir,
            'key_file': key_path,
        }
        stats['protein_chains_file'] = self._write_protein_chains()
        stats['distinct_protein_sequences'] = len(self.protein_chains)
        if self.config.precomputed_msa_dir:
            stats['proteins_with_precomputed_msa'] = len(sequences_with_msa)
            stats['proteins_without_precomputed_msa'] = len(
                sequences_without_msa - sequences_with_msa
            )

        if self.config.verbose:
            print(f"\nSuccess: {global_file_count} YAMLs written across {folder_counter} folders.")
            if self.config.precomputed_msa_dir:
                print(
                    f"Precomputed MSAs: {stats['proteins_with_precomputed_msa']} sequences covered, "
                    f"{stats['proteins_without_precomputed_msa']} not yet computed "
                    f"(run precompute_msas.py + patch_msa_references.py for those)."
                )
            print(f"Key file: {key_path}")
        
        return stats
    
    def get_generated_files(self) -> List[str]:
        """Get list of generated file paths."""
        return self.generated_files.copy()
    
    def get_subdirectory_key(self) -> pd.DataFrame:
        """Get subdirectory key as DataFrame."""
        return pd.DataFrame(self.subdirectory_key)
