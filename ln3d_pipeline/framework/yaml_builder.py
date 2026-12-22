"""
YAML structure builder for Boltz-2 input files.

Builds the `sequences:` and `properties:` sections of a Boltz-2 case. A case
is one *target* -- one or more chains -- plus one *ligand*, which may itself
be a small molecule, a protein, a nucleic acid or an antibody.

The entity vocabulary is Boltz's, not this pipeline's: Boltz accepts exactly
`protein`, `dna`, `rna` and `ligand` (boltz/data/parse/schema.py), where
`ligand` means a small molecule given as SMILES or as a CCD code. A protein
drug is therefore a `protein` entity that happens to be the binder, which is
why affinity cannot be requested for it -- see build_properties.
"""

import re
import string
from typing import Any, Dict, List, Optional, Sequence

#: Chain identifiers are allocated from this alphabet in order, so a plain
#: one-protein/one-ligand case is still chain A and chain B exactly as before.
CHAIN_ID_ALPHABET = string.ascii_uppercase

#: The Boltz entity key each ligand type is represented by. An antibody is a
#: protein as far as Boltz is concerned; the distinction matters to this
#: pipeline's routing, not to the YAML.
ENTITY_KEY_BY_LIGAND_TYPE = {
    "small_molecule": "ligand",
    "protein": "protein",
    "antibody": "protein",
    "dna": "dna",
    "rna": "rna",
}

def entity_key_for_ligand_type(value: str) -> Optional[str]:
    """The Boltz entity key for a ligand type, matching the name loosely.

    `small_molecule`, `Small Molecule` and `SMALL-MOLECULE` are one type, for
    the same reason the input headings fold: a curator should not have to
    guess the spelling. Returns None for a name that is not a ligand type.
    """
    folded = re.sub(r"[^a-z0-9]", "", str(value).lower())
    for name, entity_key in ENTITY_KEY_BY_LIGAND_TYPE.items():
        if re.sub(r"[^a-z0-9]", "", name) == folded:
            return entity_key
    return None


#: Entity keys whose entries carry a `sequence:` rather than smiles/ccd.
POLYMER_ENTITY_KEYS = ("protein", "dna", "rna")

#: Boltz supports an MSA on protein entities only.
MSA_ENTITY_KEYS = ("protein",)

#: The longest CCD code Boltz's component cache holds. Three characters was
#: the PDB's rule for decades; five-character codes (`A1AAZ`) arrived when
#: three ran out, and the cache carries both.
MAX_CCD_CODE_LENGTH = 5


def normalise_modifications(modifications, sequence_length: int):
    """Validate modified residues and put them in Boltz's own shape.

    Accepts `{"position": 3, "ccd": "OMU"}` mappings or `(3, "OMU")` pairs and
    returns the mappings Boltz reads, sorted by position so that the same
    input always writes the same file.

    A modification swaps one residue of a polymer for a named CCD component:
    `boltz/data/parse/schema.py` does `seq[position - 1] = ccd` inside a
    branch guarded by `{"protein", "dna", "rna"}`. That is how an
    oligonucleotide drug's real chemistry -- 2'-O-methyl, LNA, a
    phosphorothioate linkage -- reaches the model at all, instead of being
    folded as though it were unmodified RNA.

    Every rule below exists because Boltz would otherwise accept the input
    and quietly model something else:

    * a **position outside the sequence** raises IndexError deep inside the
      parser for a negative index, or silently modifies the wrong residue;
    * **two modifications on one position** are not both applied -- the
      second assignment overwrites the first, so one of them vanishes with
      no message. That is a differently-modified drug, not a smaller one;
    * a **modification on a `ligand`** is meaningless: the field is read
      only for polymers, so Boltz ignores it entirely.

    What this deliberately does **not** check is whether the code names a
    component that exists, or one whose base matches the residue it
    replaces. Both need Boltz's component cache, which is not present on
    every machine that generates inputs -- a laptop preparing a run has no
    GPU and no cache. `ln3d_pipeline.check` makes that check where the cache
    is available, which is early enough to matter and optional enough to
    skip.
    """
    cleaned = []
    seen = {}
    for item in modifications:
        if isinstance(item, dict):
            try:
                position, code = item["position"], item["ccd"]
            except KeyError as exc:
                raise ValueError(
                    f"a modification needs 'position' and 'ccd'; {item!r} has no {exc}"
                ) from None
        else:
            try:
                position, code = item
            except (TypeError, ValueError):
                raise ValueError(
                    f"cannot read {item!r} as a modification; expected "
                    f"{{'position': int, 'ccd': str}} or (position, ccd)"
                ) from None

        try:
            position = int(position)
        except (TypeError, ValueError):
            raise ValueError(f"modification position {position!r} is not a number") from None

        code = str(code or "").strip().upper()
        if not code or not code.isalnum() or len(code) > MAX_CCD_CODE_LENGTH:
            raise ValueError(
                f"{code!r} is not a CCD code: expected 1-{MAX_CCD_CODE_LENGTH} "
                f"letters or digits, as in OMU or A1AAZ"
            )
        # 1-based, and Boltz subtracts one -- so 0 would reach seq[-1] and
        # modify the LAST residue instead of failing.
        if position < 1 or position > sequence_length:
            raise ValueError(
                f"modification at position {position} ({code}) falls outside a "
                f"sequence of {sequence_length} residues; positions count from 1"
            )
        if position in seen and seen[position] != code:
            raise ValueError(
                f"position {position} is modified twice, as {seen[position]} and "
                f"{code}; Boltz would apply only the second"
            )
        seen[position] = code
        cleaned.append({"position": position, "ccd": code})

    unique = {entry["position"]: entry for entry in cleaned}
    return [unique[position] for position in sorted(unique)]


class YAMLBuilder:
    """
    Builds YAML structures for Boltz-2 calculations.
    """

    @staticmethod
    def chain_ids(count: int, start: int = 0) -> List[str]:
        """`count` chain identifiers, beginning at offset `start`."""
        if start + count > len(CHAIN_ID_ALPHABET):
            raise ValueError(
                f"A case may have at most {len(CHAIN_ID_ALPHABET)} chains; "
                f"asked for {start + count}."
            )
        return list(CHAIN_ID_ALPHABET[start:start + count])

    @staticmethod
    def build_protein_entry(sequence: str, chain_id: str = "A",
                            msa_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Build protein sequence entry for YAML.

        Args:
            sequence: Protein sequence
            chain_id: Chain identifier (default: "A")
            msa_path: Optional path to MSA file

        Returns:
            Dictionary representing protein entry
        """
        entry = {"id": chain_id, "sequence": sequence}
        if msa_path:
            entry["msa"] = msa_path
        return entry

    @staticmethod
    def build_ligand_entry(smiles: str, chain_id: str = "B") -> Dict[str, Any]:
        """
        Build ligand SMILES entry for YAML.

        Args:
            smiles: SMILES string for ligand
            chain_id: Chain identifier (default: "B")

        Returns:
            Dictionary representing ligand entry
        """
        return {"id": chain_id, "smiles": smiles}

    @staticmethod
    def build_entity(
        entity_key: str,
        chain_id: str,
        *,
        sequence: Optional[str] = None,
        smiles: Optional[str] = None,
        ccd: Optional[str] = None,
        msa_path: Optional[str] = None,
        modifications: Optional[Sequence] = None,
    ) -> Dict[str, Any]:
        """
        Build one `sequences:` entry, e.g. {"protein": {...}} or
        {"ligand": {"id": "B", "ccd": "HEM"}}.

        Exactly one representation must be given, and it must suit the entity:
        a polymer takes `sequence`, a `ligand` takes `smiles` or `ccd` (Boltz
        rejects an entry carrying both).

        `modifications` names residues to replace with CCD components -- see
        `normalise_modifications`. Polymers only, because that is the only
        place Boltz reads them.
        """
        if entity_key not in POLYMER_ENTITY_KEYS + ("ligand",):
            raise ValueError(
                f"Unknown entity type {entity_key!r}; Boltz accepts "
                f"{', '.join(POLYMER_ENTITY_KEYS + ('ligand',))}."
            )

        if entity_key in POLYMER_ENTITY_KEYS:
            if not sequence:
                raise ValueError(f"A {entity_key} entity needs a sequence.")
            entry: Dict[str, Any] = {"id": chain_id, "sequence": sequence}
            if msa_path and entity_key in MSA_ENTITY_KEYS:
                entry["msa"] = msa_path
            if modifications:
                entry["modifications"] = normalise_modifications(
                    modifications, len(sequence))
        else:
            if modifications:
                raise ValueError(
                    f"a {entity_key} entity cannot carry modifications: Boltz reads "
                    f"them for polymers only, so these would be silently ignored."
                )
            if bool(smiles) == bool(ccd):
                raise ValueError(
                    "A ligand entity needs exactly one of smiles or ccd; "
                    f"got smiles={smiles!r}, ccd={ccd!r}."
                )
            entry = {"id": chain_id}
            if smiles:
                entry["smiles"] = smiles
            else:
                entry["ccd"] = ccd

        return {entity_key: entry}

    @staticmethod
    def build_sequences(protein_entry: Dict[str, Any],
                        ligand_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Build sequences section of YAML.

        Args:
            protein_entry: Protein dictionary
            ligand_entry: Ligand dictionary

        Returns:
            List of sequence dictionaries
        """
        return [
            {"protein": protein_entry},
            {"ligand": ligand_entry}
        ]

    @staticmethod
    def build_properties(affinity_binder: str = "B") -> List[Dict[str, Any]]:
        """
        Build properties section of YAML (affinity).

        Args:
            affinity_binder: Chain ID for binding partner

        Returns:
            List of property dictionaries
        """
        return [{"affinity": {"binder": affinity_binder}}]

    @staticmethod
    def supports_affinity(entity: Dict[str, Any]) -> bool:
        """
        Whether an affinity property may name this entity as its binder.

        Boltz only predicts affinity for `ligand` chains and raises
        "Chain X is not a ligand! Affinity is currently only supported for
        ligands." for anything else, so a protein-protein or protein-nucleic
        acid case must not carry a properties block at all.
        """
        return next(iter(entity)) == "ligand"

    @staticmethod
    def build_complex(
        target_entities: Sequence[Dict[str, Any]],
        ligand_entities: Sequence[Dict[str, Any]],
        include_affinity: bool = True,
    ) -> Dict[str, Any]:
        """
        Assemble a complete case from entities already built by build_entity.

        Both sides may be several chains: a target may be a dimer, and a
        ligand may be an antibody's heavy and light chains.

        The affinity block is written only when it is both requested and
        meaningful. Boltz accepts exactly one affinity binder and it must be a
        `ligand` chain, so a protein-protein case, a nucleic-acid case, and a
        multi-chain ligand each get no properties block at all rather than one
        Boltz would reject.
        """
        if isinstance(ligand_entities, dict):  # one entity, passed bare
            ligand_entities = [ligand_entities]
        ligand_entities = list(ligand_entities)
        if not ligand_entities and not target_entities:
            raise ValueError("A case needs at least one entity.")
        # A ligand-free case is valid and deliberate: folding an *unbound*
        # partner is how HADDOCK3 gets the coordinates it docks, and an
        # antibody Fv on its own is exactly that. It carries no affinity
        # block, which build_properties below already handles, because
        # there is no binder.

        yaml_data: Dict[str, Any] = {
            "sequences": list(target_entities) + ligand_entities
        }

        binder = YAMLBuilder.affinity_binder(ligand_entities)
        if include_affinity and binder is not None:
            yaml_data["properties"] = YAMLBuilder.build_properties(binder)

        return yaml_data

    @staticmethod
    def affinity_binder(ligand_entities: Sequence[Dict[str, Any]]) -> Optional[str]:
        """The chain id Boltz would accept as the affinity binder, or None."""
        if len(ligand_entities) != 1:
            return None
        entity = ligand_entities[0]
        if not YAMLBuilder.supports_affinity(entity):
            return None
        return entity[next(iter(entity))]["id"]

    @staticmethod
    def build_yaml_structure(
        protein_sequence: str,
        ligand_smiles: str,
        protein_chain_id: str = "A",
        ligand_chain_id: str = "B",
        msa_path: Optional[str] = None,
        include_affinity: bool = True
    ) -> Dict[str, Any]:
        """
        Build a one-protein, one-SMILES-ligand case.

        Kept as the original two-argument signature because other users of
        this framework call it directly. It is now a thin wrapper over
        build_complex, and produces byte-identical YAML to before.

        Args:
            protein_sequence: Protein amino acid sequence
            ligand_smiles: Ligand SMILES string
            protein_chain_id: Protein chain identifier
            ligand_chain_id: Ligand chain identifier
            msa_path: Optional path to MSA file
            include_affinity: Whether to include affinity properties

        Returns:
            Complete YAML structure dictionary
        """
        target = YAMLBuilder.build_entity(
            "protein", protein_chain_id, sequence=protein_sequence, msa_path=msa_path
        )
        ligand = YAMLBuilder.build_entity("ligand", ligand_chain_id, smiles=ligand_smiles)
        return YAMLBuilder.build_complex([target], [ligand], include_affinity=include_affinity)
