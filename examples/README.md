# Example databases

`mini_databases/` holds the same twelve ligand–target pairs written four
ways — `example_database.csv`, `.tsv`, `.json` and `.xml`. They are there to
be read, copied as a starting point for your own database, and used to check
that a change to the parser has not altered what the pipeline sees: all four
files must produce byte-identical results.

```sh
bin/submit_pipeline.sh examples/mini_databases/example_database.xml --label my-first-run
```

## Columns

Headings are matched **ignoring case, spaces, underscores and hyphens**, so
`Ligand ID`, `ligand_id` and `LIGAND-ID` are the same column. That is what
lets XML and JSON use keys that cannot contain a space. Columns the pipeline
does not recognise are carried through untouched into the results, so your
database's own annotations survive the trip.

### Required

| Column | Meaning |
|---|---|
| `Ligand ID` | Identifier for the ligand, unique within your database |
| `Target ID` | Identifier for the target |
| `Target Sequence` | The target's sequence, one letter per residue |

Plus **one representation of the ligand**, which depends on its type:

| `Ligand Type` | Give at least one of |
|---|---|
| `small_molecule` | `Ligand SMILES`, `Ligand CCD`, `Ligand InChI` |
| `protein`, `antibody`, `dna`, `rna` | `Ligand Sequence` |

`Ligand ID` and `Target ID` may contain only letters, digits, `.` and `-`.
Underscores are reserved: every case is written to disk as
`<n>_<ligand>_<target>.yaml`, and an underscore inside an identifier would
make that filename impossible to read back.

### Optional

| Column | Meaning |
|---|---|
| `Ligand Type` | One of the five above. Inferred when omitted — see below |
| `Ligand Name` | Human-readable label, carried into the results |
| `Ligand InChI`, `Ligand InChIKey` | Validation and cross-referencing |
| `Ligand Molecular Weight`, `Ligand Molecular Formula` | Validation |

### How `Ligand Type` is inferred

If you leave the column out, the type is read from whichever representation
the row carries: a SMILES, InChI or CCD code means `small_molecule`, and a
sequence means a macromolecule, with DNA and RNA told apart from protein by
their alphabet. An explicit value always wins.

**Antibodies must be declared.** An antibody and an ordinary protein drug
are indistinguishable by inspection, and they route to different tools, so
inference will call an undeclared antibody a `protein`.

## Other formats

`.xlsx` and `.xlsm` are read with the same rules. A **SQL database** should be
exported to one of these formats first; `sql/extract_drugbank.sql` is a
template showing the shape of query that produces the canonical headings.

## What these twelve rows exercise

| Rows | Category | Ligand given as |
|---|---|---|
| 5 | Small molecules | `Ligand SMILES` |
| 2 | PDB chemical components | `Ligand CCD` |
| 2 | Protein–protein | `Ligand Sequence` |
| 1 | Antibody (single-domain) | `Ligand Sequence`, `Ligand Type: antibody` |
| 1 | Protein–DNA | `Ligand Sequence`, `Ligand Type: dna` |
| 1 | Protein–RNA | `Ligand Sequence`, `Ligand Type: rna` |

### What runs end to end today

All twelve rows **parse**, in every format. Fewer than twelve currently reach
Boltz-2, because YAML generation still emits a single protein chain plus one
SMILES ligand. Running the database above as it stands produces four YAMLs
and a `filtered_out.csv` with eight rows explaining the rest:

- **seven rows** — the CCD and macromolecule ligands — are reported as
  `required column 'Ligand SMILES' is empty`. Multi-entity YAML generation is
  the next piece of work; until it lands, these rows are recorded rather than
  modelled.
- **one row** — imatinib against ABL1 — exceeds `MAX_PROTEIN_LENGTH`, which
  is a setting in `config/cluster_settings.py` (1000 residues by default),
  not a limit of the pipeline.

Every input row ends up either generated or explained in `filtered_out.csv`.
If those two numbers ever fail to add up to the number of rows you supplied,
that is a bug worth reporting.

## Provenance

Every sequence and structure here is real and came from a public source, so
these files can be redistributed with the pipeline. Nothing is DrugBank-derived.

| Source | Used for | Licence |
|---|---|---|
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/) CIDs 2244, 3672, 5291, 126941, 2519 | Small-molecule SMILES, InChI, formula, mass | Public domain |
| [UniProt](https://www.uniprot.org/) P23219, P35354, P00519, P00374, P29274, P69905, P24941, P00648, P11540, P60568, P01589, P00734, P09012 | Target and protein-ligand sequences | CC BY 4.0 |
| [RCSB PDB](https://www.rcsb.org/) 1MEL, 148D, 1URN | Single-domain antibody, DNA aptamer, RNA stem-loop | Public domain |
| PDB Chemical Component Dictionary | `HEM`, `ATP` component codes | Public domain |

The pairings are documented interactions chosen to exercise the schema; they
are illustrative inputs, not a curated benchmark set, and the pipeline has
not been validated against experimental structures for these twelve.
