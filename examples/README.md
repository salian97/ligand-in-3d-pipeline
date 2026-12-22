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
| `Prediction Backend` | Name a tool explicitly instead of letting the ligand type choose |
| `Ligand Structure`, `Target Structure` | Paths to structures you already have. Used as given — nothing is retrieved or predicted for that partner |
| `Paratope Residues` | Antibody residues that contact the antigen, e.g. `31-35,50,52-56` |
| `Epitope Residues` | Antigen residues that contact the antibody, same format |
| `Ligand Modifications`, `Target Modifications` | Chemically modified residues, e.g. `3:OMU` or `1-19:UPS` — see below |

#### Modified residues, and why nucleic-acid drugs need them

Approved antisense and siRNA drugs are almost never plain RNA. They carry
2′-O-methyl sugars, locked (LNA) bridges and phosphorothioate backbones, and
those modifications are most of what makes them drugs — a phosphorothioate
gapmer folded as ordinary RNA is not a rougher model of the drug, it is a
model of a different molecule.

Write each modified position as `position:CODE`, where the code names a
component in the PDB's Chemical Component Dictionary:

```
3:OMU                 one 2′-O-methyluridine, at position 3
1-19:UPS              a phosphorothioate backbone across positions 1 to 19
1:OMC, 5:A2M, 9:OMU   several at once
1-19:UPS | 1-19:UPS   a two-strand siRNA, each strand given separately
```

Positions count from 1. Chains are separated by `|`, exactly as in the
sequence column, so the second group modifies the second chain. Ranges exist
because real drugs are modified in runs, not one position at a time.

Common codes: `OMC`, `OMU`, `A2M` (2′-O-methyl C, U, A), `LCA`, `LCG` (LNA),
`PSU` (pseudouridine), and `AS`, `SC`, `GS`, `TS`, `UPS` (phosphorothioate).
**Check the code before relying on it** — not every plausible one exists. The
dictionary lists `OMG` for 2′-O-methylguanosine, but Boltz's component cache
does not carry it, and a code it cannot find will fail the case rather than
quietly fold an unmodified residue.

Protein rows may use the column too, for a phosphoserine (`SEP`) or similar.
Small molecules may not: the field applies to polymers only, and a row that
tries is dropped with a reason rather than modelled unmodified.

#### Supplying your own structures

Most of the pipeline works from sequence, but docking needs coordinates.
`Ligand Structure` and `Target Structure` let you supply them, and they take
precedence over everything else: a partner with a path here is never
retrieved from a database and never folded.

Leave them empty and the pipeline resolves each partner itself — an
experimental structure from the PDB if there is one, then AlphaFold DB, then
a SWISS-MODEL homology model, and only if none of those has it, a Boltz-2
fold. Which route was taken is recorded per structure, because a cached
structure is reused by every row with the same sequence and the coordinates
alone cannot answer that later.

#### Interface columns, and why `Epitope Residues` changes the route

These two are not merely metadata. **Filling in `Epitope Residues` changes
which tool models the row.**

HADDOCK3 is *information-driven* docking: almost all of its advantage comes
from being told where on the antigen to aim. On the same 82 complexes, a
true paratope and epitope give 0.66 top-1, a vague epitope 0.28, and no
epitope at all 0.075 — against roughly 0.38 for modern co-folding. So an
antibody row that cannot say where the interface is goes to Boltz-2, and one
that can goes to HADDOCK3.

`Paratope Residues` does not change the route. It only says which antibody
residues to drive into the interface, replacing whatever the pipeline would
otherwise predict.

Both take a selection like `31-35, 50, 52-56` — commas, semicolons or spaces,
with `a-b` ranges. A value that cannot be read is reported against the row
rather than quietly ignored, because a dropped residue is a differently
docked complex, not a smaller one.

### How `Ligand Type` is inferred

If you leave the column out, the type is read from whichever representation
the row carries: a SMILES, InChI or CCD code means `small_molecule`, and a
sequence means a macromolecule, with DNA and RNA told apart from protein by
their alphabet. An explicit value always wins.

**Antibodies must be declared.** An antibody and an ordinary protein drug
are indistinguishable by inspection, and they route to different tools, so
inference will call an undeclared antibody a `protein`.

## Other formats

`.xlsx` and `.xlsm` are read with the same rules.

A **SQL database** can be read directly -- pass a connection string such as
`mysql+pymysql://user@host/dbname` together with `--sql-query`, which needs the
optional `[mysql]` extra -- or exported to one of the file formats above first.
Either way `sql/extract_drugbank.sql` shows the shape of query that produces
the canonical headings.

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

All twelve rows parse, and **eleven are modelled**. The twelfth — imatinib
against ABL1 — exceeds `MAX_PROTEIN_LENGTH`, a setting in
`ln3d_pipeline/config/cluster_settings.py` (1000 residues by default), not a limit of the
pipeline; raise it and all twelve run.

Affinity is predicted for the small-molecule cases only. Boltz-2 accepts an
affinity binder that is a `ligand` chain and rejects anything else, so the
protein–protein, antibody, DNA and RNA cases are written without a
`properties:` block rather than with one Boltz would refuse.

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
