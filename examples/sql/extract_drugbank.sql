-- Exporting a relational database into a pipeline input file.
--
-- THIS IS A TEMPLATE, NOT A QUERY THAT WILL RUN AS WRITTEN. Table and column
-- names differ between databases and between releases of the same database;
-- what matters, and what this file is here to show, is the SHAPE of the
-- result: one row per ligand-target pair, with the canonical headings as
-- column aliases, so the exported file needs no further editing.
--
-- The pipeline has no database driver and connects to nothing. Export the
-- result to a file and hand that file to bin/submit_pipeline.sh:
--
--     mysql -u USER -p DBNAME --batch < examples/sql/extract_drugbank.sql \
--         > my_database.tsv
--     bin/submit_pipeline.sh my_database.tsv --label my-run
--
-- `--batch` produces tab-separated output with a header row, which the
-- pipeline reads directly as .tsv. For CSV, use your client's CSV export.
--
-- Heading spelling does not matter: `Ligand ID`, `ligand_id` and `LIGAND-ID`
-- are all the same column to the parser. Underscored aliases are used below
-- because they need no quoting in SQL.

SELECT
    d.drugbank_id          AS ligand_id,
    d.name                 AS ligand_name,
    'small_molecule'       AS ligand_type,
    d.smiles               AS ligand_smiles,
    d.inchi                AS ligand_inchi,
    d.inchikey             AS ligand_inchikey,
    d.molecular_weight     AS ligand_molecular_weight,
    d.molecular_formula    AS ligand_molecular_formula,
    t.uniprot_id           AS target_id,
    t.amino_acid_sequence  AS target_sequence,

    -- Columns the pipeline does not recognise are carried through to the
    -- results untouched, so anything useful for later analysis can ride along.
    t.name                 AS target_name,
    t.organism             AS target_organism,
    i.action               AS interaction_action

FROM drug_target_interactions AS i
JOIN drugs   AS d ON d.id = i.drug_id
JOIN targets AS t ON t.id = i.target_id

WHERE
    -- Both identifiers are used to build case filenames, so they may contain
    -- only letters, digits, '.' and '-'. The parser rejects the whole file if
    -- any row breaks this, which is better caught here.
    d.drugbank_id REGEXP '^[A-Za-z0-9.-]+$'
    AND t.uniprot_id REGEXP '^[A-Za-z0-9.-]+$'

    -- A row needs a target sequence and at least one ligand representation.
    AND t.amino_acid_sequence IS NOT NULL
    AND t.amino_acid_sequence <> ''
    AND d.smiles IS NOT NULL
    AND d.smiles <> ''

ORDER BY t.uniprot_id, d.drugbank_id;
