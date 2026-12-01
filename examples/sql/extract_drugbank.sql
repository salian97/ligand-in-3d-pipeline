-- Exporting a relational database into a pipeline input file.
--
-- THIS IS A TEMPLATE, NOT A QUERY THAT WILL RUN AS WRITTEN. Table and column
-- names differ between databases and between releases of the same database;
-- what matters, and what this file is here to show, is the SHAPE of the
-- result: one row per ligand-target pair, with the canonical headings as
-- column aliases, so the exported file needs no further editing.
--
-- There are two ways to use it.
--
-- 1. Let the pipeline run it for you, against the database directly:
--
--     export LN3DP_DB_PASSWORD_FILE=~/.ln3dp-db-password    # chmod 600
--     bin/submit_pipeline.sh mysql+pymysql://USER@HOST/DBNAME \
--         --sql-query examples/sql/extract_drugbank.sql --label my-run
--
--    This needs the optional extra:  pip install 'ln3d-pipeline[mysql]'
--    (on an Alliance cluster: pip install --no-index SQLAlchemy PyMySQL).
--    Never put the password in the connection string on a shared machine --
--    a command line is visible to every other user through `ps`.
--
-- 2. Or export to a file first and hand that to the pipeline:
--
--     mysql -u USER -p DBNAME --batch < examples/sql/extract_drugbank.sql \
--         > my_database.tsv
--     bin/submit_pipeline.sh my_database.tsv --label my-run
--
--    `--batch` produces tab-separated output with a header row, which the
--    pipeline reads directly as .tsv. For CSV, use your client's CSV export.
--
-- Spelling does not matter for headings the pipeline RECOGNISES: `Ligand ID`,
-- `ligand_id` and `LIGAND-ID` all fold to the same column, so the canonical
-- aliases below are left unquoted. Spelling IS preserved for headings it does
-- not recognise, because they are yours and `IC50` should not come back as
-- `ic50` -- so the pass-through columns are quoted with the exact heading
-- wanted in the results.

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
    -- Quoted, because their spelling is preserved exactly as written here.
    t.name                 AS "Target Name",
    t.organism             AS "Target Organism",
    i.action               AS "Interaction Action"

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
