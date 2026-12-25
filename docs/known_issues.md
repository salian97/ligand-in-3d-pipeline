# Known issues

A register of defects and optimisations found in a full review of the
codebase, kept so that what is known is written down rather than rediscovered.
A reviewer, or anyone deciding whether to trust a result, should be able to
read this and see exactly where the sharp edges are.

Nothing here is private to one site: paths are repo-relative, accounts and
mail addresses are placeholders (`<your-account>`, `you@example.edu`), and no
run identifiers or dataset contents appear.

## How to read an entry

**Severity** is about consequence, not effort.

| | |
|---|---|
| **S1** | Destroys or corrupts data that cannot be recomputed |
| **S2** | Silent wrong answer: the run completes and the result is wrong |
| **S3** | The run stops, or spends its budget, with no diagnosis |
| **S4** | Shell quoting, injection, portability |
| **S5** | Configuration and CLI |
| **S6** | Performance and scale |
| **S7** | Defects in the test suite itself |

**Status** is one of `FIXED`, `OPEN`.

**Provenance** says how much to trust the entry, which matters because a list
this long will contain some that are wrong:

| | |
|---|---|
| `[reproduced]` | Demonstrated by running a probe or a failing test |
| `[traced]` | Confirmed by reading the code path end to end |
| `[read]` | Found by reading, consequence reasoned but not executed |

A `[read]` entry is a lead, not a verdict. Several depend on external tools
(pdb-tools, HADDOCK3, META-Farm's `task.run`) that the review could not run.
**Confirm each one as its fix is written, with the failing test first** —
acting on a wrong entry costs more than finding it did.

---

## S1 — Destroys or corrupts data

### D-01 · Stage D overwrote settled ledger rows · `FIXED` · [reproduced]

`ln3d_pipeline/consolidate_and_qa.py` recorded every row of the QA report in
the cross-run ledger unconditionally. A pair dropped during filtering
*because the ledger already settled it* returns as `FILTERED_OUT` with no
structure path, so a re-run rewrote every previously successful pair as
`FILTERED_OUT` and blanked the record of where its structure lived.

The chain: `_drop_already_settled` logs settled pairs to `filtered_out.csv`,
`_read_filtered_out` reads them back as `FILTERED_OUT`, `update_run_ledger`
writes that over the existing row, and `save()` rewrote the file in place.

**Fixed** by refusing to downgrade: a pair holding a terminal status is left
alone when this run produced no outcome for it, and a recorded structure path
is never blanked by a run that produced no file. A run may still overwrite
anything it genuinely attempted — a retry turning a failure into a success is
the point of retrying. See `tests/test_ledger_durability.py`.

### D-02 · Registry writes were not atomic · `FIXED` (ledger), `OPEN` (others) · [traced]

`PairRegistry.save()` truncated and rewrote in place. Interrupted by a kill, a
full filesystem or an exhausted inode quota, it left a shorter but perfectly
valid CSV — so every pair past the cut silently read as "never attempted".

**Fixed for the registries** (`ln3d_pipeline/run_ledger.py`): written to a
sibling temporary file, `fsync`ed, then `os.replace`d, which is atomic within
a filesystem. A failure now leaves the previous file untouched and removes the
temporary.

**Still open** for `ln3d_pipeline/orchestration_state.py` and
`ln3d_pipeline/uploader/upload_stage.py`, which write the same way. The underlying
design question — two concurrent Stage Ds still race, because there is no
lock — is deliberately deferred: atomic writes first, a lock protocol is a
larger decision.

### D-03 · Rescue sweep can delete the only copy · `OPEN` · [read]

`scripts/cleanup_boltz_cache.py` runs its rescue sweep without
`--structures/--output-format`, so rescued structures are recorded as
consolidated but never placed in the container. A later in-farm sweep then
removes the directory holding the only copy.

*Fix sketch:* make the rescue sweep take the same output arguments as the
in-farm sweep, and refuse to record a structure as consolidated unless the
container can read it back.

### D-04 · Upload registry saved only at the end · `OPEN` · [read]

`ln3d_pipeline/uploader/upload_stage.py` saves its registry after the whole loop. A
killed Stage E has really uploaded N structures and recorded none, so a re-run
uploads them all again.

*Fix sketch:* record each upload as it completes, with the atomic write D-02
now provides.

---

## S2 — Silent wrong answer

### Alignments

### D-05 · The MSA exclusion gate matched nothing · `FIXED` · [reproduced]

`gate_msa_failures` compared each subdirectory's **target id** against the
precompute failure log, which is keyed by **`msa_key`** — a hash of the
sequence. The two namespaces cannot intersect, so the gate excluded nothing,
ever: `msa_excluded_subdirs.csv` was always empty and the message pointing
users at it was always wrong.

This matters because the pipeline folds without an MSA-server fallback. A case
whose alignment failed does not fail loudly — it folds a single sequence with
no alignment and produces a confident-looking structure of nothing.

**Fixed** by matching on `msa_key`, read from each case's own YAML the same way
the patcher reads it. A target id could not have worked in any case: it names
one chain, and a protein *ligand* has no entry in that column.
See `tests/test_msa_gate.py`.

### D-06 · The patcher looked only for `.csv` · `FIXED` · [reproduced]

`patch_msa_references` built its path as `<msa_key>.csv` by hand, while the
local MMseqs2 search writes `.a3m`. Every case therefore reported
`missing_msa`, which is treated as a benign status, so the stage exited 0 and
the entire run folded with no alignment at all — every stage reporting green.
The provider that exists *for* large runs lost 100% of every run.

Two other consumers (`ln3d_pipeline/materialize.py`, `ln3d_pipeline/framework/yaml_generator.py`) already went
through `precomputed_msa_path`, which handles both suffixes. This one was
missed.

**Fixed** by routing it through the same shared lookup, and by failing loudly
when *no* case could be patched while cases need an alignment: that is a
systemic cache/patcher mismatch rather than a few failed sequences, and the
callers run under `set -e`, so the run now stops before any GPU time is spent.
See `tests/test_msa.py`.

### D-07 · Alignments lost their format inside a container · `FIXED` · [reproduced]

`ln3d_pipeline/msa_store.py` hardcoded `csv` when packing and `.csv` when
extracting. A container has no room for a suffix, which is harmless for
structures but not for alignments: Boltz chooses its parser from the file's
extension, so an a3m written back out as `.csv` is a parse error at best and a
silent misread at worst.

The two features were broken precisely in combination — the container format
is exactly what a large run needs, and the local search is exactly what a
large run should use.

**Fixed** by taking the format from the file being packed and detecting it
from the bytes on the way out. See `tests/test_msa_store.py`.

### D-70 · An empty alignment passes every check · `OPEN` · [read]

Existence and size checks accept a file with no rows, or one whose first row
is not the query.

*Fix sketch:* assert at least one row and that row 1 is the query sequence,
where the cache is written.

### Input

### D-08 · Blank-required-cell filter is a no-op under pandas 3 · `FIXED` · [reproduced]

`ln3d_pipeline/framework/data_processor.py` tests `dtype == 'object'`, which is False for
`StringDtype`. A blank target id then yields an unparseable filename, and a
blank sequence stops Stage A without naming the row.

Reproduced on pandas 3.0.0: a text column reports dtype `str`, the guard is
false, the blank-string test never runs, and only the *missing*-value test
survives. Of two unusable rows — one empty cell, one holding spaces — exactly
one was caught.

**Fixed** by not asking what the dtype is. `astype("string")` gives the same
answer on every pandas version, so absent and blank are both caught without a
version-dependent branch. `tests/test_blank_required_cells.py` asserts
behaviour and never a dtype, so it keeps its meaning when pandas renames
things again; it also pins the two edges that a wider filter would get wrong —
a padded but real value is kept, and the identifier `0` is not blank.

### D-09 · Bad CSV lines are skipped silently · `OPEN` · [read]

A `ParserError` triggers a re-read with `on_bad_lines='skip'`; rows vanish with
no log entry. Compounds D-10.

### D-10 · Row index means two different things · `OPEN` · [read]

`ln3d_pipeline/materialize.py` resolves a pandas position as a `csv.DictReader` position.
After D-09 drops a row, every later case is built from the **wrong input row
under the right filename** — the worst shape a defect can take, because the
output looks correct.

### D-19 · XML parsing destroys `NA`-like identifiers · `FIXED` · [reproduced]

`read_xml` re-enables NA sniffing, so identifiers `NA`, `NULL`, `None` survive
in CSV and are destroyed in XML.

**The obvious fix does not exist.** Every other reader here passes
`keep_default_na=False`; `pd.read_xml` has no such parameter — not in pandas
3, which is what this project runs — so the XML path had no way to say it.
Anyone reaching for the one-line change will find `TypeError: read_xml() got
an unexpected keyword argument`.

**Fixed** by walking the element tree directly instead. ElementTree was
already the chosen parser, for the security reason in the docstring, so this
takes the values straight from it rather than letting pandas re-interpret
them. A field a record omits becomes an empty string, matching what the other
readers produce and staying distinct from NaN.

Checked against the shipped example before and after: same shape, same
columns, **zero differing cells**, and all four formats still report the same
12 rows read and 10 modelled.

One thing the tests pinned that was not in the original report: `N/A` is still
refused, and correctly — an identifier becomes part of a case filename and a
slash cannot go there. The defect was never that `N/A` was rejected, it was
that it was rejected *silently and for the wrong reason*. It now says which
value and why.

### D-20 · Two headings folding to one canonical name collapse silently · `FIXED` · [reproduced]

The two halves of Stage A then disagree about which value survived.

Folding is forgiving on purpose — `Ligand ID`, `ligand_id` and `Ligand-ID`
all name one column, which is what lets someone else's database be read
without editing it first. The cost is that one file can carry two headings
that fold together; renaming both leaves two columns with the same name,
which pandas permits, so nothing fails at the time. `frame["Ligand ID"]` then
stops being a column and becomes a two-column frame.

**The observed symptom was worse than "silent".** The file was refused with
`Ligand ID may only contain letters, digits, '.' and '-' … Rejected: 'Ligand
ID'` — the *heading* reported as an invalid identifier value. True in its own
terms, and impossible to act on.

**Fixed** by detecting the collision while the headings are being mapped and
refusing the file, naming every heading involved and what they folded to.
Nothing tries to choose between the columns, because nothing could: the file
does not say which was meant. Unrecognised headings are unaffected — extra
metadata is still passed through untouched, so it cannot be mistaken for a
collision.

### D-21 · Multi-chain nucleic acids are inferred as protein · `FIXED` · [reproduced]

The `|` chain separator defeats the alphabet test in `ln3d_pipeline/schema.py`, so the case
is modelled as a different molecule entirely.

Worth stating how ordinary the broken case is: **double-stranded DNA is two
chains.** The separator is not a nucleotide letter, so the alphabet test
failed on essentially every real nucleic acid and the row fell through to the
protein fallback. Nothing reported it, because inference has no way to be
unsure — it just returns the fallback.

**Fixed** by joining the chains before testing the alphabet. The length rule
is kept and now applies to the chains together: it exists so a short protein
of alanine, cysteine, glycine and threonine is not read as DNA, and that is
an argument about total evidence, not about how it is divided between chains.

Pooling the letters rather than deciding per chain also gives a hybrid the
right answer without a special case — DNA beside RNA yields `{A,C,G,T,U}`,
which is a subset of neither alphabet, so nothing is inferred and the
molecule has to be declared. The tests pin that, along with the cases a
careless widening would break: a multi-chain protein, and one nucleotide
chain sitting beside a protein chain.

### D-22 · SQL `bytes` columns stringify as `b'...'` · `OPEN` · [read]

No filter catches the literal `b'MKVLW…'` that results.

### D-23 · Excel reads only the first worksheet · `OPEN` · [read]

Silently. A workbook with one sheet per table loses everything after the first.

### Docking and structures

### D-11 · The retrieved antigen is the whole PDB entry · `OPEN` · [read]

Every chain is then relabelled to one, so for an antibody target this fuses
antigen and a foreign Fab into a single chain.

### D-12 · Match and coverage are computed and never consulted · `OPEN` · [read]

`ln3d_pipeline/structure_provision.py` writes `query_match`/`query_coverage` to CSV and never
reads them, so a hit covering less than half the query is docked as the target.

### D-13 · The fit check is dead where it matters · `OPEN` · [read]

It receives the raw multi-chain cell, so every multi-chain target is judged a
mismatch.

### D-14 · Insertion codes destroyed before paratope resolution · `OPEN` · [read]

`pdb_fixinsert` runs first, and Chothia numbering is built on exactly those
codes. CDR ranges then select the wrong loops, and the guard cannot see it.

### D-15 · The first chain in the file is assumed heavy · `OPEN` · [read]

Many entries list light first, so heavy and light CDR ranges are swapped.

### D-16 · Paratope keyed `H`/`L`, consumed by chain id · `OPEN` · [read]

Any antibody whose chains are not literally named `H` and `L` silently yields
no paratope.

### D-17 · A chain-less residue is applied to every chain · `OPEN` · [read]

Driving an unnamed light-chain residue into the interface as an active
restraint.

### D-18 · The epitope is never mapped to the antigen's numbering · `OPEN` · [read]

Written in the input's numbering with no existence check. The cheapest
high-value guard in this list.

### D-27 · Validators score the wrong interface · `OPEN` · [read]

PRODIGY scores the first two chains — the heavy–light interface in a
three-chain model — and DockQ runs with no chain map, taking a maximum over
interfaces.

### Consolidation

### D-24 · Structure and metrics can come from different rounds · `OPEN` · [read]

Containers keep the *first* structure while the CSV keeps the *last* row.

### D-25 · Every structure is relabelled `.cif` · `OPEN` · [read]

So a HADDOCK3 PDB is stored under a `.cif` name.

### D-26 · Two cases mapping to one pair: the second overwrites · `OPEN` · [read]

### D-28 · One failed case condemns its whole batch · `OPEN` · [read]

The permanent-failure bucket is the one bucket never passed through
`outstanding_cases`, so a batch failing on its last case records every pair in
it as permanently failed.

### D-29 · A torn status line reads as success · `OPEN` · [read]

Losing only the final token leaves a line that parses as `OK`, so the batch is
never retried and simply vanishes. The one truncation that matters is the one
mishandled.

### D-30 · Per-case failures inside a successful batch are never retried · `OPEN` · [read]

By any executor, in any round.

### D-31 · A failed batch takes its last case's reason · `OPEN` · [read]

So one permanent failure condemns the retryable rest, or the reverse.

---

## S3 — The run stops, or spends its budget, with no diagnosis

### D-36 · A crashed MSA stage looked like partial success · `FIXED` · [reproduced]

The stage's exit contract is `0` all aligned, `1` some failed — carry on, `2+`
could not run. An unhandled traceback makes Python exit **1**, which is
indistinguishable from "a few sequences failed". A crash producing zero
alignments therefore satisfied the `afterok` dependency, the folding farm was
submitted against an empty cache, and the whole run folded with no alignment.

**Fixed:** an uncaught exception now exits 2, which the job script already
handles correctly. See `tests/test_msa_job.py`.

### D-32 · Reason codes lose their digits · `FIXED` · [reproduced]

`grep -o 'REASON=[A-Z_]*'` has no digit class, so `AF2_IMPORT_FAILURE` becomes
`AF`. The systemic-stop check never fires, and `AF` reaches the retry policy,
which raises — killing Stage C and the run's whole orchestration.

**Fixed** by admitting digits, in all **three** extraction sites — the review
found two, in AlphaFold2's runner; HADDOCK3's runner had the same line.

The regression is written as an invariant rather than as a check for this one
code: `tests/test_reason_code_roundtrip.py` takes every code in the retry
policy table, pushes it through the extraction pipeline lifted out of the
*real* generated runner, and requires it back unchanged. A code added later
containing a character the pattern cannot match fails there, before it can
fail in a run. The test guards itself too — one case asserts the runners still
contain an extraction at all, so the round-trip cannot pass vacuously if the
runners are rewritten.

### D-33 · State is written only after every farm is submitted · `OPEN` · [read]

If submission *k* fails, the farms already submitted run to completion while
nothing is recorded and nothing is chained; the status query reports `RUNNING`
forever.

### D-34 · Farm job cap is per-farm, with no per-run budget · `OPEN` · [reproduced]

`MAX_FARM_JOBS` caps the tasks in **one** farm. Nothing caps a run, and a run
submits a farm per backend plus the stage jobs that chain behind them.

Measured on an Alliance cluster (2026-12-22): the per-association submit limit
is **1000 jobs** and the default per-farm cap is **998**. So a single-backend
run sits two jobs below the limit — and it still has to submit the alignment
stage, Stage B, Stage C and Stage D, which do not fit. Three backends would
ask for roughly three thousand against the same limit.

The symptom is not a clear refusal of the run: the farm submits and a later
`sbatch` in the chain is rejected, which is D-33 — the farms already submitted
then run to completion while nothing is recorded and nothing is chained.

*Mitigation until fixed:* set `LN3DP_MAX_FARM_JOBS` well below the limit
(900 leaves comfortable headroom) and check `sacctmgr show assoc user=$USER
format=Account,MaxSubmitJobs` for the real ceiling before a large run.

*Fix sketch:* budget per run, not per farm — divide the ceiling across the
backends actually selected, and reserve a handful of slots for the chained
stages.

### D-35 · Stage C re-scans the input once per failed batch · `OPEN` · [read]

Against a fixed short walltime. Killed, nothing is chained.

### D-37 · The login-node path swallows "no usable provider" · `OPEN` · [read]

### D-38 · One bad token stops everything · `OPEN` · [read]

The retry policy's deliberate refusal has no containment, and re-running hits
the same line.

### D-39 · Retry farm directories are never cleared · `OPEN` · [read]

A re-run writes a new table over stale statuses, and case ids are positional,
so statuses are attributed to the wrong batches.

### D-40 · A missing AF2 venv is retried on a GPU every round · `OPEN` · [read]

Exit 127 carries no reason, so it is classified as a transient exception.

### D-41 · `write_runner` discards two options · `OPEN` · [read]

With materialisation on, AF2 and HADDOCK3 iterate a directory that was never
populated and report no output forever.

### D-42 · A fold-only row naming its backend is refused · `OPEN` · [read]

Including when it names the default, and one such row stops Stage A.

### D-43 · A case that fails to build is dropped silently · `OPEN` · [read]

The batch still reports success and the case is never retried.

### D-44 · Docking output is written under a key nothing reads · `OPEN` · [read]

HADDOCK3 emits `structure_path`; consolidation and validation read `cif_path`.
A successful docking therefore produces no consolidated structure and no
validation row.

### D-45 · Prefold ingestion is unreachable · `OPEN` · [read]

Never called outside tests, and its glob cannot match the farm's filenames.

### D-46 · One damaged container aborts all of Stage D · `OPEN` · [read]

No CSV and no QA report, for every other farm too.

### D-47 · An unreadable InChI survives filtering · `OPEN` · [read]

And then stops Stage A.

### D-81 · Some bare metal ligands cannot be folded, and are retried anyway · `OPEN` · [reproduced]

A ligand whose only representation is a bare metal passes every filter —
`[Fe]` is perfectly valid SMILES and parses cleanly. For *some* metals Boltz-2
then produces nothing, the case returns `NO_OUTPUT`, the retry policy reads
that as transient, and the case is resubmitted to a GPU every round until
`max_rounds` is exhausted. It ends as `PERMANENT_FAIL_MAX_ROUNDS` with a
reason that says nothing about why.

On a real 610-pair run, **every one of the 10 failures was a bare metal or a
metal complex, and nothing else failed at all.** That observation is what put
this entry here. It is also, on its own, misleading:

| Ligand | SUCCESS | failed |
|---|---|---|
| `DB01593` Zinc | **18** | 0 |
| `DB01592` Iron | 0 | 6 |
| `DB09130` Copper | 0 | 2 |
| `DB06757` Manganese | 0 | 1 |
| `DB00515` Cisplatin | 0 | 1 |

**Being a metal does not predict failure.** 18 of the 28 metal-only rows in
that run succeeded — all of them zinc — and the split is perfectly clean by
element, 100 % one way or the other. The plausible reading is that Boltz-2
places the ions it has seen often enough (zinc is the commonest metal ion in
the PDB) and not the others, but that is a hypothesis about the model, not an
established rule.

**A filter was written for this and then reverted.** The obvious rule — "has a
metal and no carbon" — is wrong: on this evidence it would have silently
dropped 18 pairs that genuinely produced structures. That is a worse defect
than the one it fixes, and it is exactly the failure this register's
provenance note warns about, caught only by checking the proposed rule against
the completed run rather than against reasoning.

**What a fix needs first:** evidence of which ligands a predictor can actually
place, across more than one run and more than seven elements. A per-element
allowlist drawn from a single run would be overfitting. Two cheaper changes
stand on their own and do not need that evidence:

1. Report the reason honestly — `PERMANENT_FAIL_MAX_ROUNDS`/`NO_OUTPUT` tells
   a user nothing about a ligand the model cannot place.
2. Stop spending four rounds on it. The waste is real (three redundant GPU
   attempts per such ligand), even though the drop rule is not yet knowable.

Regression inputs when that work is done — **must be dropped**: `DB01592`,
`DB09130`, `DB06757`, `DB00515`. **Must survive**: `DB01593` (zinc), and any
metal centre inside an organic ligand such as haem.

---

## S4 — Shell, injection, portability

### D-49 · Settings are printed unquoted into `eval` · `OPEN` · [traced]

Values are printed into several `eval`s without quoting. A space truncates a
value; a command substitution executes. One documented value relies on tilde
expansion, so the fix is to quote **after** expanding, not to quote blindly.

### D-50 · Interpolated paths are unquoted throughout · `OPEN` · [read]

A run label containing a space truncates an output directory, disables the
quota guard and breaks consolidation; the remainder can execute as a command
before a recursive delete runs against the truncated path. Labels are never
validated.

### D-51 · A bare `exit` at the head of sourced runners · `OPEN` · [read]

The same hazard those files warn about for the tail, and the tests assert only
the tail.

### D-52 · Stage scripts assume a submit directory · `OPEN` · [read]

`cd "$SLURM_SUBMIT_DIR"` under `set -u`. Stage A got a fallback; the others did
not, so Stage E cannot run at all on a workstation — a platform the project
now claims to support.

### D-53 · A failed `mkdir` escapes the farm directory · `OPEN` · [read]

Statuses then land where nothing looks for them.

### D-54 · The quota guard is probably inert where it is needed · `OPEN` · [read]

It uses a GNU-only `df` option, fails open, and reads the filesystem rather
than the project quota — so on the shared parallel filesystems it exists for,
it likely reports nothing usable.

### D-55 · Two runs sharing a label share a directory · `OPEN` · [read]

And a stale success marker then masks a failure.

### D-57 · Mail on every array task · `OPEN` · [read]

Thousands of messages per farm, after which the relay drops exactly the
failure mails that are the only signal for D-33 and D-35.

### D-58 · An inherited worker id makes metajobs share a status file · `OPEN` · [read]

### D-59 · A submission failure bypasses the friendly diagnostic · `OPEN` · [read]

On the one path where it is most needed.

---

## S5 — Configuration and CLI

### D-80 · Site-specific identifiers in tracked files · `FIXED` · [reproduced]

A project account name appeared in a settings comment and in two test paths,
and an institution-specific address in a contributing example. All four are
now placeholders, and the opportunistic alignment tests read their roots from
`LN3DP_TEST_MSA_ROOT` instead of a hardcoded path that meant nothing on
anyone else's machine.

The published history was rewritten separately, on 2026-12-23, so the same
identifiers are gone from all 183 commits on both remotes rather than only
from the current tree. Note what that does and does not achieve: a force-push
makes the old objects unreachable, it does not delete them, and both hosts
keep them fetchable by their old hash until asked to collect them.

### D-60 · A real setting the shell cannot see · `FIXED` · [traced]

The materialisation flag is tested by the shell as a raw environment variable
and never exported by the settings bridge. Set it in a config file and Python
materialises while the shell never packs the MSA cache and patches a directory
that does not exist.

**Fixed** by exporting `MATERIALIZE_INPUTS` and reading it, rather than
`LN3DP_MATERIALIZE_INPUTS`, in the shell. Two things turned up while fixing it
that the original entry did not have:

- The review found the raw read in `bin/submit_pipeline.sh`. It is also in
  `slurm/stage_msa_precompute.sh`, which evaluates the settings already and so
  had the answer available all along — meaning the MSA *job*, on a compute
  node, had the same split brain.
- `materialize_inputs` is a boolean, and `print_settings` printed values with
  `str()`. The shell asks `[[ "$X" == "1" ]]`, so simply exporting it would
  have emitted `False` — a non-empty string, and the first boolean ever
  exported. Booleans now print as `1`/`0`.

`tests/test_exported_settings.py` keeps it shut as an invariant rather than a
single assertion: no shell script may branch on a `LN3DP_` variable that is a
real setting, every exported name must exist, every exported boolean must
print as `1`/`0`, and the whole output must survive `sh -c` — since the shell
consumes it with `eval`, an unparseable value takes the stage down before it
starts.

### D-61 · `--all` writes placeholders as chosen values · `OPEN` · [read]

After which the "never set" block disappears and the strict doctor check
passes.

### D-62 · A named unusable executor is reported usable · `OPEN` · [read]

Only the automatic mode can report none, so a workstation configured for a
scheduler passes every guard and fails at the first submission. The MSA
provider does the opposite, a few lines away.

### D-63 · The inode projection understates a mixed run · `OPEN` · [read]

It takes a maximum rather than a weighted mean, ignores the two settings it is
cited as the authority on, and omits the MSA cache — flipping "exceeds quota"
into "fits".

### D-64 · The estimator ignores the ledger · `OPEN` · [read]

So it disagrees with both the checker and the pipeline on any partly-run
dataset, and it is the one quoting GPU-hours.

### D-65 · Parsed arguments that are never used · `OPEN` · [read]

Including the one that makes the estimator's entire calibration half
non-existent.

### D-66 · `--filtered-out` does not write the full list · `OPEN` · [read]

### D-68 · Boolean parsing never rejects · `FIXED` · [traced]

A value of `y` silently disables a stage.

`as_bool` returned True for four spellings and False for everything else, so
an unrecognised value was not an error but a third, invisible meaning. With
`GENERATE_CONFORMERS` defaulting to true, `LN3DP_GENERATE_CONFORMERS=y`
switched a whole stage off and the run carried on; with `MATERIALIZE_INPUTS`
defaulting to false, a misspelt attempt to switch it on did nothing at all.

**Fixed** by listing both sets in full and raising on anything else. No extra
error handling was needed: `_from_text` already converts a `ValueError` from a
cast into a `ConfigError` naming the setting and quoting the text, so the
person who mistyped it is told which setting and what they typed.

Promoted from `[read]` to `[traced]`: the call path was followed from the
environment variable through `_from_text` to both boolean settings, and the
blast radius is one caller and two settings.

### D-69 · Five environment short forms replace rather than alias · `OPEN` · [read]

So the documented derived name silently does nothing.

### D-71 · Redaction stops at the first `@` · `OPEN` · [read]

Leaking a password tail.

### D-82 · A bad setting leaves every CLI but the doctor in a traceback · `OPEN` · [reproduced]

`ln3dp-check` and `ln3dp-estimate` end in an uncaught `ConfigError` and a
full traceback where `ln3dp-doctor`, given the same variable, prints the
message and says what to do. Reproduced with `LN3DP_DEFAULT_MAX_ROUNDS=lots`
against all three.

The catch has to wrap the import, as the doctor's does: the value is read
while `cluster_settings` is imported, so nothing inside `main()` is reached.

D-68 makes this much easier to meet. A mistyped boolean now raises where it
used to pass silently, and a boolean is far easier to mistype than an
integer -- `y` was the spelling that started it.

### D-83 · A bad environment variable is reported as a bad file · `OPEN` · [reproduced]

`ln3dp-doctor` answers `LN3DP_GENERATE_CONFORMERS=maybe` with "The config
file cannot be used as written", then "Fix the file, or point LN3DP_CONFIG
at a different one". There may be no file at all, and editing one will not
help: the value came from the environment. `Resolved` already carries which
layer a value came from, so the message can say so rather than guess.

---

## S6 — Performance and scale

All of these concern a run at database scale — hundreds of thousands of cases.
None has been measured against a real large dataset; that is gated on the
scale run in [`docs/test_campaign.md`](test_campaign.md).

- **D-72** Stage D holds every result row in memory, including full
  per-residue confidence arrays, plus two full copies of the input. `OPEN`
- **D-73** Container membership is a linear scan or a glob per pair, making
  merges quadratic. Only the SQLite backend is usable at scale, but the
  backend table rates the options only on crash safety. `OPEN`
- **D-74** Structure copying is non-atomic and doubles the file count — Stage D
  can hit the quota the container format exists to avoid. `OPEN`
- **D-75** Whole-frame record conversion, and one conformer file per unique
  ligand kept for the life of the run. `OPEN`
- **D-76** A full frame copy taken only to measure its length. `OPEN`
- **D-77** Two full-frame row iterations, with the ledger filter applied last
  so chemistry is parsed for rows already settled. `OPEN`
- **D-78** The dry-run checker writes a complete set of YAMLs to a temporary
  directory. `OPEN`
- **D-79** Each batch re-scans the input from the start. `OPEN`

---

## S7 — Defects in the test suite

- **T-01** `FIXED`. Ten test files called `unittest.main()` mid-file, so
  everything below that line was unreachable when the module ran as
  `__main__`. Measured before the fix: **193 of 374 tests reached — 181
  hidden, 48 %.** Worst were `test_connectors` (33), `test_alphafold` (31) and
  `test_structures` (26). The review found two files and inferred the
  consequence; the count came from running both ways and differencing.

  It never affected CI, which uses discovery, so the suite's headline number
  was always honest. It affected whoever was narrowing in on a single file —
  which is when a green result is trusted most. Each stray block moved to the
  end of its file; after the fix both routes reach all 374, and the full suite
  is unchanged at 1001.

- **T-02** No CLI entry point is ever invoked, not even `--help`. `OPEN`
- **T-03** `scripts/` and `external_trigger/` have no tests. `OPEN`
- **T-04** CI runs one Python version although the package claims a range.
  `OPEN`
- **T-05** A large minority of public definitions are never named in any test.
  `OPEN`
- **T-06** Coverage is not measured. `OPEN`
- **T-07** The executor-equivalence test runs every executor in one process
  against a stand-in predictor, so it cannot see thread-count differences or
  anything environmental. `OPEN`

---

## Tests added alongside these fixes

| File | Covers |
|---|---|
| `tests/test_ledger_durability.py` | D-01, D-02 |
| `tests/test_msa_gate.py` | D-05 |
| `tests/test_msa_store.py` | D-07, and its join with D-06 |
| `tests/test_msa.py` (extended) | D-06 |
| `tests/test_msa_job.py` (extended) | D-36 |
| `tests/test_reason_code_roundtrip.py` | D-32, and invariant 2 |
| `tests/test_exported_settings.py` | D-60, and invariant 8 |

Each was written to fail against the code as it stood, then pass — the same
discipline the rest of this register expects of anything taken off it.
