# Testing Ln3DP on a Mac

Everything here runs on a MacBook. No cluster, no GPU, no scheduler, no
Slurm account.

That is not a reduced version of the real test plan. Most of this pipeline is
ordinary Python — reading a database of ligand/target pairs, validating it,
building model inputs, collecting results, reporting on them — and only the
prediction step itself needs a GPU. The parts a Mac *cannot* run are listed
honestly in the last section so you do not spend time chasing them.

A second reason this matters: the project claims to support workstations, and
that claim has never been checked by anyone on a Mac. Several of the tests
below exist specifically to find out whether it is true. **A failure here is a
useful result, not a mistake on your part** — section 8 lists the ones we
already expect, so you can tell a known problem from a new one.

Sections 1–7 build on each other, so they read most easily in order. Each one
says what to run, what should happen, and what it would mean if something else
happens.

---

## 0. What you need

| | |
|---|---|
| macOS | Apple Silicon or Intel, both fine |
| Python | **3.11 or newer** (`python3 --version`). The project requires it |
| Xcode command line tools | `xcode-select --install` if `git` is missing |
| Disk | under 2 GB |
| Time | about 30 minutes to set up, 1–2 hours to work through |

You do **not** need: a GPU, Docker, Homebrew (though it is handy), a cluster
account, or any of the external prediction tools.

---

## 1. Install

```sh
# You are reading this from inside the repository, so you already have a
# clone; start from its root.
cd ligand-in-3d-pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[rdkit,validation]"
```

**Expected:** installs cleanly, a couple of minutes, no compiler errors.

**What it is testing.** The package declares `Operating System :: POSIX ::
Linux` in its metadata but claims workstation support in its documentation.
This is the first check of whether its dependencies — pandas, numpy, RDKit,
openpyxl, and the validation extra — all have macOS wheels, including on
Apple Silicon. If anything tries to build from source, which package it was
is the useful detail.

```sh
python -c "import ln3d_pipeline, rdkit, pandas; print('ok')"
```

**Worth recording:** your Python version, your chip (Apple Silicon or Intel),
whether anything compiled from source, and anything pip warned about.

---

## 2. The test suite — the single most valuable thing here

There are two ways to run it and **they are not equivalent**, so both are
worth a turn.

### 2a. As the cluster runs it

```sh
python -m unittest discover -s tests -t .
```

**Expected:** `OK`, around 1052 tests, two to three minutes.

The skip count is not a fixed number and is not worth worrying about: it
depends on which optional tools you happen to have. Roughly 23 with GNU
parallel installed, about seven more without it, and more again if HADDOCK3
or apptainer are absent, which on your Mac they will be. **`OK` is the
result; the skip total is not.**

### 2b. As CI runs it — no Boltz, no cluster

```sh
python scripts/run_tests_without_boltz.py
```

**Expected:** `OK`, the same count as 2a, and on your Mac **the same number
of skips** — not more.

It hides the scheduler and blocks the `boltz` import at the finder level, to
simulate a machine like yours. On the cluster that raises the skip count,
because Boltz-2 is installed there and hiding it takes tests away. Your Mac
has none to hide, so the two runs should agree. **If 2a and 2b disagree on
your machine, that is the interesting result** — it means a test is reaching
something a workstation should not have.

**Why both.** A test that quietly assumes a cluster passes on the cluster and
fails everywhere else. That has happened twice in this project's history, both
times discovered only after the code was public. **You are the first person to
run this on macOS, so a failure here is exactly what we are looking for.**

**If something fails:** the full output of the failing test says more than
the last line alone. `python -m unittest tests.test_<name> -v` reruns one
file.

### 2c. One more check worth doing

```sh
python -m unittest tests.test_parsers 2>&1 | tail -3
python -m tests.test_parsers 2>&1 | tail -3
```

**Expected: the same number both times.**

Until recently it was not. Ten test files called `unittest.main()` part-way
down, so when one was run as a module everything below that line was never
reached — not skipped, never constructed. Across those ten it hid 181 of 374
tests. That was defect T-01, now fixed, and the two routes were made to agree
on Linux. Whether they agree on macOS is worth a minute of your time, because
the person the defect misled was always someone narrowing in on a single file
while debugging it.

---

## 3. The command-line tools

Five commands install with the package. None needs a GPU or a scheduler. **No
CLI entry point has ever been invoked by an automated test** (defect T-02), so
you are testing genuinely unexercised ground.

```sh
ln3dp-doctor
ln3dp-doctor --strict ; echo "exit: $?"
ln3dp-check  examples/mini_databases/example_database.csv
ln3dp-estimate examples/mini_databases/example_database.csv
ln3dp-extract --help
ln3dp-init --help
```

**Expected:**

- `ln3dp-doctor` reports what is usable here and gives install instructions
  for what is not. On your Mac it should say Boltz-2, HADDOCK3 and AlphaFold2
  are unavailable, **and say so clearly rather than crashing.**
- `--strict` exits non-zero if something required is unconfigured. We are
  interested in whether it passes on a machine with no Slurm account at all —
  it should, because an account is meaningless without a scheduler.
- `ln3dp-check` reads the example input and reports what would be modelled,
  what would be dropped and why. It should write nothing outside a temporary
  directory.
- `ln3dp-estimate` reports projected file counts and cost.

**Worth recording:** the full output of `ln3dp-doctor`, and whether any
command produced a traceback rather than a message. **A Python traceback
from a CLI is a defect** regardless of what caused it: these are
user-facing.

---

## 4. Stage A end to end, with no GPU

Stage A is everything before prediction: read the database, validate it, drop
what cannot be modelled, generate conformers, write model inputs. **All of it
runs on a Mac.** This is the largest piece of the pipeline you can exercise
completely.

```sh
mkdir -p /tmp/ln3d-test
python -m ln3d_pipeline.generate_yamls \
    --run-dir /tmp/ln3d-test \
    --input-db examples/mini_databases/example_database.csv
```

**Expected:** a `yamls/` directory of per-case model inputs, a
`subdirectory_key.csv`, a `filtered_out.csv` naming every dropped row with a
reason, and a `stage_a_stats.json`.

**Worth checking by hand:**

1. Does `filtered_out.csv` give a *reason* for every dropped row, and does
   each reason name the row?
2. Open two or three generated YAML files. Does each have a protein sequence
   and a ligand? Is anything obviously truncated or empty?
3. Does `stage_a_stats.json` add up — do the counts reconcile with the number
   of rows you started with?

**Why this matters on a Mac specifically.** Conformer generation uses RDKit,
which is numerically sensitive and compiled per platform. If the conformer
counts in `stage_a_stats.json` differ from Linux, we want to know — it would
mean results are not reproducible across platforms, which matters for a paper.

---

## 5. Every input format

The pipeline accepts CSV, TSV, JSON, XML and Excel. These are pure parsing and
all work on a Mac. Several known defects live here, so this section is likely
to be productive.

Four of the five formats ship as the same small database, so they are directly
comparable:

```sh
for f in csv tsv json xml; do
  echo "--- $f ---"
  ln3dp-check "examples/mini_databases/example_database.$f"
done
```

There is **no Excel example in the repository**, which makes one worth
creating: open `example_database.csv` in Excel or Numbers, save it as
`.xlsx`, and run `ln3dp-check` on that. Two things to watch for — whether it
agrees with the CSV, and, if you add a second worksheet, whether the pipeline
notices it exists (defect D-23 says it reads only the first, silently).

**Expected:** every format reports the **same** number of rows modelled and
the same number dropped. A format that disagrees with the others is a defect.

**Deliberately broken input is worth a look too.** Small CSVs made by hand:

| Try | What should happen |
|---|---|
| A row with a blank target ID | Dropped, with a reason naming the row |
| A row with a blank target sequence | Dropped, with a reason |
| A ligand ID of exactly `NA` or `NULL` | **Kept.** These are real identifiers, not missing values |
| A SMILES string that is nonsense | Dropped, with a reason — not a crash |
| Two columns whose headings mean the same thing | The **file** refused, naming both headings and what they fold to |
| A protein sequence of 2,000 residues | Dropped for length, with a reason |

The `NA` row was defect D-19 and the duplicate-heading row D-20. Both were
fixed after this guide was written and neither fix has run on macOS, so these
two are now confirmations rather than hunts — and a fix that fails to hold is
worth as much to us as the original defect was.

The `NA` case is worth trying in **every** format, XML especially. That is
where it failed, and the fix walks the XML tree by hand instead of letting
pandas re-interpret the text, so it is the newest code in the reader.

---

## 6. Running the pipeline with no scheduler

The project supports executors that need no cluster: `local` runs cases in
process, `parallel` uses GNU parallel if present.

```sh
LN3DP_EXECUTOR=local ln3dp-doctor
```

**Expected:** reports `local` as usable, and does **not** claim META-Farm or
Slurm are available.

Then try naming one that cannot work here:

```sh
LN3DP_EXECUTOR=metafarm ln3dp-doctor --strict ; echo "exit: $?"
```

**Expected (what should happen):** it refuses, naming the problem.

**What we suspect happens (defect D-62):** it reports the executor as usable
anyway, because only automatic selection can report none. If `--strict`
returns 0 here, that is the defect reproducing on macOS.

---

## 7. macOS-specific hazards

This section is the reason we want a Mac specifically. Each item is a place
the code assumes Linux. **All three are already known.** What is not known is
whether they behave on a real Mac as predicted, or worse than that.

### 7a. The shell stages cannot find their working directory

```sh
bash -n slurm/stage_d_consolidate.sh   # syntax only, runs nothing
bash slurm/stage_e_upload.sh ; echo "exit: $?"
```

**Expected:** an *unbound variable* error mentioning `SLURM_SUBMIT_DIR`.

Five of the six stage scripts run `cd "$SLURM_SUBMIT_DIR"` under `set -u`.
Slurm sets that variable; your Mac does not, so the script dies immediately.
Only `stage_a_generate_yamls.sh` was given a fallback. This is defect **D-52**
and it means **Stage E cannot run at all on a workstation**, on a project that
claims workstation support. Which scripts fail, and how, is the part worth
recording.

### 7b. The quota guard uses a GNU-only flag

```sh
df --output=ipcent . ; echo "exit: $?"
```

**Expected on macOS:** an error — BSD `df` has no `--output`.

The pipeline uses exactly that to decide whether it is about to exhaust the
filesystem's inode budget, and it **fails open**: if the command errors, the
guard silently passes and the protection is simply absent. Defect **D-54**.
Whether `df --output=ipcent` really fails on your Mac, and what `df -i .`
prints instead, is what a portable replacement would have to be built on.

### 7c. The case-insensitive filesystem

macOS formats disks case-**in**sensitively by default; Linux is
case-sensitive. Any place the code relies on `File.CIF` and `file.cif` being
different will behave differently on your Mac, and any place it relies on them
being the *same* will break on the cluster.

```sh
cd /tmp/ln3d-test && ls yamls/ | sort | uniq -di
diskutil info / | grep -i "File System Personality"
```

**Worth recording:** whether your volume is case-sensitive, and whether any
two generated filenames differ only in case. If the suite passes on Linux and
fails here with a "file exists" or "file not found" that looks impossible,
this is the first thing to suspect.

### 7d. Text encoding

Around 124 `open()` calls in the codebase do not specify an encoding, so they
take the platform default. macOS and Linux both default to UTF-8 now, so this
*should* be invisible — but if you see a `UnicodeDecodeError` anywhere, it is
real and we want it.

---

## 8. What a Mac genuinely cannot test

These need hardware a Mac does not have, so they are not worth any time.

| | Why |
|---|---|
| Boltz-2 structure prediction | Needs an NVIDIA GPU and CUDA. Nothing on a Mac can substitute |
| AlphaFold2 | Same, plus a ~2.5 TB database |
| HADDOCK3 docking | Ships a pre-built CNS binary for `linux-x86_64` only |
| Local MMseqs2 alignments | Needs ~662 GB of sequence databases |
| Slurm, META-Farm, job arrays, chaining | Needs a scheduler |
| Anything about GPU-hours, quotas, or scale | Needs a real run |

The test suite already stands in for the prediction step everywhere it needs
to, which is why sections 2–6 work at all.

---

## 9. Reporting back

For each section, the useful shape is **ran it / expected result / what
actually happened**. A one-line "section 4 behaved as described" is a complete
and useful answer.

For anything unexpected, the details that help most:

1. The exact command.
2. The complete output, including the traceback if there is one.
3. `python --version`, `sw_vers -productVersion`, and `uname -m`.
4. Whether it reproduces when you run it a second time.

**A negative result recorded is worth as much as a pass.** The most useful
thing you can send back is a defect nobody on the cluster could have seen —
and sections 5 and 7 exist because we think there are some.
