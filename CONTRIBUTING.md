# Contributing

This guide is written for members of the Wishart Lab working on Ln3DP with
an account on a Digital Research Alliance of Canada cluster. If you have
landed here from the public GitHub mirror, see
[Working from outside the lab](#working-from-outside-the-lab) at the end.

## Where the code lives

The project has two homes, and they are not equal:

| | Role | Push here? |
|---|---|---|
| [Bitbucket](https://bitbucket.org/wishartlab/ligand-in-3d-pipeline) (`origin`) | **Source of truth.** All development happens here. | Yes |
| [GitHub](https://github.com/salian97/ligand-in-3d-pipeline) (`github`) | Public, read-only mirror. Carries `main` and release tags only. | **No** |

The mirror exists so the pipeline is publicly installable and so releases can
be archived by Zenodo for a citable DOI. Pushing to it directly would make the
two diverge, and the next mirror push would then be rejected. Always push to
`origin`.

### Authentication

**Use SSH, not HTTPS.** Atlassian retired Bitbucket app passwords on 9 June
2026, so git over HTTPS now fails with HTTP 410 for anyone still using one,
and the API tokens that replaced them expire after at most a year. SSH keys
are unaffected by both.

Note the hostname: Bitbucket moved git-over-SSH off `bitbucket.org` and onto
`ssh.bitbucket.org`, with the old host switched off for good on 10 December
2026. `bitbucket.org` still serves the website and HTTPS; it just no longer
answers SSH.

```sh
ssh-keygen -t ed25519 -C "$USER@$(hostname -s)"   # skip if you already have a key
cat ~/.ssh/id_ed25519.pub                          # add this under Personal settings -> SSH keys
ssh -T git@ssh.bitbucket.org                       # should say "authenticated via ssh key"
```

If an existing clone of yours still points at the old host, repoint it with
`git remote set-url origin git@ssh.bitbucket.org:wishartlab/ligand-in-3d-pipeline.git`.

## Set-up on the cluster

Four things about this environment are non-obvious, and all four are
explained in [`docs/environment.md`](docs/environment.md). Read that file
before deviating from the recipe below.

```sh
# 1. The module line matters. python/3.11.5 must be named explicitly (not
#    just pulled in by rdkit), and rdkit must be loaded BEFORE the venv is
#    created -- its presence is baked in at creation time.
module load python/3.11.5 gcc rdkit/2024.09.6 python-build-bundle/2026a meta-farm

# 2. Build the venv from the Alliance wheelhouse, not PyPI.
virtualenv --no-download ~/envs/ln3d-pipeline
source ~/envs/ln3d-pipeline/bin/activate

# 3. Confirm RDKit is visible inside the venv before going further.
python -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"

# 4. Install. requirements.txt deliberately does NOT list rdkit -- the
#    wheelhouse ships a dummy rdkit wheel that refuses to install.
git clone git@ssh.bitbucket.org:wishartlab/ligand-in-3d-pipeline.git
cd ligand-in-3d-pipeline
pip install --no-index -r requirements.txt
pip install --no-index boltz          # only needed if you will run predictions
pip install -e . --no-deps --no-build-isolation   # see the note below
```

That last `pip install -e .` is what creates the `ln3dp-doctor` command.
Without it the module still works (`python -m ln3d_pipeline.doctor`), but the
short command will not exist, because console scripts are written into the
venv's `bin/` at install time.

Both flags matter here. `--no-deps` stops pip re-resolving pandas and numpy,
which could upgrade numpy and break Boltz-2; `--no-build-isolation` uses the
setuptools already installed rather than downloading one, which matters on a
node with no internet.

Check what you ended up with:

```sh
ln3dp-doctor                      # after pip install -e .
python -m ln3d_pipeline.doctor    # always works, no install needed
```

That lists every core requirement, connector and optional feature, and prints
the exact command for anything missing. Run it first whenever something fails
in a way that smells like a missing package.

Module loads are shell state and do not survive a new terminal or a job
launch. Every script under `slurm/` re-runs the full
`module load ...; source .../bin/activate` sequence for exactly this reason.

### Point the pipeline at your own account

Do **not** edit `ln3d_pipeline/config/cluster_settings.py` to insert your
account name. The placeholders in that file are what a stranger cloning the
repository should see.

```sh
ln3dp-init
```

It asks four questions and writes `~/.config/ln3dp/config.toml`, which is
not in the repository and so never shows up in `git status`. For one shell
or one job, the environment still overrides it:

```sh
export LN3DP_SLURM_ACCOUNT=def-yourpi
export LN3DP_MAIL_USER=you@example.edu
export LN3DP_VENV_PATH=~/envs/ln3d-pipeline
```

Every setting works both ways — `docs/environment.md` has the full table
and the precedence. `ln3dp-doctor` prints each value with where it came
from, which is the quickest way to find out why a run used something you
did not expect.

Changing a *committed default* is different from configuring your own
deployment: that is a change to what a stranger gets, so it belongs in the
file, in a commit, with the reasoning in the commit message.

A `.ln3dp.toml` beside the clone is git-ignored and overrides your personal
config for this checkout only — useful when you keep two clones at
different settings. Note that it changes what the test suite reads, which
is why the suite pins itself to an empty fixture.

## Running the tests

The unit tests need no GPU, no Slurm allocation and no network. They are
short enough to run on a login node:

```sh
python -m unittest discover -s tests -t .
```

`-t .` is not optional. Without it unittest imports the test files as
top-level modules, `tests/__init__.py` never runs, and your own
`~/.config/ln3dp/config.toml` reaches every test -- which is how the suite
passed for weeks on machines whose config happened not to matter.
`tests/test_isolation.py` fails if it is left off.

Run them before every push. They cover the input parsers across every
supported source including SQL, the canonical schema, multi-entity YAML
generation, MSA keying and patching, free-ligand conformers, consolidation,
and end-to-end Stage A→D smoke tests against hand-built fake farm
directories.

Some tests skip themselves when an optional extra is absent -- the SQL ones
need `pip install 'ln3d-pipeline[mysql]'`. A skip is not a pass; if you are
changing the parsers, install the extra so they actually run.

**A test must not import `boltz` at all.** It is installed separately rather
than declared as a dependency (see `docs/environment.md`), so it is present
on the cluster and absent in CI -- which means a test that imports it passes
here and errors there, where nobody is watching the moment it lands. Patch
`sys.modules` instead; `fake_boltz` in `tests/test_msa_provider.py` is the
pattern, and it works because the code under test imports `compute_msa`
lazily inside the call for exactly this reason. The same caution applies to
anything else outside `pyproject.toml`'s dependencies and extras.

To check that before pushing rather than after:

```sh
python scripts/run_tests_without_boltz.py
```

It also hides the cluster, because that is the other half of what CI does
not have: no Slurm, no Lmod, no `~/scratch` and no config of yours. The
Phase 23 merge went red on exactly that -- tests that had silently assumed a
cluster met code that now adapts to the machine. It blocks the import at the
finder level and changes the environment only for its own process, so it is
safe to run inside the real venv and changes nothing on disk. It has caught
two red badges after the fact; the point of having it in the repository is
to catch the next one before the push.

Anything that genuinely needs a GPU, Slurm or Boltz is **not** covered by
them. That gap is deliberate — see [Changes that need a real
run](#changes-that-need-a-real-run).

## Respecting a shared cluster

Login nodes are shared by everyone on the system and are enforced with
cgroups. Keep work there to editing, reading, `git`, and short commands like
the test suite.

Anything heavier — a real pipeline run, a Boltz prediction, large data
processing — goes through the scheduler:

```sh
salloc --account=$LN3DP_SLURM_ACCOUNT --time=1:00:00 --cpus-per-task=1 --mem=4G
```

A few project-specific rules on top of the usual ones:

- **Run data belongs on scratch, never in the repository.** Per-run YAML,
  farm and output trees go under `RUNS_ROOT` (`~/scratch/...`). `runs/` and
  `state/` are both gitignored to guard against an accidental local override.
- **Never work from a path outside the cluster's shared filesystems.**
  META-Farm's `submit.run` and anything deriving paths from `$SCRATCH` needs
  `/home`, `/project` or `/scratch`. A temporary directory elsewhere is
  invisible to compute nodes and fails silently and confusingly.
- **Do not poll Slurm in a tight loop.** The orchestrator already chains
  rounds with `sbatch --dependency`, which is the right mechanism. If you
  are checking by hand, leave at least a minute between `squeue` calls.
- **Keep test jobs small and few.** Prefer one job that exercises several
  things over several jobs that each run for two minutes.

## Making a change

Branch off `main`, one topic per branch:

```sh
git switch main
git pull
git switch -c short-description-of-the-change
```

Write **one commit per coherent idea** — not per file, and not per day. The
test to apply: could this commit be reverted on its own without breaking
something unrelated? If not, split it.

Two conventions this repository holds to:

- **Never mix a rename with an edit in one commit.** Git detects renames by
  content similarity; edit while renaming and the diff becomes a deleted file
  plus an unrelated new one, which nobody can review. Rename in one commit,
  edit in the next.
- **The subject says what, in the imperative, under ~72 characters. The body
  says why.** The diff already shows what changed; what it cannot show is the
  reason. `git log` in this repository is a decision record, and it is worth
  keeping that way.

Then open a pull request on Bitbucket against `main`. Before you do:

```sh
python -m unittest discover -s tests -t .   # all must pass
git diff --staged                      # read your own diff first
git status                             # nothing stray, no account names
```

### Changes that need a real run

The unit tests now run the retry loop end to end -- Stage A to the QA report
on the local executor, against a stand-in `boltz`, and the same input through
every executor that can run without a cluster
(`tests/test_executor_equivalence.py`). What they still cannot exercise is a
real Slurm submission -- META-Farm's or plain `sbatch`'s, and the
dependencies that chain one stage to the next -- or a GPU Boltz call. Those
are where this pipeline has historically gone wrong. If your change touches
`prepare_farm.py`, `orchestrate.py`, `consolidate_and_qa.py`, anything under
`ln3d_pipeline/executors/`, or anything under `ln3d_pipeline/framework/` that
the farm scripts call, say so in the pull request so it can be checked
against a real submission before merging:

```sh
bin/submit_pipeline.sh examples/mini_databases/example_database.csv --label ci-check
bin/query_run_status.sh <run_id>
```

Twelve rows is enough to exercise every ligand type and costs little.

## Working from outside the lab

Contributions from outside the lab are welcome. The pipeline was built on
Alliance clusters, but it no longer assumes one: a plain Slurm cluster runs
it with the `slurm` executor, and a workstation with no scheduler at all
with `local` (see "Where the cases run" in the README; `ln3dp-init` sets a
machine like that up). Folding still needs an NVIDIA GPU. The whole test
suite runs anywhere:

```sh
python -m venv .venv && source .venv/bin/activate
pip install -e ".[rdkit,dev]"
python -m unittest discover -s tests -t .
```

Open an issue on the GitHub mirror to discuss a change before writing it.
Merged work lands on Bitbucket first and reaches the mirror on the next
release push.
