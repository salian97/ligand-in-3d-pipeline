"""
Set a deployment up by asking, instead of by being read.

    ln3dp-init
    python -m ln3d_pipeline.initialize        # equivalent, no install needed

Until this existed, deploying Ln3DP somewhere new meant knowing to export
several `LN3DP_*` variables and to edit `RUNS_ROOT` in a tracked Python
file -- which then showed as a modified file in every `git status` for the
rest of the session. The paper invites strangers to clone this. "Read the
settings module and work out which four of its fifty values are about you"
is not an invitation.

So: look at the machine, ask four questions, write
`~/.config/ln3dp/config.toml`, and finish by running `ln3dp-doctor` so the
first thing a new user sees is what works and what does not.

**What it writes is sparse on purpose** -- only the values you were asked
about. The rest resolve to the committed defaults, so a later version of
Ln3DP that improves one of them improves it for you too. Freezing all fifty
is what a *run's* record is for (`sources.write_record`), where the point is
that nothing moves. `--all` writes the lot, for a deployment that wants
exactly that.

Nothing here is required: every value it writes can equally be exported as
an environment variable, which still wins over the file. This is the
convenient route, not a new dependency.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from ln3d_pipeline.config import sources

#: Alliance clusters ship this, and it reports the *user's* quota rather
#: than the filesystem's free space, which on a shared Lustre scratch are
#: very different numbers. `df` is the fallback, and is also what the farm's
#: own quota guard reads at run time.
QUOTA_COMMAND = "diskusage_report"

#: How full is worth saying out loud. Matches the farm's quota guard, which
#: defers a case rather than risking a batch that crashes mid-write, so the
#: warning here and the behaviour there agree about what "nearly full" is.
#: Read from the settings so one number governs both.
def _quota_threshold() -> int:
    settings = _settings()
    return settings.QUOTA_GUARD_THRESHOLD_PCT if settings else 97


def _probe(command: Sequence[str], timeout: int = 20):
    """Run a detection command. A probe that fails means "not here"."""
    try:
        return subprocess.run(command, capture_output=True, text=True,
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


# -- what is on this machine -------------------------------------------------

@dataclass
class Finding:
    name: str
    status: str
    detail: str = ""


def scheduler_findings() -> List[Finding]:
    found = []
    sbatch = shutil.which("sbatch")
    if sbatch:
        cluster = os.environ.get("CC_CLUSTER")
        found.append(Finding(
            "scheduler", "Slurm",
            f"{sbatch}" + (f", on {cluster}" if cluster else "")))
    else:
        # Not a failure any more: with no scheduler a run uses the local
        # executor and runs every stage on this machine.
        found.append(Finding(
            "scheduler", "none",
            "runs will use the local executor: every stage on this machine"))
    return found


def module_findings() -> List[Finding]:
    lmod = os.environ.get("LMOD_CMD")
    if not lmod:
        return [Finding("modules", "none",
                        "no Lmod; set modules = [] and put tools on PATH")]
    return [Finding("modules", "Lmod", lmod)]


def module_available(name: str) -> bool:
    """Whether `module load <name>` would find something.

    Asked of `$LMOD_CMD` directly, because `module` is a shell function
    that does not exist in a subprocess. Lmod writes its listing to stderr
    and shell code to stdout, so both are searched and the `MODULEPATH=`
    line that carries every path is skipped.
    """
    lmod = os.environ.get("LMOD_CMD")
    if not lmod:
        return False
    done = _probe([lmod, "bash", "-t", "avail", name])
    if done is None:
        return False
    for line in (done.stderr + "\n" + done.stdout).splitlines():
        line = line.strip()
        if line.startswith("MODULEPATH"):
            continue
        if line == name or line.startswith(f"{name}/"):
            return True
    return False


def meta_farm_findings() -> List[Finding]:
    """META-Farm runs the per-case fan-out. It is normally a module, so not
    being on PATH right now says nothing -- what matters is whether it can
    be loaded."""
    if shutil.which("submit.run"):
        return [Finding("meta-farm", "on PATH", shutil.which("submit.run"))]
    if module_available("meta-farm"):
        return [Finding("meta-farm", "module",
                        "loadable; it is already in the modules setting")]
    # Optional since Phase 23: plain Slurm arrays do the same job without it.
    if shutil.which("sbatch"):
        return [Finding("meta-farm", "not found",
                        "optional; farms will be plain Slurm arrays instead")]
    return [Finding("meta-farm", "not needed", "there is no Slurm here")]


def slurm_accounts() -> List[str]:
    """Accounts this user may charge to, newest Slurm first.

    Offered as a list because the names are easy to get subtly wrong, and
    because the `_cpu`/`_gpu` split is invisible until you see both.
    """
    done = _probe(["sacctmgr", "-nP", "show", "assoc",
                   f"user={os.environ.get('USER', '')}", "format=Account"])
    if done is None or done.returncode != 0:
        return []
    return sorted({line.strip() for line in done.stdout.splitlines() if line.strip()})


# -- quota -------------------------------------------------------------------

@dataclass
class Quota:
    filesystem: str
    owner: str
    files_used: int
    files_limit: int

    @property
    def percent(self) -> int:
        if not self.files_limit:
            return 0
        return round(100 * self.files_used / self.files_limit)

    def __str__(self) -> str:
        return (f"{self.filesystem} ({self.owner}): "
                f"{self.files_used:,} of {self.files_limit:,} files, "
                f"{self.percent}%")


#: `741K/1000K`, or `66 /1025`, at the end of a diskusage_report line. K and
#: M are decimal there, not binary: scratch's "1000K" is the 1,000,000-file
#: quota the Alliance documents.
_FILES = re.compile(r"(\d+)\s*([KMG]?)\s*/\s*(\d+)\s*([KMG]?)\s*$")
_WHERE = re.compile(r"^\s*(/\S*)\s*\(([^)]+)\)")
_SCALE = {"": 1, "K": 1_000, "M": 1_000_000, "G": 1_000_000_000}


def parse_quota_report(text: str) -> List[Quota]:
    """The file-count columns of `diskusage_report`, by filesystem."""
    quotas = []
    for line in text.splitlines():
        where = _WHERE.match(line)
        files = _FILES.search(line.rstrip())
        if not (where and files):
            continue
        used, used_unit, limit, limit_unit = files.groups()
        quotas.append(Quota(
            filesystem=where.group(1),
            owner=where.group(2),
            files_used=int(used) * _SCALE[used_unit],
            files_limit=int(limit) * _SCALE[limit_unit],
        ))
    return quotas


def quotas_for(path: Path) -> List[Quota]:
    """Every quota that governs a path, or [] if none can be read.

    More than one can match -- two /project rows, one per group -- and
    which applies cannot be told from the report, so both are shown rather
    than one being guessed.
    """
    if not shutil.which(QUOTA_COMMAND):
        return []
    done = _probe([QUOTA_COMMAND], timeout=60)
    if done is None or done.returncode != 0:
        return []
    resolved = path.expanduser().resolve()
    matching = []
    for quota in parse_quota_report(done.stdout):
        root = Path(quota.filesystem)
        if resolved == root or root in resolved.parents:
            matching.append(quota)
    return matching


def quota_lines(path: Path) -> List[str]:
    """What to say about where a run's files will go.

    The failure this exists to prevent shows up hours into a run, as a
    batch that crashes mid-write on a full filesystem, and the file count
    runs out long before the space does: a 400,000-case run is about 1.6
    million files against a million-file quota.
    """
    quotas = quotas_for(path)
    if not quotas:
        return [f"  Could not read a quota for {path}. Check it yourself before "
                f"a large run: the file count runs out long before the space."]
    lines = []
    threshold = _quota_threshold()
    for quota in quotas:
        mark = "!!" if quota.percent >= threshold else "ok"
        lines.append(f"  {mark} {quota}")
    worst = max(q.percent for q in quotas)
    if worst >= threshold:
        lines.append(f"  At {worst}% the farm's quota guard will start deferring "
                     f"cases rather than risk a batch crashing mid-write.")
    elif worst >= 75:
        lines.append(f"  {worst}% is usable but not roomy. `ln3dp-estimate` says "
                     f"what a given dataset would add; 'sqlite' output and "
                     f"materialised inputs cut it by most of it.")
    if len(quotas) > 1:
        lines.append("  More than one quota covers that path; the one for your "
                     "own group is the one that will bite.")
    return lines


# -- asking ------------------------------------------------------------------

class Asker:
    """Prompts, or silence when there is nobody to answer."""

    def __init__(self, interactive: bool, out=None):
        self.interactive = interactive
        #: Resolved when used, not when this module was imported, so that
        #: anything redirecting stderr -- a test, a caller capturing a
        #: transcript -- actually catches it.
        self._out = out

    @property
    def out(self):
        return self._out if self._out is not None else sys.stderr

    def say(self, text: str = "") -> None:
        print(text, file=self.out)

    def confirm(self, question: str, default: bool = False) -> bool:
        """Yes or no, defaulting to no.

        Defaults to no because every caller of this is about to install
        something: minutes of work, thousands of files, and a filesystem
        that may be nearly full. Enter should not start that.
        """
        if not self.interactive:
            return default
        suffix = "[y/N]" if not default else "[Y/n]"
        while True:
            try:
                answer = input(f"  {question} {suffix}: ").strip().lower()
            except EOFError:
                return default
            if not answer:
                return default
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False

    def ask(self, question: str, default: Optional[str] = None,
            choices: Optional[List[str]] = None,
            labels: Optional[List[str]] = None,
            check: Optional[Callable[[str], Optional[str]]] = None) -> Optional[str]:
        """Ask one question. `labels` shows something other than the value.

        The split matters where the value is a path and the useful thing
        to show beside it is what will happen to that path -- used, or
        built. Without it the annotation would end up in the answer.
        """
        # Nobody to answer: take the default without printing a question
        # that was never asked, which in a job log reads as a prompt that
        # went unanswered.
        if not self.interactive:
            return default

        blank = default if default else "blank to skip"
        if choices:
            self.say(f"\n{question}")
            for n, choice in enumerate(labels or choices, 1):
                self.say(f"  {n}) {choice}")
            prompt = f"  number, or type one [{blank}]: "
        else:
            prompt = f"\n{question}\n  [{blank}]: "

        while True:
            try:
                answer = input(prompt).strip()
            except EOFError:
                return default
            if not answer:
                return default
            if choices and answer.isdigit() and 1 <= int(answer) <= len(choices):
                answer = choices[int(answer) - 1]
            complaint = check(answer) if check else None
            if complaint is None:
                return answer
            self.say(f"  {complaint}")


#: Roughly what a virtualenv costs in files. Worth saying out loud before
#: building one: the quota that stops work here is the file count, and a
#: venv is tens of thousands of small files on a filesystem that may be
#: measured in hundreds of thousands.
VENV_INODE_ESTIMATE = 15_000


@dataclass
class Plan:
    """Commands to run, shown in full before any of them is run.

    A wizard that installs things has to be legible: the person approving
    should be able to read exactly what will happen, run it themselves
    instead if they would rather, and recognise it afterwards in their
    shell history.
    """

    title: str
    commands: List[str]
    note: str = ""

    def as_shell(self) -> str:
        return "\n".join(self.commands)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _has_modules() -> bool:
    from ln3d_pipeline.connectors.base import has_module_system
    return has_module_system()


def venv_plan(path: Path) -> Plan:
    """How to build the virtualenv every job sources.

    Two recipes, because RDKit decides which. On an Alliance cluster the
    wheelhouse's rdkit wheel is a deliberate dummy that refuses to install
    -- RDKit comes from a module, and the module has to be loaded *before*
    the virtualenv is created, because that is when its presence is baked
    in. Everywhere else RDKit is an ordinary wheel and none of this
    applies. Both are docs/environment.md's recipe, not a new one.
    """
    path = Path(path).expanduser()
    requirements = _repo_root() / "requirements.txt"
    if _has_modules():
        settings = _settings()
        modules = " ".join(settings.MODULES) if settings else "python/3.11.5 rdkit"
        return Plan(
            title=f"Build the virtualenv at {path}",
            commands=[
                f"module load {modules}",
                f"virtualenv --no-download {path}",
                f"source {path}/bin/activate",
                "pip install --no-index --upgrade pip",
                f"pip install --no-index -r {requirements}",
                "pip install --no-index boltz",
            ],
            note=("RDKit comes from the module, not from pip, and must be "
                  "loaded before the virtualenv is created. The boltz line "
                  "is the long one -- it pulls in torch."),
        )
    return Plan(
        title=f"Build the virtualenv at {path}",
        commands=[
            f"{sys.executable} -m venv {path}",
            f"{path}/bin/pip install --upgrade pip",
            f"{path}/bin/pip install -r {requirements}",
            f"{path}/bin/pip install 'rdkit>=2024.03'",
        ],
        note=("No module system here, so RDKit installs from PyPI like "
              "everything else. Boltz is left out: it is a large, "
              "GPU-side install -- see docs/environment.md."),
    )


def is_virtualenv(path: Path) -> bool:
    """Whether something that can be sourced is already there."""
    path = Path(path).expanduser()
    return (path / "bin" / "activate").is_file()


#: Fallback for when the settings cannot be read at all. `ln3dp-init
#: --force` is the command someone reaches for *because* their config
#: file is broken, so nothing on its path may depend on that file being
#: readable. Matches cluster_settings' committed VENV_PATH.
FALLBACK_VENV = "~/envs/drugbank-in-3d"


def _settings():
    """cluster_settings, or None if the config file cannot be read."""
    try:
        from ln3d_pipeline.config import cluster_settings
        return cluster_settings
    except sources.ConfigError:
        return None


def default_venv_path() -> Path:
    """Where to build one, if there is nothing to use.

    The committed `VENV_PATH` default, so that the suggestion and the
    placeholder it would replace are the same path rather than two
    opinions about where a virtualenv belongs.
    """
    settings = _settings()
    value = settings.VENV_PATH if settings else FALLBACK_VENV
    return Path(value).expanduser()


#: Where a virtualenv conventionally lives, relative to home. Bounded on
#: purpose: these are globs over a networked filesystem, and an unbounded
#: walk of a home directory is not something a setup command should do.
#: `projects/*/*/envs/*` rather than `projects/*/$USER/envs/*` because on
#: a cluster the group's directory is often named for whoever set it up,
#: not for the person running this -- which is exactly the case that made
#: the first version of this report "none found" on a machine with six.
VENV_SEARCH = ("envs/*", "venvs/*", ".venvs/*", "projects/*/*/envs/*")

#: What tells a virtualenv apart from any other: it has been used for this
#: work. Checked as a path rather than by running its interpreter, which
#: would mean a subprocess per candidate.
SET_UP_MARKERS = ("boltz", "ln3d_pipeline")


def looks_set_up(path: Path) -> bool:
    """Whether this virtualenv already has the pipeline's own stack."""
    return any(list(path.glob(f"lib/python*/site-packages/{marker}"))
               for marker in SET_UP_MARKERS)


def tool_venvs() -> set:
    """The per-tool virtualenvs, which are never the answer to this.

    HADDOCK3, proABC-2, AlphaFold2 and colabfold each have one *because*
    they cannot share an interpreter with Boltz-2 -- numpy 2 against
    1.26, jax against torch. Offering `~/envs/haddock3` as the virtualenv
    every job sources would be offering the one choice guaranteed to
    break the GPU stage, so they are filtered out by the settings that
    name them rather than by guessing from the directory name.
    """
    settings = _settings()
    if settings is None:
        return set()
    return {
        Path(getattr(settings, name)).expanduser().resolve()
        for name in ("HADDOCK3_VENV", "PROABC2_VENV", "ALPHAFOLD2_VENV",
                     "MSA_MMSEQS2_VENV")
    }


def search_locations() -> List[str]:
    """Where `existing_venvs` looks, for saying so when it finds nothing."""
    return ["the active virtualenv", "the configured venv_path"] + [
        f"~/{pattern}" for pattern in VENV_SEARCH]


def existing_venvs(limit: int = 6) -> List[Path]:
    """Virtualenvs on this machine that could be the one to use.

    Ordered by how likely each is to be meant: the one being stood in,
    then whatever the settings already name, then any found lying around
    -- with the ones that already carry this pipeline's stack ahead of the
    ones that do not, since an empty virtualenv called `envs/haddock3` is
    not the answer to this question.

    Looking only at `$VIRTUAL_ENV` and the configured path, as this first
    did, is close to circular: the configured path pointing at the right
    virtualenv is the thing being established. Run without activating one,
    it reported nothing on a machine with six.
    """
    candidates: List[Path] = []

    # `sys.prefix` as well as the variable: running the virtualenv's own
    # interpreter directly, as a console script does, sets no VIRTUAL_ENV.
    if sys.prefix != sys.base_prefix:
        candidates.append(Path(sys.prefix))
    active = os.environ.get("VIRTUAL_ENV")
    if active:
        candidates.append(Path(active))
    candidates.append(default_venv_path())

    home = Path.home()
    discovered = []
    for pattern in VENV_SEARCH:
        discovered.extend(sorted(home.glob(pattern)))
    for root in (_repo_root() / ".venv", _repo_root() / "venv"):
        discovered.append(root)

    excluded = tool_venvs()
    certain, ready, bare, seen = [], [], [], set()
    for path, known in [(p, True) for p in candidates] + \
                       [(p, False) for p in discovered]:
        resolved = path.expanduser()
        if not is_virtualenv(resolved):
            continue
        # Deduplicated by where it really is, displayed by how it was
        # found: on a cluster the same virtualenv is reachable as both
        # ~/projects/<group>/<user>/envs/x and /project/<id>/<user>/envs/x,
        # and listing it twice makes the person wonder what the difference
        # is. There is none.
        identity = resolved.resolve()
        if identity in seen or identity in excluded:
            continue
        seen.add(identity)
        if known:
            certain.append(resolved)
        elif looks_set_up(resolved):
            ready.append(resolved)
        else:
            bare.append(resolved)
    return (certain + ready + bare)[:limit]


def ask_for_venv(args, asker: "Asker") -> Optional[str]:
    """Which virtualenv every job should source.

    Shaped by what is actually here, because the useful question differs:
    with one already built it is "this one?", and with none it is "shall I
    build one, and where?". It used to be neither -- it asked for a path
    and said the path must already exist, which stopped being true once
    this command could build one, and left blank meaning "configure no
    virtualenv at all" while reading as "never mind".
    """
    if args.venv_path:
        return args.venv_path

    found = existing_venvs()
    suggested = str(default_venv_path())
    choices = [str(path) for path in found]
    labels = [
        f"{path}   (exists"
        + (", has the pipeline's packages" if looks_set_up(path) else "")
        + " -- use it)"
        for path in found
    ]
    if suggested not in choices:
        choices.append(suggested)
        labels.append(f"{suggested}   (not there yet -- offer to build it)")

    question = ("Which virtualenv should every job source?\n"
                "  Pick a number, or type any path. One that is not there yet,\n"
                "  this command will offer to build for you.")
    if not found:
        # Say where it looked. "None found" from a search of two places
        # reads as "you have none", which is a different claim.
        question += "\n  Found none in: " + ", ".join(search_locations()) + "."

    return asker.ask(question, default=choices[0], choices=choices,
                     labels=labels)


def missing_extras() -> List[str]:
    """pyproject extras that would fix something `ln3dp-doctor` reports.

    Only the extras: a connector that needs a virtualenv of its own, a
    container, or a 3.8 GB download is not something to install behind one
    `y`, and `ln3dp-doctor` prints those commands in full instead.
    """
    from ln3d_pipeline import doctor
    from ln3d_pipeline.connectors import all_connectors, distribution_version

    wanted = set()
    for connector in all_connectors():
        extra = getattr(connector, "extra", "")
        if extra and not connector.availability().installed:
            wanted.add(extra)
    for extra, distributions, _ in doctor.FEATURES:
        if any(distribution_version(d) is None for d in distributions):
            wanted.add(extra)
    return sorted(wanted)


def extras_plan(extras: List[str], venv: Optional[Path] = None) -> Plan:
    """Install the optional extras, into the project's venv if there is one."""
    pip = f"{venv}/bin/pip" if venv else f"{sys.executable} -m pip"
    return Plan(
        title=f"Install the optional extras: {', '.join(extras)}",
        commands=[f"{pip} install 'ln3d-pipeline[{','.join(extras)}]'"],
        note=("These are ordinary PyPI packages. Everything else "
              "`ln3dp-doctor` lists needs a virtualenv of its own, a "
              "container, or a multi-gigabyte download, so it prints those "
              "commands rather than running them."),
    )


def execute(plan: Plan, asker: "Asker") -> bool:
    """Run a plan in a login shell, with its output going to the screen.

    A login shell because `module` is a shell function that exists only
    where the profile has defined it, and unredirected because these take
    minutes and silence for minutes is indistinguishable from a hang.
    """
    asker.say(f"\nRunning: {plan.title}")
    script = "set -euo pipefail\n" + plan.as_shell()
    done = subprocess.run(["bash", "-lc", script])
    if done.returncode == 0:
        asker.say(f"  done: {plan.title}")
        return True
    asker.say(f"  !! failed ({done.returncode}). The commands above are the "
              f"whole recipe -- run them by hand to see where it stops.")
    return False


def _looks_like_mail(value: str) -> Optional[str]:
    if "@" not in value or value.startswith("@") or value.endswith("@"):
        return f"{value!r} is not an email address. Slurm mails failures here."
    return None


def _looks_like_account(value: str) -> Optional[str]:
    if " " in value:
        return "an account name has no spaces in it"
    return None


# -- the wizard ---------------------------------------------------------------

def detect() -> List[Finding]:
    return scheduler_findings() + module_findings() + meta_farm_findings()


def collect(args, asker: Asker) -> dict:
    """The four questions, with whatever the flags already answered.

    Two of them are Slurm's, and a machine with no Slurm is not asked them:
    with no scheduler a run uses the local executor, which charges nothing
    to an account and mails nobody. A flag still wins -- somebody writing a
    config here for a cluster gets what they typed.
    """
    values = {}
    has_scheduler = bool(shutil.which("sbatch"))
    if not has_scheduler and not (args.account or args.mail_user):
        asker.say("\nNo Slurm here, so runs will use the local executor: there is no\n"
                  "  account to charge and nobody to mail, and neither is asked.")

    # Neither of these gets a default, deliberately, even though a list of
    # accounts is right there. Offering accounts[0] means Enter charges
    # somebody else's allocation, and offering a guessed address means
    # failures mail a stranger. A placeholder that `ln3dp-doctor` reports
    # loudly is better than a plausible value nobody chose -- which is the
    # failure this whole phase is about.
    account = args.account
    if not account and has_scheduler:
        accounts = slurm_accounts()
        account = asker.ask(
            "Which account should jobs be charged to?"
            + (" A GPU job must go to a _gpu account." if accounts else ""),
            choices=accounts or None, check=_looks_like_account)
    if account:
        values["slurm_account"] = account

    mail = args.mail_user
    if not mail and has_scheduler:
        mail = asker.ask(
            "Email address for job notifications.\n"
            "  Slurm mails this address when a job in a run fails or finishes\n"
            "  (it becomes sbatch's --mail-user). Yours, not a shared list.",
            check=_looks_like_mail)
    if mail:
        values["mail_user"] = mail

    # Scratch where there is one; a laptop has no ~/scratch.
    scratch = Path("~/scratch").expanduser()
    default_root = (scratch if scratch.is_dir() else Path.home()) / "ln3dp-runs"
    runs_root = args.runs_root or asker.ask(
        "Where should per-run working directories go?\n"
        "  Large, regenerable and not worth backing up -- on a cluster,\n"
        "  scratch rather than project.",
        default=str(default_root))
    if runs_root:
        values["runs_root"] = str(Path(runs_root).expanduser())
        asker.say("\nWhat that filesystem has left")
        for line in quota_lines(Path(runs_root)):
            asker.say(line)

    venv = ask_for_venv(args, asker)
    if venv:
        values["venv_path"] = venv

    # Not a question: a fact about the machine. The committed module list is
    # an Alliance cluster's, and every stage runs `module load` on it; where
    # there is no module system that line fails before anything else runs,
    # with "module: command not found" naming nothing a newcomer would
    # recognise. Written explicitly so the file says why.
    if not _has_modules():
        values["modules"] = []
        values["msa_modules"] = []
        asker.say("\nNo module system here, so no stage will run `module load`:\n"
                  "  modules = [] and msa_modules = []. Put the tools on PATH instead.")

    return values


def offer_to_build_venv(venv: Optional[str], asker: Asker,
                        approved: bool = False, rebuild: bool = False) -> bool:
    """Offer to build the virtualenv, if it is not there already.

    Shown in full and refused by default. It is minutes of work and tens
    of thousands of files, and on a filesystem that may be nearly full
    that is not something to start on a stray keypress.

    Rebuilding one that exists is deliberate rather than offered: it
    deletes a directory somebody may be using, so it takes a flag *and* a
    confirmation naming the path.
    """
    if not venv:
        return False
    path = Path(venv).expanduser()

    if is_virtualenv(path):
        if not rebuild:
            asker.say(f"\n{path} already exists, so there is nothing to build."
                      f"\n  Pass --rebuild-venv to delete and rebuild it.")
            return False
        asker.say(f"\n--rebuild-venv: this DELETES {path} and builds it again."
                  f"\n  Anything else using that virtualenv stops working.")
        if not asker.confirm(f"Delete {path} and rebuild?"):
            asker.say("  Left alone.")
            return False
        shutil.rmtree(path)
        asker.say(f"  Removed {path}")
    elif path.exists():
        asker.say(f"\n{path} exists but is not a virtualenv. Leaving it alone;"
                  f"\n  choose another path, or remove it yourself first.")
        return False
    else:
        asker.say(f"\n{path} does not exist yet, and every stage sources it.")
    plan = venv_plan(path)
    asker.say(f"\n  {plan.title}:")
    for command in plan.commands:
        asker.say(f"    {command}")
    if plan.note:
        asker.say(f"  {plan.note}")

    quotas = quotas_for(path.parent if path.parent.exists() else Path.home())
    if quotas:
        asker.say(f"  It is roughly {VENV_INODE_ESTIMATE:,} files. "
                  f"Where it would go: {quotas[0]}")

    if not (approved or asker.confirm("Build it now?")):
        asker.say("  Left for you to run. Nothing was installed.")
        return False
    return execute(plan, asker)


def offer_to_install_extras(venv: Optional[str], asker: Asker,
                            approved: bool = False) -> bool:
    """Offer the optional PyPI extras, into the project's venv if it exists."""
    try:
        extras = missing_extras()
    except Exception as exc:          # a probe, not a dependency
        asker.say(f"\n  Could not work out which extras are missing: {exc}")
        return False
    if not extras:
        return False

    path = Path(venv).expanduser() if venv else None
    plan = extras_plan(extras, path if path and path.is_dir() else None)
    asker.say(f"\n  {plan.title}:")
    for command in plan.commands:
        asker.say(f"    {command}")
    asker.say(f"  {plan.note}")

    if not (approved or asker.confirm("Install them now?")):
        asker.say("  Left for you to run.")
        return False
    return execute(plan, asker)


def compose(values: dict, every_setting: bool = False) -> str:
    """The file to write, with a header saying what it is."""
    if every_setting:
        complete = sources.as_config_values()
        complete.update(values)
        values = complete
    header = (
        "Ln3DP settings, written by `ln3dp-init`.\n"
        "\n"
        "Edit freely; it is read fresh by every command. A setting not named\n"
        "here uses the committed default, which is deliberate -- a later\n"
        "version that improves one improves it for you too.\n"
        "\n"
        "Precedence, highest first:\n"
        "  a command-line flag\n"
        "  an environment variable (LN3DP_SLURM_ACCOUNT, and so on)\n"
        "  $LN3DP_CONFIG, which REPLACES this file rather than adding to it\n"
        "  .ln3dp.toml beside the clone\n"
        "  this file\n"
        "  the committed default\n"
        "\n"
        "`ln3dp-doctor` prints every setting with where its value came from.\n"
        "Do not put secrets here: the database password is read from\n"
        "LN3DP_DB_PASSWORD, or a file named by LN3DP_DB_PASSWORD_FILE.\n"
    )
    return sources.to_toml(values, header=header)


def run_doctor(written: Optional[Path] = None) -> int:
    """A fresh process, deliberately.

    This one has already resolved its settings, and `cluster_settings`
    binds them as module constants at import, so nothing in here can see
    the file that was just written. A subprocess can, and it is also what
    the user will run tomorrow.

    A file written to its usual place is picked up by that subprocess on
    its own, and letting it resolve normally shows what a command will
    really do here. A file written anywhere else would not be, so it is
    named explicitly -- otherwise the check at the end of `init` would
    report on a deployment that does not include what `init` just wrote.
    """
    env = dict(os.environ)
    if written is not None and written != sources.user_config_path():
        env[sources.CONFIG_PATH_VARIABLE] = str(written)
    return subprocess.run(
        [sys.executable, "-m", "ln3d_pipeline.doctor"], env=env).returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Set up an Ln3DP deployment and write its config file.")
    parser.add_argument("--account", help="Slurm account to charge jobs to")
    parser.add_argument("--mail-user", help="where Slurm mails job failures")
    parser.add_argument("--runs-root", help="where per-run directories go")
    parser.add_argument("--venv-path", help="virtualenv every job sources")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="write here instead of ~/.config/ln3dp/config.toml")
    parser.add_argument(
        "--all", action="store_true",
        help="write every setting, not only the ones asked about")
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing file")
    parser.add_argument(
        "--non-interactive", action="store_true",
        help="ask nothing; use the flags and defaults (for scripts and tests)")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the file instead of writing it")
    parser.add_argument(
        "--no-doctor", action="store_true",
        help="skip the environment check at the end")
    parser.add_argument(
        "--no-install", action="store_true",
        help="only write the config; never offer to build or install anything")
    parser.add_argument(
        "--yes", action="store_true",
        help="approve the virtualenv build and the optional extras in advance")
    parser.add_argument(
        "--rebuild-venv", action="store_true",
        help="delete the chosen virtualenv and build it again (asks first)")
    args = parser.parse_args(argv)

    asker = Asker(interactive=not args.non_interactive)
    destination = args.output or sources.user_config_path()

    # Before the questions, not after them. Refusing to write at the end
    # means four answers were collected and thrown away, and the person
    # has to retype them all to find out whether anything else was wrong.
    if destination.exists() and not args.force and not args.dry_run:
        asker.say(f"{destination} already exists.\n"
                  f"  --force replaces it, --output writes elsewhere, and\n"
                  f"  --dry-run prints what would be written without asking.\n"
                  f"  `ln3dp-doctor` shows what the existing one resolves to.")
        return 1

    asker.say("Setting up Ln3DP\n")
    asker.say("What is on this machine")
    # Once: each of these shells out, and one of them asks Lmod.
    findings = detect()
    width = max(len(f.name) for f in findings)
    for finding in findings:
        asker.say(f"  {finding.name:<{width}}  {finding.status}"
                  + (f"  {finding.detail}" if finding.detail else ""))

    values = collect(args, asker)
    if not values:
        asker.say("\nNothing to write: no answers given.")
        return 1

    written = compose(values, every_setting=args.all)

    if args.dry_run:
        print(written, end="")
        return 0

    if destination.exists() and not args.force:
        asker.say(f"\n{destination} already exists. Pass --force to replace it, "
                  f"or --output to write elsewhere.")
        return 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(written)
    asker.say(f"\nWrote {destination}")
    for key in sorted(values):
        asker.say(f"  {key} = {values[key]}")

    # LN3DP_CONFIG replaces the ambient config files rather than merging
    # with them, so one already exported means nothing will read what was
    # just written. That is the documented precedence behaving correctly,
    # and it is also precisely the silent shadowing this project keeps
    # finding, so it gets said rather than left to be discovered.
    shadowing = os.environ.get(sources.CONFIG_PATH_VARIABLE)
    if shadowing and Path(shadowing).expanduser() != destination:
        asker.say(
            f"\n  !! {sources.CONFIG_PATH_VARIABLE} is set to {shadowing}, which\n"
            f"     replaces this file rather than adding to it, so nothing will\n"
            f"     read what was just written until you unset it.")

    # After the config is written, so that a build which fails does not
    # also lose the answers that were just given.
    if not args.no_install:
        offer_to_build_venv(values.get("venv_path"), asker,
                            approved=args.yes, rebuild=args.rebuild_venv)
        offer_to_install_extras(values.get("venv_path"), asker,
                                approved=args.yes)

    if args.no_doctor:
        return 0
    asker.say("\nChecking what works here:\n")
    return run_doctor(destination)


if __name__ == "__main__":
    sys.exit(main())
