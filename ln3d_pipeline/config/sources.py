"""
Where a setting's value comes from, and in what order.

`cluster_settings.py` holds *what* the settings are and why each default is
what it is. This holds the one rule for *how* a value is arrived at:

    command-line flag  >  environment  >  config file  >  committed default

A flag beats everything because it is the most deliberate thing a person can
do, and the environment beats a file because it is how a single job or a
single shell says "not this time" without editing anything. The committed
defaults stay honest placeholders, so a fresh clone is still a correct
template rather than a copy of one site's account name.

(Flags are handled by each command's own argparse and never reach here; this
module covers the lower three.)

## Why a file at all

Until now a deployment meant exporting several `LN3DP_*` variables and
editing `RUNS_ROOT` in a tracked Python file -- which then showed as a dirty
working tree for the rest of the session. Worse, the environment layer had
grown one variable at a time as each was needed, so **19 of 50 settings had
no override at all** and there was no way to tell which without reading the
module. A file subsumes the lot in one pass.

## Where it looks

Two files are read when nothing says otherwise, merged key by key, the
second beating the first:

1. `~/.config/ln3dp/config.toml` (or `$XDG_CONFIG_HOME`) -- per user, and
   what `ln3dp init` writes.
2. `.ln3dp.toml` beside the clone -- settings that belong to this checkout
   rather than to the person.

Merged rather than first-wins, so a project file can override one value
without having to restate the rest.

**`$LN3DP_CONFIG` replaces both of them.** It is the escape hatch for one
job, one test, one deployment that keeps its settings elsewhere, and all
three of those want the same thing: a file that means the same on any
machine. Merging it on top of the other two would make a job's settings
depend on whatever happened to be in the submitting user's home directory,
so the file would describe the run without determining it. Replacing them
means the file plus the committed defaults *is* the configuration, which is
what makes it portable, reproducible, and usable to give the test suite a
known state.

The cost of that choice is a sparse `$LN3DP_CONFIG` file: a key it does not
mention falls back to a committed default rather than to the user's own
value. `ln3dp-doctor` therefore reports every setting still at its committed
default, loudly, because a value nobody chose is this project's least
favourite kind of failure. For the same reason a `$LN3DP_CONFIG` that names
a file which does not exist is an error, where a missing ambient file is
simply nothing: a typo in that path must not look like a working run.

The one-knob case -- everything as usual but two cores instead of fourteen
-- is what the environment is for, and it still beats every file:

    LN3DP_CPUS_PER_TASK=2 LN3DP_MEM_PER_TASK=16G bin/submit_pipeline.sh ...

## Keys

Flat, and the lower-case of the setting's own name:

    slurm_account = "def-someone"
    max_protein_length = 1000
    modules = ["python/3.11.5", "gcc"]

One rule, no table nesting to remember, and `ln3dp-doctor` can print the
mapping because it is the identity.

**An unknown key is an error**, with the nearest real key suggested. A
typo'd `max_protien_length` that silently does nothing leaves the run using
a value nobody chose. **A key of the wrong type is an error too**, for the
same reason and named the same way: TOML is typed, so `max_protein_length =
"lots"` is a mistake the file can be held to rather than a string that
surfaces as a traceback somewhere unrelated.

## The registry

Every `setting()` call registers itself: name, value, where the value came
from, the committed default, and whether that default is a placeholder.
Three later things read that registry rather than maintaining their own
list of what exists -- `ln3dp-doctor`'s settings report, `ln3dp init`'s
prompts, and the unknown-key check, which needs to know every real key.
"""

import os
import sys

if sys.version_info < (3, 11):
    # Before `import tomllib`, so this says what to do rather than
    # "No module named 'tomllib'". It matters here and not elsewhere
    # because the stage scripts run `python3 -m ln3d_pipeline.print_settings`
    # *before* their `module load` line -- deliberately, since nothing
    # before it needs the venv -- so this import runs under whatever
    # python3 the site provides, which is not always a recent one.
    raise RuntimeError(
        f"Ln3DP needs Python 3.11 or newer; this is "
        f"{sys.version_info.major}.{sys.version_info.minor} at "
        f"{sys.executable}. Settings are read with tomllib, which is in "
        f"the standard library from 3.11. On a cluster, `module load "
        f"python/3.11.5` first; elsewhere, run Ln3DP with a newer "
        f"interpreter."
    )

import tomllib
from dataclasses import dataclass
from difflib import get_close_matches
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

#: Prefix for the environment form of every setting. `SLURM_ACCOUNT` is
#: `LN3DP_SLURM_ACCOUNT`, except where a shorter name was already published
#: -- see `setting(env=...)`.
ENV_PREFIX = "LN3DP_"

#: Names the file that replaces the two ambient ones.
CONFIG_PATH_VARIABLE = ENV_PREFIX + "CONFIG"

#: Name of the per-clone file. The leading dot matches the convention for a
#: file that belongs to a directory rather than to a person.
PROJECT_FILENAME = ".ln3dp.toml"

#: Within `$XDG_CONFIG_HOME` or `~/.config`.
USER_CONFIG_RELATIVE = Path("ln3dp") / "config.toml"

#: The clone this module is part of. Deliberately *not* `Path.cwd()`: farm
#: jobs run with the working directory inside a per-case directory on
#: scratch (see meta_farm_integration's job template, which does `cd
#: {working_dir_prefix}$ID`), so a cwd-relative project file would apply on
#: the login node at submit time and silently not apply inside the farm.
#: Anchoring to the clone makes "beside the clone" true everywhere.
#: cluster_settings.PROJECT_ROOT is the same path by the same arithmetic;
#: it cannot be imported from there without a cycle, since that module
#: reads its settings through this one.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Secrets, which the environment carries and a file must not. A config
#: file is readable, copied between machines, pasted into tickets and
#: committed by accident; `ln3d_pipeline.parsers` therefore reads the
#: database password from `LN3DP_DB_PASSWORD` or, better, from a file only
#: the user can read. Refused by name rather than left to the unknown-key
#: check, so the message says why instead of suggesting a spelling.
REFUSED_KEYS = {
    "db_password": (
        "a password must not live in a config file; export LN3DP_DB_PASSWORD, "
        "or point LN3DP_DB_PASSWORD_FILE at a chmod-600 file"
    ),
    "db_password_file": (
        "export LN3DP_DB_PASSWORD_FILE instead; keeping the path in a shared "
        "config file advertises where the password is"
    ),
}


class ConfigError(RuntimeError):
    """The config file exists and cannot be used as written."""


class Source(Enum):
    """Which layer supplied a value. Ordered high to low."""

    ENVIRONMENT = "environment"
    FILE = "config file"
    DEFAULT = "committed default"


@dataclass(frozen=True)
class Resolved:
    """One setting, its value, and where that value came from.

    Value and provenance travel together because every consumer wants both:
    `ln3dp-doctor` prints where a value came from, and `ln3dp init` has to
    know whether it would be shadowing something set elsewhere.
    """

    name: str
    value: Any
    source: Source
    default: Any
    env: str
    placeholder: bool = False
    description: str = ""
    path: Optional[Path] = None
    #: Kept so that `reload()` can resolve this setting again exactly as it
    #: was declared, rather than losing an irregular conversion.
    cast: Optional[Callable] = None

    @property
    def key(self) -> str:
        """Its name in a config file."""
        return self.name.lower()

    @property
    def origin(self) -> str:
        """Human-readable provenance, naming the file in full.

        Right when it is said once -- in a sentence, or about one setting.
        """
        if self.source is Source.ENVIRONMENT:
            return f"environment ({self.env})"
        if self.source is Source.FILE:
            return f"config file ({self.path})"
        return "committed default"

    @property
    def origin_brief(self) -> str:
        """The same, for a column or a trailing comment.

        Said once per setting, a full path is noise and pushes everything
        after it off the screen, so the file is named by its own name and
        the full paths are given once by whatever is doing the listing.
        One property rather than one per caller, because two renderings of
        the same fact drift.
        """
        if self.source is Source.FILE:
            return f"config file ({self.path.name})"
        return self.origin

    @property
    def unset(self) -> bool:
        """A placeholder nobody has replaced.

        Not merely "came from the default": most defaults are considered
        values that a deployment should keep. This is the narrower case of a
        committed stand-in -- `your-slurm-account` -- that no real run can
        use, which is why it fails `ln3dp-doctor --strict` where an ordinary
        default does not.
        """
        return self.placeholder and self.source is Source.DEFAULT


def user_config_path() -> Path:
    """Where `ln3dp init` writes, and where this looks first."""
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / USER_CONFIG_RELATIVE


def explicit_config_path() -> Optional[Path]:
    """The file named by `$LN3DP_CONFIG`, if any."""
    named = os.environ.get(CONFIG_PATH_VARIABLE)
    return Path(named).expanduser() if named else None


def candidate_paths() -> List[Path]:
    """Every file that may contribute, **lowest precedence first**.

    Returned in merge order rather than in precedence order, because that is
    the order they are applied in and reading it the other way round is how
    a precedence bug gets written.
    """
    explicit = explicit_config_path()
    if explicit is not None:
        return [explicit]
    return [user_config_path(), PROJECT_ROOT / PROJECT_FILENAME]


def _read(path: Path, required: bool = False) -> Dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        if required:
            raise ConfigError(
                f"{CONFIG_PATH_VARIABLE} names {path}, which does not exist. "
                f"It replaces the usual config files rather than adding to "
                f"them, so a typo here would silently run on committed "
                f"defaults."
            ) from None
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"{path} could not be read: {exc}") from exc


def _shape(default: Any) -> str:
    """What a file is expected to supply for this setting, in words."""
    if isinstance(default, bool):
        return "true or false"
    if isinstance(default, int):
        return "a whole number"
    if isinstance(default, Path):
        return "a path, as a string"
    if isinstance(default, (list, tuple)):
        return "an array of strings"
    return "a string"


def _from_file(key: str, value: Any, default: Any, path: Path) -> Any:
    """A file's value, checked against the shape of the committed default.

    TOML is typed, so this is a check rather than a parse. The file said
    `max_protein_length = "lots"` and meant a number; saying so here names
    the file and the key, where letting it through means a traceback from
    somewhere unrelated or, worse, no error at all.
    """
    def refuse(got: str) -> ConfigError:
        return ConfigError(
            f"{path}: {key} should be {_shape(default)}, not {got} ({value!r})"
        )

    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise refuse("a " + type(value).__name__)
        return value
    if isinstance(default, int):
        # bool is an int in Python, so it has to be excluded explicitly or
        # `cpus_per_task = true` would resolve to 1.
        if isinstance(value, bool) or not isinstance(value, int):
            raise refuse("a " + type(value).__name__)
        return value
    if isinstance(default, Path):
        if not isinstance(value, str):
            raise refuse("a " + type(value).__name__)
        return Path(value).expanduser()
    if isinstance(default, (list, tuple)):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise refuse("a " + type(value).__name__)
        return value
    if default is None:
        return value
    if not isinstance(value, str):
        raise refuse("a " + type(value).__name__)
    return value


def _from_text(text: str, default: Any, where: str) -> Any:
    """An environment variable's string, given the shape of the default.

    The cast is derived rather than declared: a setting whose default is
    `14` wants an int from the environment and nothing else needs saying.
    `setting(cast=...)` stays for the few that are genuinely irregular.
    """
    try:
        if isinstance(default, bool):
            return as_bool(text)
        if isinstance(default, int):
            return int(text)
        if isinstance(default, Path):
            return Path(text).expanduser()
        if isinstance(default, (list, tuple)):
            return as_list(text)
    except ValueError as exc:
        raise ConfigError(f"{where} should be {_shape(default)}: {text!r}") from exc
    return text


class Settings:
    """The merged config files, and which file each value came from."""

    def __init__(self, paths: Optional[Sequence[Path]] = None):
        self.values: Dict[str, Any] = {}
        self.source: Dict[str, Path] = {}
        #: Files that existed and contributed something, in merge order.
        self.files: List[Path] = []

        if paths is None:
            chosen = candidate_paths()
            required = explicit_config_path() is not None
        else:
            chosen = [Path(p) for p in paths]
            required = False

        for path in chosen:
            data = _read(path, required=required)
            if not data:
                continue
            self._check(path, data)
            self.files.append(path)
            for key, value in data.items():
                self.values[key.lower()] = value
                self.source[key.lower()] = path

    @staticmethod
    def _check(path: Path, data: Dict[str, Any]) -> None:
        if any(isinstance(value, dict) for value in data.values()):
            raise ConfigError(
                f"{path} uses TOML tables; ln3dp config is flat -- every key is "
                f'the lower-case name of a setting, e.g. slurm_account = "..."'
            )
        for key in data:
            reason = REFUSED_KEYS.get(key.lower())
            if reason:
                raise ConfigError(f"{path}: {key} must not be set here -- {reason}")

    def resolve(
        self,
        name: str,
        default: Any,
        cast: Optional[Callable] = None,
        env: Optional[str] = None,
        placeholder: bool = False,
        description: str = "",
    ) -> Resolved:
        """This setting's value and provenance, by the module's one rule.

        The single place the precedence is implemented. `setting()` wants
        the value and `ln3dp-doctor` wants the provenance, and two functions
        working it out separately would eventually disagree.
        """
        key = name.lower()
        variable = env or f"{ENV_PREFIX}{name}"
        common = dict(
            name=name, default=default, env=variable, cast=cast,
            placeholder=placeholder, description=description,
        )

        from_env = os.environ.get(variable)
        if from_env is not None:
            # An empty string is a deliberate value, not an absence:
            # LN3DP_MSA_MODULES="" is the documented way to load no modules.
            value = cast(from_env) if cast else _from_text(from_env, default, variable)
            return Resolved(value=value, source=Source.ENVIRONMENT, **common)

        if key in self.values:
            path = self.source[key]
            raw = self.values[key]
            value = (
                cast(raw) if cast and isinstance(raw, str)
                else _from_file(key, raw, default, path)
            )
            return Resolved(value=value, source=Source.FILE, path=path, **common)

        return Resolved(value=default, source=Source.DEFAULT, **common)

    def unknown_keys(self, known: Iterable[str]) -> List[tuple]:
        """Keys in a file that are not settings, as (key, path) pairs."""
        recognised = {name.lower() for name in known}
        return sorted(
            (key, self.source[key])
            for key in self.values
            if key not in recognised
        )


#: The process-wide instance, built on first use rather than at import.
#:
#: Laziness matters for one caller: `ln3dp-doctor` has to *report* an
#: unusable config file, and it cannot do that if importing the module that
#: defines ConfigError is itself what raises it. Built here, the files are
#: read when the first setting is resolved -- during `cluster_settings`'s
#: import, which doctor can wrap -- rather than when this module is first
#: touched. Settings are still read once, because they describe the machine
#: rather than the run.
_SETTINGS: Optional[Settings] = None

#: Every setting declared so far, in declaration order, keyed by name.
#: Populated as a side effect of `setting()`, so `cluster_settings` stays a
#: readable list of named constants with the reasoning beside each default
#: rather than a table of metadata.
REGISTRY: Dict[str, Resolved] = {}


def current() -> Settings:
    """The config files, read on first use."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS


def reload(paths: Optional[Sequence[Path]] = None) -> Settings:
    """Re-read the files, and resolve every declared setting again.

    For tests, and for `ln3dp init`, which has to see the file it just
    wrote. Each setting is re-resolved rather than forgotten: the registry
    holds everything needed to resolve one again, and a caller who reloads
    almost never wants an empty registry. Clearing it instead looked
    tidier and was wrong -- `import cluster_settings` a second time is a
    no-op, so nothing re-registers, and whatever reads the registry next
    (`verify_keys`, `write_record`, doctor's report) finds no settings at
    all and says so confidently.

    What this does *not* update is the module-level constants in
    cluster_settings, which were bound when it was imported. That is the
    hazard its own docstring opens with, and the reason to run a fresh
    process -- `ln3dp init` ends by running `ln3dp-doctor` as one.
    """
    global _SETTINGS
    _SETTINGS = Settings(paths)
    declared = list(REGISTRY.values())
    REGISTRY.clear()
    for previous in declared:
        setting(
            previous.name, previous.default, cast=previous.cast,
            env=previous.env, placeholder=previous.placeholder,
            description=previous.description,
        )
    return _SETTINGS


def setting(
    name: str,
    default: Any,
    cast: Optional[Callable] = None,
    env: Optional[str] = None,
    placeholder: bool = False,
    description: str = "",
) -> Any:
    """Read one setting, and register it. How `cluster_settings` reads.

    `placeholder=True` marks a committed value that is a stand-in rather
    than a choice -- an account name, an email address -- so that
    `ln3dp-doctor` can say it has not been set rather than merely reporting
    it. `env=` overrides the derived variable name, for the handful of
    published short forms (`LN3DP_HADDOCK3_CPUS` for `HADDOCK3_CPUS_PER_TASK`)
    that must keep working.
    """
    resolved = current().resolve(
        name, default, cast=cast, env=env,
        placeholder=placeholder, description=description,
    )
    REGISTRY[name] = resolved
    return resolved.value


def registry() -> List[Resolved]:
    """Every setting declared, in declaration order."""
    return list(REGISTRY.values())


def from_source(source: Source) -> List[Resolved]:
    """Every setting whose value came from one layer."""
    return [r for r in REGISTRY.values() if r.source is source]


def unset_placeholders() -> List[Resolved]:
    """Placeholders nobody has replaced -- what `--strict` refuses."""
    return [r for r in REGISTRY.values() if r.unset]


def files_in_use() -> List[Path]:
    """Config files that existed and contributed, in merge order."""
    return list(current().files)


def verify_keys() -> None:
    """Raise if a config file sets something that is not a setting.

    Called by `cluster_settings` at the end of its own import, when every
    setting has been declared and the registry is therefore complete. A key
    that is not a setting had no effect, and a key that had no effect is
    indistinguishable from a setting that did not work.
    """
    leftovers = current().unknown_keys(REGISTRY)
    if not leftovers:
        return
    known = sorted(name.lower() for name in REGISTRY)
    lines = []
    for key, path in leftovers:
        near = get_close_matches(key, known, n=1)
        suggestion = f" -- did you mean {near[0]!r}?" if near else ""
        lines.append(f"  {path}: unknown setting {key!r}{suggestion}")
    raise ConfigError(
        "config file sets something that is not a setting, so it would have "
        "had no effect:\n" + "\n".join(lines)
    )


#: Spellings accepted for a boolean environment value. Both sets are listed
#: in full and nothing falls through to a default, because the whole point is
#: that an unrecognised value is a mistake rather than a third meaning.
_TRUE_WORDS = frozenset({"1", "true", "yes", "y", "on", "t"})
_FALSE_WORDS = frozenset({"0", "false", "no", "n", "off", "f", ""})


def as_bool(text: str) -> bool:
    """The environment's idea of truth. TOML has a real boolean, so this is
    only ever applied to a string that came from a variable.

    Anything outside the two lists raises. It used to return False, which
    meant a value nobody recognised was indistinguishable from a deliberate
    "off" -- and with `GENERATE_CONFORMERS` defaulting to true, that made
    `LN3DP_GENERATE_CONFORMERS=y` quietly switch a stage off and produce a
    run that was wrong rather than one that stopped.

    `_from_text` turns the ValueError into a ConfigError naming the setting,
    so the person who typed it is told which one and what they typed.
    """
    word = str(text).strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    raise ValueError(
        f"{text!r} is not a yes or a no. Use one of "
        f"{', '.join(sorted(w for w in _TRUE_WORDS if w))} "
        f"or {', '.join(sorted(w for w in _FALSE_WORDS if w))}."
    )


def as_list(text: str) -> List[str]:
    """A space-separated environment value; TOML supplies a real array."""
    return str(text).split()


def to_toml(
    values: Dict[str, Any],
    header: str = "",
    notes: Optional[Dict[str, str]] = None,
) -> str:
    """Serialise a flat mapping, for `ln3dp init` and the run record.

    Hand-rolled because the standard library reads TOML and does not write
    it, and because what has to be written here is small and flat: strings,
    integers, booleans and arrays of strings.

    `notes` adds a trailing comment to a key, which is how the run record
    carries each value's provenance without ceasing to be a config file --
    TOML ignores what follows a `#`, so a file annotated this way reads
    back as exactly the values it shows.
    """
    lines = [f"# {line}".rstrip() for line in header.splitlines()] if header else []
    if lines:
        lines.append("")

    notes = notes or {}
    rendered = {key.lower(): _render(values[key]) for key in values}
    # Align the comments on the widest assignment that is not absurd, for
    # the same reason ln3dp-doctor caps its value column: one 78-character
    # CVMFS path should not push every other comment off the screen.
    width = max(
        (len(f"{key} = {text}") for key, text in rendered.items()
         if len(f"{key} = {text}") <= COMMENT_COLUMN_CAP),
        default=0,
    )
    for key in sorted(rendered):
        assignment = f"{key} = {rendered[key]}"
        note = notes.get(key)
        lines.append(f"{assignment:<{width}}  # {note}" if note else assignment)
    return "\n".join(lines) + "\n"


#: How far a value may push the provenance comments right in a written file.
COMMENT_COLUMN_CAP = 48

#: What the per-run record is called inside a run directory. Named here
#: rather than in the stage that writes it, because reading it back is the
#: point: `LN3DP_CONFIG=<run_dir>/settings.toml` re-runs a run.
RUN_RECORD_FILENAME = "settings.toml"


def as_config_values() -> Dict[str, Any]:
    """Every declared setting as config-file keys and values.

    The values are what this process resolved, whatever they came from, so
    a file written from these restores this configuration rather than
    describing it. Used by the per-run record, and by `ln3dp init` when it
    offers to write out a complete file rather than a sparse one.
    """
    return {resolved.key: resolved.value for resolved in REGISTRY.values()}


def provenance_notes() -> Dict[str, str]:
    """Where each value came from, keyed for `to_toml(notes=...)`."""
    return {resolved.key: resolved.origin_brief for resolved in REGISTRY.values()}


def write_record(path: Path, title: str = "") -> Path:
    """Write what this process resolved, as a file that can restore it.

    A record rather than a log line, because the useful question months
    later is not "what was the account" but "run that again". Since
    `$LN3DP_CONFIG` replaces the ambient config files rather than merging
    with them, pointing it at this file reproduces these values exactly,
    on any machine and whatever the person running it keeps in their own
    home directory.

    Nothing secret can reach it: the database password is read straight
    from the environment by `ln3d_pipeline.parsers` and is not a setting,
    so it is not in the registry this is built from -- and `REFUSED_KEYS`
    stops anyone putting it in a config file to begin with.
    """
    import socket
    from datetime import datetime

    read = files_in_use()
    read_from = (
        "".join(f"Read from {path}\n" for path in read)
        if read else "No config file was read; the values below are the\n"
                     "committed defaults, or came from the environment.\n"
    )

    subject = f" for {title}" if title else ""
    header = (
        f"Ln3DP settings{subject}\n"
        f"Written {datetime.now().isoformat(timespec='seconds')} "
        f"on {socket.gethostname()}.\n"
        f"{read_from}"
        f"\n"
        f"Every setting this run resolved, and where each value came from.\n"
        f"This file is itself a config file -- re-run with\n"
        f"\n"
        f"    export LN3DP_CONFIG={path}\n"
        f"\n"
        f"and every value below is restored, because LN3DP_CONFIG replaces\n"
        f"the ambient config files rather than merging with them -- so what\n"
        f"is in your own home directory cannot change the answer. A LN3DP_*\n"
        f"variable exported in your shell still wins over this file, as it\n"
        f"did when this was written; the comments say which values that was.\n"
        f"\n"
        f"No secret can appear here: the database password is read from\n"
        f"LN3DP_DB_PASSWORD and is not a setting, so it is not among these.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_toml(as_config_values(), header=header,
                            notes=provenance_notes()))
    return path


def _render(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_quote(str(v)) for v in value) + "]"
    return _quote(str(value))


def _quote(text: str) -> str:
    """A TOML basic string. The backslash has to be escaped before the
    quote, or escaping the quote would produce a second backslash to
    escape."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
