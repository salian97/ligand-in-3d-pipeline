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

    @property
    def key(self) -> str:
        """Its name in a config file."""
        return self.name.lower()

    @property
    def origin(self) -> str:
        """Human-readable provenance, for `ln3dp-doctor` and `init`."""
        if self.source is Source.ENVIRONMENT:
            return f"environment ({self.env})"
        if self.source is Source.FILE:
            return f"config file ({self.path})"
        return "committed default"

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
            name=name, default=default, env=variable,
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
    """Re-read the files, and forget what has been registered.

    For tests, and for `ln3dp init`, which has to see its own file after
    writing it. The registry is cleared because it is rebuilt by re-importing
    whichever module declares the settings -- a caller that reloads and does
    not re-import is left with an empty registry, which `verify_keys` would
    read as "every key in the file is unknown".
    """
    global _SETTINGS
    _SETTINGS = Settings(paths)
    REGISTRY.clear()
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


def as_bool(text: str) -> bool:
    """The environment's idea of truth. TOML has a real boolean, so this is
    only ever applied to a string that came from a variable."""
    return str(text).strip().lower() in ("1", "true", "yes", "on")


def as_list(text: str) -> List[str]:
    """A space-separated environment value; TOML supplies a real array."""
    return str(text).split()


def to_toml(values: Dict[str, Any], header: str = "") -> str:
    """Serialise a flat mapping, for `ln3dp init`.

    Hand-rolled because the standard library reads TOML and does not write
    it, and because what has to be written here is small and flat: strings,
    integers, booleans and arrays of strings.
    """
    lines = [f"# {line}".rstrip() for line in header.splitlines()] if header else []
    if lines:
        lines.append("")
    for key in sorted(values):
        lines.append(f"{key.lower()} = {_render(values[key])}")
    return "\n".join(lines) + "\n"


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
