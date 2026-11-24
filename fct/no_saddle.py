"""The no-saddle record of a mean-field solve: CACHE_DIR/meanfield/no_saddle.json.

A spatial exact solve that fails at every damping of its back-off, from the prior, with a kind
that a smaller step would have cured if the saddle had merely been overshot, has reached no
saddle point (`fct.meanfield.NoSaddleError`). That is a finding about the setting under this
solver, the cold start and the back-off, not a proof that no saddle point exists: a warm start or
a continuation may reach one. The record says how it was reached, so a map of such settings can be
qualified again when the solver changes (`NO_SADDLE_REACH_VERSION`).

This module is the record's I/O and its checks: no solve, no config. `fct.meanfield` builds the
record and decides which config it must match.
"""

import json
import math
import os
import subprocess
from pathlib import Path

from fct.cache import StaleCacheError

NO_SADDLE_FILE = "no_saddle.json"
NO_SADDLE_OUTCOME = "no saddle reached from the prior by the damping back-off"
# How the solve stage looks for a saddle point: the iteration of `fct.linear_meanfield`, the
# damping back-off of `fct.meanfield.backed_off` and the cold start from the prior. Bump it with
# any change to them: a record of another version is stale (it says what an older solver could not
# reach), and the solve stage solves its setting again. Not part of any config hash.
NO_SADDLE_REACH_VERSION = 1
START_COLD = "prior (cold)"

# The keys every record carries (`fct.meanfield._no_saddle_record`), checked on reading.
REQUIRED_KEYS = frozenset(
    {
        "outcome", "kind", "message", "dampings", "margins", "min_margin", "sweeps", "config_hash",
        "reach_version", "start", "solver",
    }
)  # fmt: skip


def finite_margins(margins: list[float]) -> tuple[list[float | None], float | None]:
    """The margins as JSON can hold them, a non-finite one as None, and the smallest finite one
    (None if there is none): a NaN would otherwise make min() depend on the order."""
    kept = [m if math.isfinite(m) else None for m in margins]
    finite = [m for m in kept if m is not None]
    return kept, min(finite) if finite else None


def read_record(path: Path) -> dict:
    """The record at `path`, unchecked against any config. ValueError naming the file if it is
    not JSON or not such a record."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{path} is unreadable: {type(err).__name__}: {err}") from err
    if not isinstance(record, dict) or record.get("outcome") != NO_SADDLE_OUTCOME:
        raise ValueError(f"{path} is not a no-saddle record")
    if missing := sorted(REQUIRED_KEYS - set(record)):
        raise ValueError(f"{path} is a no-saddle record without {', '.join(missing)}")
    return record


def write_record(path: Path, record: dict) -> None:
    """Write the record as strict JSON (ValueError for a NaN or infinity, before anything is
    written) through a `.tmp` sibling renamed over `path`, so an interrupted write leaves the old
    file or the new, never half."""
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def stale_reason(
    record: dict, keys: set[str], wanted: dict[str, float | int], check_reach: bool = True
) -> str | None:
    """Why the record cannot stand for a solve keyed by one of `keys` with the record `wanted`
    (the entries a final.pt of that solve carries), or None when it can. The reach version is
    checked last, and only with `check_reach`, so that a caller can tell a record that is only
    out of date (`outdated`)."""
    if record["config_hash"] not in keys:
        return (
            f"records no saddle reached for config hash {record['config_hash']!r}, but the "
            f"current config has hash {' or '.join(map(repr, sorted(keys)))}"
        )
    for key, value in wanted.items():
        if record.get(key) != value:
            return f"was written with {key}={record.get(key)!r} but this solve has {key}={value!r}"
    if check_reach and outdated(record):
        return (
            f"was written by reach version {record['reach_version']!r} of the solver, and this "
            f"one is version {NO_SADDLE_REACH_VERSION}"
        )
    return None


def outdated(record: dict) -> bool:
    """Whether the record was made by another reach version of the solver."""
    return record["reach_version"] != NO_SADDLE_REACH_VERSION


def current_record(path: Path, keys: set[str], wanted: dict[str, float | int]) -> dict | None:
    """The record at `path` if it stands for this solve (`stale_reason`); None without a file.
    StaleCacheError for one that does not, or cannot be read."""
    if not path.exists():
        return None
    try:
        record = read_record(path)
    except ValueError as err:
        raise StaleCacheError(f"{err}; delete it to solve again") from err
    if (reason := stale_reason(record, keys, wanted)) is not None:
        raise StaleCacheError(f"{path} {reason}; delete this file to solve again.")
    return record


def summary(record: dict) -> str:
    """One line of a record: its kind, the dampings tried and the smallest margin."""
    tried = ", ".join(f"{eta:g}" for eta in record["dampings"])
    margin = record["min_margin"]
    where = "no finite margin" if margin is None else f"min margin {margin:.3g}"
    return f"{record['kind']}; tried linear_eta {tried}; {where} after {record['sweeps']} sweeps"


def _git(*args: str) -> str:
    # GIT_OPTIONAL_LOCKS=0: git takes no index.lock, so jobs reading a shared checkout cannot
    # block each other or a person committing there
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    done = subprocess.run(
        ["git", *args],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env=env,
    )
    return done.stdout


def code_version() -> str | None:
    """The fct source tree's commit (`git rev-parse --short HEAD`), "-dirty" if tracked files
    differ from it, for provenance. None where the code is not a git checkout (an installed
    package) or git is unavailable: the record is still worth writing without it."""
    try:
        commit = _git("rev-parse", "--short", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{commit}-dirty" if dirty and commit else commit or None
