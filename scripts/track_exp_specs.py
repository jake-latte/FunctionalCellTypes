"""Make every experiment ROOT of a repository GitHub-trackable by its exp.json alone.

    python scripts/track_exp_specs.py REPO [--dry-run | --write]

Finds each exp.json under REPO that is not below a tmp/, .claude/, .venv/ or .git/ directory, and
writes the spec-only `.gitignore` (`fct.spec_ignore`) into its ROOT where there is none (the
same rule as `fct exp init`: tmp/ counts only below the repository's top level, and the top
level itself never gets the file). A ROOT
whose existing `.gitignore` differs is reported and left alone (exit status 1). --dry-run, the
default, only reports. The script never runs git: stage the result yourself.
"""

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fct.exp import EXP_FILE
from fct.spec_ignore import (
    SPEC_IGNORE_NAME,
    ignore_conflict,
    tracks_only_the_spec,
    write_spec_ignore,
)

SKIPPED_DIRS = {"tmp", ".claude", ".venv", ".git"}


@dataclass
class Plan:
    to_write: list[Path] = field(default_factory=list)
    current: list[Path] = field(default_factory=list)
    conflicts: list[Path] = field(default_factory=list)
    skipped: list[Path] = field(default_factory=list)  # the repo's top level, or outside a repo


def find_roots(repo: Path) -> list[Path]:
    """Every directory under `repo` holding an exp.json, outside the skipped directories."""
    roots = []
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS)
        if EXP_FILE in filenames:
            roots.append(Path(dirpath))
    return roots


def plan(roots: Sequence[Path]) -> Plan:
    """Sort ROOTs by what their `.gitignore` needs; reads the files, writes nothing."""
    result = Plan()
    for root in roots:
        if not tracks_only_the_spec(root):
            result.skipped.append(root)
        elif ignore_conflict(root) is not None:
            result.conflicts.append(root)
        elif (root / SPEC_IGNORE_NAME).exists():
            result.current.append(root)
        else:
            result.to_write.append(root)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("repo", type=Path, help="a repository, or a directory inside one")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (the default)")
    mode.add_argument("--write", action="store_true", help="write the missing .gitignore files")
    args = parser.parse_args(argv)
    if not args.repo.is_dir():
        parser.error(f"{args.repo} is not a directory")
    result = plan(find_roots(args.repo))
    verb = "wrote" if args.write else "would write"
    for root in result.to_write:
        if args.write:
            write_spec_ignore(root)
        print(f"{verb} {root / SPEC_IGNORE_NAME}")
    for root in result.current:
        print(f"already tracked by spec only: {root}")
    for root in result.skipped:
        print(f"skipped (repository top level or not in a repository): {root}")
    for root in result.conflicts:
        print(f"CONFLICT, left unchanged: {ignore_conflict(root)}")
    return 1 if result.conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
