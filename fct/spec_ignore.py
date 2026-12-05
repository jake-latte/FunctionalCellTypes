"""The `.gitignore` of an experiment ROOT outside tmp/: it ignores everything but the spec, so
GitHub holds the exp.json (a fork regenerates the results with `fct exp run ROOT`) and none of the
results. ROOTs under a tmp/ directory are scratch, already ignored by the repository, and get no file.
"""

from pathlib import Path

SPEC_IGNORE_NAME = ".gitignore"
SPEC_IGNORE_TEXT = (
    "# Experiment results stay local; only the spec is tracked (see docs/design.md).\n"
    "*\n"
    "!.gitignore\n"
    "!exp.json\n"
)


def is_under_tmp(path: Path) -> bool:
    """Whether `path` (made absolute and symlink-resolved) has a directory component named tmp."""
    return "tmp" in Path(path).resolve().parts


def ignore_conflict(root: Path) -> str | None:
    """A message if ROOT already holds a `.gitignore` that is not the spec ignore, else None."""
    path = Path(root) / SPEC_IGNORE_NAME
    if path.exists() and path.read_text(encoding="utf-8") != SPEC_IGNORE_TEXT:
        return (
            f"{path} already exists and differs from the spec-only ignore "
            f"(`fct.spec_ignore.SPEC_IGNORE_TEXT`); merge it by hand or delete it"
        )
    return None


def write_spec_ignore(root: Path) -> bool:
    """Write ROOT/.gitignore. True if it was written, False if it was already right. The caller
    turns the ValueError for a different existing file into its own error type."""
    message = ignore_conflict(root)
    if message is not None:
        raise ValueError(message)
    path = Path(root) / SPEC_IGNORE_NAME
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SPEC_IGNORE_TEXT, encoding="utf-8")
    return True
