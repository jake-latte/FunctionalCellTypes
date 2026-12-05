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


def repo_toplevel(path: Path) -> Path | None:
    """The nearest ancestor of `path` (itself included, symlinks resolved) holding `.git`, or
    None outside any repository. `.git` is a directory, or a file in a worktree."""
    path = Path(path).resolve()
    return next((d for d in [path, *path.parents] if (d / ".git").exists()), None)


def is_under_tmp(path: Path) -> bool:
    """Whether a directory named tmp lies between the repository's top level and `path`. Only
    the part below the repository counts: a tmp above the clone (~/tmp/<clone>) must not make
    every ROOT scratch. Outside any repository there is no repo-relative part, so False."""
    path = Path(path).resolve()
    top = repo_toplevel(path)
    return top is not None and "tmp" in path.relative_to(top).parts


def tracks_only_the_spec(root: Path) -> bool:
    """Whether ROOT gets the spec-only `.gitignore`: it lies inside a repository, below its top
    level, and not under tmp/. A ROOT outside any repository has nothing to track."""
    top = repo_toplevel(root)
    return top is not None and Path(root).resolve() != top and not is_under_tmp(root)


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
    if Path(root).resolve() == repo_toplevel(root):
        raise ValueError(
            f"{root} is the repository's top level; a `*` .gitignore there ignores the repo"
        )
    message = ignore_conflict(root)
    if message is not None:
        raise ValueError(message)
    path = Path(root) / SPEC_IGNORE_NAME
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SPEC_IGNORE_TEXT, encoding="utf-8")
    return True
