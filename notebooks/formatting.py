"""Ruff formatting of the code cells the notebook builders write, so the committed notebooks pass
`ruff format --check` with no formatter exclude."""

import subprocess
import sys
from pathlib import Path

from nbformat import NotebookNode

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def format_source(source: str) -> str:
    """`source` as `ruff format` lays it out under the project's settings, so a notebook built
    from it passes `ruff format --check`. A cell holds no trailing newline (ruff's notebook
    formatting removes it). Raises if ruff cannot parse the source."""
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--config", str(PYPROJECT)]
        + ["--stdin-filename", "cell.py", "-"],
        input=source,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"ruff format failed on a notebook cell: {done.stderr.strip()}")
    return done.stdout.removesuffix("\n")


def format_code_cells(nb: NotebookNode) -> NotebookNode:
    """`nb` with every code cell's source ruff-formatted (in place; returned for chaining)."""
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = format_source(cell.source)
    return nb
