"""Executed notebooks stay local (in tmp/); every notebook in the repository is output-free."""

import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]


def tracked_notebooks() -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(REPO), "ls-files", "*.ipynb"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, f"git ls-files failed: {out.stderr}"
    return out.stdout.split()


@pytest.mark.parametrize("name", tracked_notebooks())
def test_a_committed_notebook_has_no_outputs(name):
    cells = json.loads((REPO / name).read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in code), (
        f"{name} has outputs; strip them (executed copies belong in tmp/)"
    )
