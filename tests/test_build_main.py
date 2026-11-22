"""The command line shared by the notebook builders (`notebooks.build_spatial.build_main`): the
per-cell execution timeout is an option, so a slow analysis cell can be given longer without
patching the module."""

from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellTimeoutError
from nbformat.v4 import new_code_cell, new_notebook

from notebooks.build_spatial import build_main


def _sleepy_notebook(seconds: float):
    """A parameter cell (ROOT) and one cell that sleeps `seconds`."""
    nb = new_notebook()
    nb.cells = [
        new_code_cell("ROOT = None  # the root"),
        new_code_cell(f"import time\ntime.sleep({seconds})\nDONE = True"),
    ]
    return nb


def _run(tmp_path: Path, extra: list[str]) -> Path:
    out = tmp_path / "out.ipynb"
    argv = [str(tmp_path), "--out", str(out), *extra]
    build_main(lambda: _sleepy_notebook(3), out, out, "test", "X=1", argv, root_name="ROOT")
    return out


def test_a_cell_slower_than_the_timeout_option_stops_the_build(tmp_path):
    with pytest.raises(CellTimeoutError):
        _run(tmp_path, ["--timeout", "1"])
    assert not (tmp_path / "out.ipynb").exists()


def test_a_cell_within_the_timeout_option_runs(tmp_path):
    out = _run(tmp_path, ["--timeout", "60"])
    nb = nbformat.read(out, as_version=4)
    assert nb.cells[1].execution_count is not None


def test_the_timeout_option_must_be_positive(tmp_path, capsys):
    with pytest.raises(SystemExit):
        _run(tmp_path, ["--timeout", "0"])
    assert "the timeout must be positive" in capsys.readouterr().err
