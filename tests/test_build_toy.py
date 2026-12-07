"""The toy notebook (`notebooks/build_toy.py`): structure of the source, the committed copy, and
end-to-end executions on the `toy_tiny` experiment trained through the CLI (`toy_tiny_root`), for
a done two-sector setting, a partial one and a one-sector one."""

import json
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError

from fct.report import ROOT_ENV
from notebooks.build_modularity import execute_notebook, with_root
from notebooks.build_toy import DEFAULT_FACETS, build_notebook, main, with_facets
from tests.conftest import TOY_TINY_PARTIAL_STEP


def _code(nb) -> str:
    return "\n".join(c.source for c in nb.cells if c.cell_type == "code")


def _text_outputs(nb) -> str:
    chunks = []
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if out.output_type == "error":
                chunks.append(f"ERROR {out.ename}: {out.evalue}")
            elif out.output_type == "display_data":
                chunks.append(out.data.get("text/markdown", ""))
            elif out.output_type == "stream":
                chunks.append(out.text)
    return "\n".join(chunks)


def _n_figures(nb) -> int:
    return sum(
        "image/png" in out.get("data", {}) for cell in nb.cells for out in cell.get("outputs", [])
    )


def test_source_notebook_validates_has_no_outputs_and_no_path():
    nb = build_notebook()
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in code)
    assert "/ceph" not in _code(nb) and "/nfs" not in _code(nb)
    parameter = [c for c in nb.cells if "parameters" in c.metadata.get("tags", [])]
    assert len(parameter) == 1 and parameter[0].source.startswith("ROOT = None")


def test_the_parameter_cells_come_first_root_facets_member():
    code = [c.source for c in build_notebook().cells if c.cell_type == "code"]
    assert code[0].startswith("ROOT =")
    assert f"FACETS = {json.dumps(DEFAULT_FACETS)}" in code[1]  # as ruff lays the dict out
    assert code[2].startswith("MEMBER =")
    assert "DATA =" not in code[3]  # the setup only chooses; the load is a cell of its own
    assert any(c.startswith("DATA = load_toy_setting") for c in code)


def test_with_facets_and_with_root_change_only_their_cells(tmp_path):
    nb = build_notebook()
    before = nbformat.writes(nb)
    chosen = with_facets(nb, {"spectrum": "two-d", "phi": "relu"})
    assert nbformat.writes(nb) == before
    changed = [
        (a.source, b.source)
        for a, b in zip(nb.cells, chosen.cells, strict=True)
        if a.source != b.source
    ]
    assert len(changed) == 1 and '"two-d"' in changed[0][1] and "# The setting" in changed[0][1]
    assert repr(str(tmp_path)) in with_root(nb, tmp_path).cells[1].source


def test_the_committed_notebook_is_what_the_builder_produces():
    """The source notebook is generated; a stale copy would call an outdated API."""
    committed = nbformat.read(Path(__file__).parents[1] / "notebooks" / "toy.ipynb", 4)
    assert [(c.cell_type, c.source) for c in committed.cells] == [
        (c.cell_type, c.source) for c in build_notebook().cells
    ]
    code = [c for c in committed.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in code)


# ------------------------------------------------------------------ executions
# Figures of a done two-sector setting: loss, MIR, tuning, aligned profile and population map,
# covariance, the first layer (member, every member, Gram), sector weights, mixing, bias, two
# sector-direction figures, the chain, the temperature and the output.
FIGURES_TWO_LAMBDA = 17


@pytest.mark.slow
def test_executes_on_a_done_two_sector_setting(toy_tiny_root):
    nb = execute_notebook(build_notebook(), toy_tiny_root)
    text = _text_outputs(nb)
    assert "ERROR" not in text
    assert "9 settings: 2 done, 1 partial, 6 missing" in text
    assert "spectrum **two-lambda**" in text and "phi **id**" in text
    assert "done, step 300 of 300" in text and "PARTIAL, step" not in text
    assert "the MIR is computed from the 3 chain samples" in text
    assert _n_figures(nb) == FIGURES_TWO_LAMBDA


@pytest.mark.slow
def test_executes_on_a_partial_setting_and_says_so(toy_tiny_root):
    source = with_facets(build_notebook(), {"spectrum": "two-lambda", "phi": "relu"})
    nb = execute_notebook(source, toy_tiny_root)
    text = _text_outputs(nb)
    assert "ERROR" not in text
    assert f"PARTIAL, step {TOY_TINY_PARTIAL_STEP} of 300" in text
    assert "2 chain samples" in text
    assert _n_figures(nb) == FIGURES_TWO_LAMBDA


@pytest.mark.slow
def test_executes_on_one_sector_and_says_why_the_mir_is_missing(
    toy_tiny_root, tmp_path, monkeypatch
):
    """Through the CLI with no ROOT argument: it falls back to $FCT_EXP_ROOT, as the notebook."""
    monkeypatch.setenv(ROOT_ENV, str(toy_tiny_root))
    out = tmp_path / "iso.ipynb"
    facets = '{"spectrum": "iso", "phi": "id"}'
    assert main(["--facets", facets, "--out", str(out)]) == 0
    text = _text_outputs(nbformat.read(out, 4))
    assert "ERROR" not in text
    assert "MIR is not available for this setting" in text
    assert "0 by definition" in text


@pytest.mark.slow
def test_a_member_out_of_range_stops_the_notebook_loudly(toy_tiny_root):
    source = build_notebook()
    member = next(c for c in source.cells if c.source.startswith("MEMBER ="))
    member.source = member.source.replace("MEMBER = 0", "MEMBER = 5")
    with pytest.raises(CellExecutionError, match="IndexError"):
        execute_notebook(source, toy_tiny_root)
