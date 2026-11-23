"""The linear-variants notebook: its source (the six sections of every task, no outputs, no
path; the committed source the builder's output) and an end-to-end headless execution on the
tiny finite run."""

import shutil
import sys
from pathlib import Path

import nbformat
import pytest

from fct import linear_variants_view as vv
from fct.linear_variants_view import TASKS
from notebooks.build_linear_variants import build_notebook
from notebooks.build_spatial import execute_notebook

SECTIONS = ("1. Is the task solved?", "2. Tuning", "3. The kernels", "4. The commutator",
            "5. The general mean field", "6. The ansatz-restricted")  # fmt: skip


def _markdown(nb) -> str:
    return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")


def test_the_source_has_the_six_sections_of_every_task_and_no_outputs_or_paths():
    nb = build_notebook()
    nbformat.validate(nb)
    text = _markdown(nb)
    for task in TASKS:
        assert f"# Task {task}" in text
        for section in SECTIONS:
            assert f"## {task} {section}" in text, (task, section)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in code)
    assert not any("/ceph" in c.source or "/nfs" in c.source for c in code)
    (parameters,) = [c for c in nb.cells if "parameters" in c.metadata.get("tags", [])]
    for name in ("ROOT", "DEVICE", "RTOL", "N_BINS", "N_HELD_OUT", "SEED"):
        assert f"\n{name} = " in "\n" + parameters.source, name


def test_the_committed_source_is_what_the_builder_produces():
    path = Path(__file__).parents[1] / "notebooks" / "linear_variants.ipynb"
    committed = nbformat.read(path, 4)
    assert [(c.cell_type, c.source) for c in committed.cells] == [
        (c.cell_type, c.source) for c in build_notebook().cells
    ]


@pytest.mark.slow
def test_the_notebook_executes_end_to_end_on_the_tiny_finite_run(
    linear_variants_finite_tiny_root, tmp_path
):
    root = tmp_path / "lv"
    shutil.copytree(linear_variants_finite_tiny_root, root)
    nb = execute_notebook(build_notebook(), root, {"N_HELD_OUT": 256}, root_name="ROOT")
    outputs = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs]
    assert not [o for o in outputs if o.output_type == "error"]
    figures = [o for o in outputs if "image/png" in o.get("data", {})]
    # per task: sample errors, loss curves, two prediction scatters, alignment, tuning curves,
    # MI and overlaps, kernels, spectra, loadings, one data spectrum (finite), agreement, ansatz
    assert len(figures) == 3 * 13
    summary = nb.cells[-1].outputs[0].data["text/markdown"]
    assert summary.count("| finite |") == 6
    # The CSV is read from the summary cell's JSON output, the numbers the table shows.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import linear_variants_summary as lvs

    rows = vv.summary_rows_of_notebook(nb)
    assert [r["N"] for r in rows] == [8, 16] * 3
    assert all(f"| {r['N']} | {r['P']} |" in summary for r in rows)
    lvs.write_csv(rows, tmp_path / "summary.csv")
    back = lvs.read_csv(tmp_path / "summary.csv")
    assert [r["post_test_mse"] for r in back] == [r["post_test_mse"] for r in rows]
    numbers = lvs.report_numbers(back, back)
    assert numbers["solved"].endswith("of 12")
    assert lvs.report_tables(back).count("| finite | (i) | 8 |") == 3
