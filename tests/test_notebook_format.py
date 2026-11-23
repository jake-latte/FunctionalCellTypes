"""The notebook builders write ruff-formatted code cells, so `ruff format --check .` covers the
committed notebooks without a formatter exclude."""

import importlib

import pytest

from notebooks.formatting import format_source

BUILDERS = [
    "notebooks.build_exemplar",
    "notebooks.build_large_data",
    "notebooks.build_linear_ring",
    "notebooks.build_linear_variants",
    "notebooks.build_modularity",
    "notebooks.build_phase_transition",
    "notebooks.build_phase_transition_exp",
    "notebooks.build_spatial",
    "notebooks.build_spatial_exp",
]


@pytest.mark.parametrize("module", BUILDERS)
def test_a_builder_emits_ruff_formatted_code_cells(module):
    nb = importlib.import_module(module).build_notebook()
    for cell in (c for c in nb.cells if c.cell_type == "code"):
        assert format_source(cell.source) == cell.source


def test_format_source_formats_idempotently():
    once = format_source("x = {  'a':1 }\nprint( x )")
    assert once == 'x = {"a": 1}\nprint(x)'
    assert format_source(once) == once


def test_format_source_refuses_invalid_python():
    with pytest.raises(RuntimeError, match="ruff format"):
        format_source("def (")
