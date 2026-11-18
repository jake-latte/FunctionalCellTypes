"""Suite-wide setup."""

from pathlib import Path

import matplotlib

# One headless backend for every test, set before pyplot is imported.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Keep pytest's temp dir inside the project: its default is under /tmp, and the project
    forbids files outside its own directory (todo.md). The parent must exist: pytest does
    not create it."""
    if config.option.basetemp is None:
        tmp = config.rootpath / "tmp"
        tmp.mkdir(exist_ok=True)
        config.option.basetemp = tmp / "pytest"


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure a test opened, so figures never pile up across tests."""
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def large_data_tiny_root(tmp_path_factory) -> Path:
    """The `large_data_tiny` experiment trained once per session through `fct exp run`: two
    settings (N = 8 and 16) of four chains, three samples each. Readers must not write into
    it; a test that does copies it first."""
    from fct.cli import main
    from fct.exp import expand, preset

    root = tmp_path_factory.mktemp("large_data_tiny") / "ld"
    assert main(["exp", "init", str(root), "--preset", "large_data_tiny"]) == 0
    for index in range(len(expand(preset("large_data_tiny")))):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    return root
