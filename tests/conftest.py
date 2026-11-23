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


@pytest.fixture(scope="session")
def large_data_three_widths_root(tmp_path_factory) -> Path:
    """`large_data_tiny` over three widths (N = 8, 12, 16, so the log-log slopes exist) with
    1200 epochs and a sample every 20 from epoch 200 (51 per chain): enough samples for the
    within-chain measures to be defined. Trained once per session; a test that reads it copies
    it first, since a reader caches into its settings."""
    from fct.cli import main
    from fct.exp import ExpConfig, exp_text, preset

    dump = preset("large_data_tiny").model_dump()
    dump.update(
        axes={"net.N": [8, 12, 16]}, n_epochs=1200, save_int=1200, sample_start=200, sample_int=20
    )
    root = tmp_path_factory.mktemp("large_data_three") / "ld"
    root.mkdir()
    (root / "exp.json").write_text(exp_text(ExpConfig.model_validate(dump)))
    for index in range(3):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    return root


def _train_preset(root: Path, name: str) -> Path:
    from fct.cli import main
    from fct.exp import expand, preset

    assert main(["exp", "init", str(root), "--preset", name]) == 0
    for index in range(len(expand(preset(name)))):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    return root


@pytest.fixture(scope="session")
def linear_variants_finite_tiny_root(tmp_path_factory) -> Path:
    """`linear_variants_finite_tiny` trained once per session through `fct exp run`: the three
    tasks at N = 8 and 16, four chains, three samples each, float64. Readers must not write
    into it; a test that does copies it first."""
    return _train_preset(tmp_path_factory.mktemp("lv_finite") / "lv", "linear_variants_finite_tiny")


@pytest.fixture(scope="session")
def linear_variants_extensive_tiny_root(tmp_path_factory) -> Path:
    """`linear_variants_extensive_tiny` trained once per session (P = 2N, D = N at N = 8, 16)."""
    return _train_preset(
        tmp_path_factory.mktemp("lv_extensive") / "lv", "linear_variants_extensive_tiny"
    )


@pytest.fixture
def unset_points_hashed_as_none(monkeypatch):
    """Hash a sampled solve's unset `meanfield.n_points` as None, as before it resolved to
    SAMPLED_DEFAULT_POINTS: the hashes pinned before that rule are then reproduced, which shows
    the rule is the only thing that moved them."""
    from fct.config import MeanFieldConfig

    hash_payload = MeanFieldConfig.hash_payload

    def as_none(self, phi):
        payload = hash_payload(self, phi)
        if self.n_points is None and not self.is_exact_linear(phi):
            payload["n_points"] = None
        return payload

    monkeypatch.setattr(MeanFieldConfig, "hash_payload", as_none)
