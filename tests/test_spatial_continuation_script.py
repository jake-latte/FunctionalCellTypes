"""scripts/spatial_continuation.py on the shrunk phase_transition config (N = 12, P = 16) and a
ring: the start search, the outcome and the CSV files."""

import csv
import dataclasses
import math
import sys
from pathlib import Path

import pytest

import fct.continuation as ct
from tests.test_meanfield_spatial import dataset_of, ring
from tests.test_spatial_meanfield_inputs import phase_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import spatial_continuation as script


def read(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def test_a_path_that_reaches_its_stop_is_written_without_a_bracket(tmp_path):
    cfg = ring()
    beta = cfg.train.beta
    outcome = script.continue_parameter(cfg, dataset_of(cfg), "beta", beta, 4 * beta, 1e-6)
    assert outcome.start == beta and outcome.path.reached_stop and outcome.boundary is None
    script.write_csv(tmp_path / "path.csv", script.path_rows(outcome))
    script.write_csv(tmp_path / "boundary.csv", [script.boundary_row(outcome)])
    rows = read(tmp_path / "path.csv")
    assert {row["stage"] for row in rows} == {"path"}
    assert float(rows[-1]["param"]) == pytest.approx(4 * beta)
    (boundary,) = read(tmp_path / "boundary.csv")
    assert boundary["reached_stop"] == "True" and "kind" not in boundary
    assert "followed to the stop" in script.summary(outcome)


def test_the_start_is_halved_until_the_cold_solve_converges():
    """The shrunk L = 2 phase config does not solve from the prior at β = 1e4 (W4) and does at
    β = 10 (tests/test_meanfield_spatial.py), so the search stops at or above 10."""
    cfg = phase_config(L=2)
    cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 1})})
    ds = dataset_of(cfg)
    make = ct.config_problem_maker(cfg, ds, "beta")
    _, settings = script.config_linear_problem(cfg, ds)
    settings = dataclasses.replace(settings, max_sweeps=500)
    start = script.solvable_start(make, 1e4, settings)
    assert 10 <= start < 1e4
    assert start == pytest.approx(1e4 / 2 ** round(math.log2(1e4 / start)))


def test_main_writes_both_files_for_each_parameter(tmp_path, capsys):
    script.main(
        [
            "linear_ring_tiny",
            "0",
            "--beta-stop",
            "1.0",
            "--max-sweeps",
            "500",
            "--out",
            str(tmp_path),
        ]
    )
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["linear_ring_tiny_0_beta_boundary.csv", "linear_ring_tiny_0_beta_path.csv"]
    assert "beta:" in capsys.readouterr().out


def test_the_shrunk_two_layer_phase_config_ends_at_a_fold_in_beta(tmp_path):
    """The W4 review found a turning point near β = 431.6 on this config (margin 0.34-0.45) by
    its own continuation; the script brackets it and calls it a fold."""
    cfg = phase_config(L=2)
    cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 1})})
    outcome = script.continue_parameter(cfg, dataset_of(cfg), "beta", 10.0, 1e4, 1e-6, 2000)
    assert outcome.verdict.kind == "fold", outcome.verdict.evidence
    assert outcome.boundary.estimate == pytest.approx(431.6, rel=1e-3)
    assert 0.3 < outcome.verdict.evidence["margin_end"] < 0.45
    script.write_csv(tmp_path / "boundary.csv", [script.boundary_row(outcome)])
    (row,) = read(tmp_path / "boundary.csv")
    assert row["kind"] == "fold" and float(row["lo"]) < float(row["hi"])
