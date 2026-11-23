"""Every displayed equation of latex/notes/linear_meanfield_iteration.tex still agrees with
fct.linear_meanfield: runs latex/notes/scripts/check_linear_meanfield_iteration.py (loaded by
path, like the other note scripts) and fails on any row whose error exceeds its tolerance."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "latex"
    / "notes"
    / "scripts"
    / "check_linear_meanfield_iteration.py"
)


@pytest.fixture(scope="module")
def rows():
    spec = importlib.util.spec_from_file_location("check_linear_meanfield_iteration", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_all()


def test_the_note_checks_cover_every_section(rows):
    names = " ".join(name for name, _, _ in rows)
    for expected in [
        "Z = det",
        "(a) =",
        "(c) =",
        "(b) =",
        "dS/dPhi_hat",
        "lift_tilts",
        "(eta, halvings)",
        "2L per-mode",
        "linear_solution_limits",
        "large_data",
        "error estimate",
        "learned part",
        "eq. anderson",
    ]:
        assert expected in names


def test_every_equation_of_the_note_agrees_with_the_code(rows):
    failures = [f"{name}: {err:.2e} > {tol:.0e}" for name, err, tol in rows if not err <= tol]
    assert not failures, "\n".join(failures)
