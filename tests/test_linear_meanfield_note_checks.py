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
        "spatial: prior of h^1",
        "spatial: readout integral",
        "modes: ln Z",
        "modes: margin",
        "dS/dChat = 0 at the solution of (a_K)-(c_K), L=3",
        "lifted null blocks",
        "lambda = 1, scalar K_in, K_out = solve_linear",
        "ansatz_free_kernel (eq:master), penalty",
        "ansatz_free_kernel (eq:master), whitened",
        "max(eig K, floor)",
        "dS/dC = 0 at the solution (lifted tilts), L=3",
        "every C_l lives on range(C0)",
        "penalty run solved with the whitened spectrum misses",
        "whitened run solved with the penalty spectrum misses",
        "penalty law N(0, M^-1)",
        "x_k = 0 null-mode tilts",
        "Y=0, lam_r, gamma > 0: [C_l, C0] = 0",
        "Y=0, lam_r, gamma > 0: = scalar oracle at y = 0",
        "scalar oracle (scipy root) = matrix solve",
        "linear_theory.solve_mode",
        "closed form",
    ]:
        assert expected in names


def test_every_equation_of_the_note_agrees_with_the_code(rows):
    failures = [f"{name}: {err:.2e} > {tol:.0e}" for name, err, tol in rows if not err <= tol]
    assert not failures, "\n".join(failures)
