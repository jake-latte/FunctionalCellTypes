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
        "code: spatial_solution C = reference C, stationarity problem, L=1",
        "code: solve_linear Phi (the C order parameter) = reference C, L=3",
        "code: Phi_hat_new = reference Chat, stationarity problem, L=2",
        "code: spatial_solution plain Phi = reference (1/N) sum_q Phi_q, L=3",
        "code: scalar oracle c_(l,k) = spatial_solution C, L=2",
        "code: scalar oracle h_(l,k) = Phi_hat_new, live modes, L=3",
        "code: scalar oracle mean_q phi_(l,q,k) = spatial_solution plain Phi, L=1",
        "code: default settings (eta=1) C = reference C, stationarity problem, L=2",
        "code: default settings (eta=1) Phi_hat_new = reference Chat, L=1",
        "code: scalar oracle off-diagonal of C, Chat, plain Phi in the U basis = 0, L=3",
        "code: scalar oracle plain Phi of the x_k = 0 mode is 0, L=1",
        "ring spatial_solution = ansatz_free_kernel (eq:master), penalty",
        "ring spatial_solution = ansatz_free_kernel (eq:master), whitened",
    ]:
        assert expected in names


def test_every_equation_of_the_note_agrees_with_the_code(rows):
    failures = [f"{name}: {err:.2e} > {tol:.0e}" for name, err, tol in rows if not err <= tol]
    assert not failures, "\n".join(failures)
