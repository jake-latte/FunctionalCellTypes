"""Small exact linear solves whose damped Picard iteration is pinned in
tests/fixtures/linear_picard_history.pt, sweep by sweep.

The fixture was written by the plain damped Picard iteration of `fct.linear_meanfield` before it
could be accelerated (commit 20f6fb3), with

    uv run python -c "from tests import picard_reference as p; p.write_fixture()"

and tests/test_linear_anderson.py checks that linear_accel = "none" reproduces it bit for bit:
the kernels, the tilts and every sweep's residual, step, damping, halvings and error estimate.
Regenerate it only when the Picard iteration is meant to change, and say so in the commit.
`write_fixture` takes the settings so that the same problems can be solved by any version of
the code: `settings()` gives the Picard settings of the code it runs on.
"""

import dataclasses
import math
from pathlib import Path

import torch

import fct.linear_meanfield as lin

FIXTURE = Path(__file__).parent / "fixtures" / "linear_picard_history.pt"
F64 = {"device": "cpu", "dtype": torch.float64}
# The per-sweep quantities that are pinned (array per layer, or a float / int).
SWEEP_FIELDS = ("resid", "step", "eta", "n_halved", "error_estimate")


def _gaussian(rows: int, cols: int, seed: int) -> torch.Tensor:
    return torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed), **F64)


def _problem(X: torch.Tensor, Y: torch.Tensor, L: int, **constants) -> lin.LinearProblem:
    base = {"prior_scale": 1.5, "g": 1.0, "alpha": 0.4, "rate_tilt": 0.2,
            "learning_prefactor": 0.5, "gamma": 0.0}  # fmt: skip
    return lin.LinearProblem(Phi0=X @ X.T / X.shape[1], Y=Y, L=L, **{**base, **constants})


def problems() -> dict[str, lin.LinearProblem]:
    """L = 1 with the determinant term; L = 2 whose first sweeps halve the damping (one strong
    target mode, as in tests/test_linear_meanfield.py); L = 3 at slow contraction (prior scale
    50 with a rate tilt) with more points than inputs."""
    strong_Y = torch.zeros(4, 1, **F64)
    strong_Y[0, 0] = 2.0
    return {
        "l1_gamma": _problem(_gaussian(6, 6, 1), _gaussian(6, 2, 2), 1, gamma=0.5),
        "l2_halving": _problem(
            math.sqrt(4) * torch.eye(4, **F64), strong_Y, 2, prior_scale=1.0, alpha=0.1,
            rate_tilt=0.0,
        ),
        "l3_slow": _problem(_gaussian(10, 6, 3), 0.5 * _gaussian(10, 2, 4), 3, prior_scale=50.0),
    }  # fmt: skip


def settings() -> lin.IterationSettings:
    """The default iteration settings, the plain Picard iteration (no acceleration) where the
    code has a choice."""
    plain = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10_000)
    if "accel" in {f.name for f in dataclasses.fields(lin.IterationSettings)}:
        plain = dataclasses.replace(plain, accel="none")
    return plain


def solve_with_history(prob: lin.LinearProblem, it: lin.IterationSettings) -> dict:
    """The converged kernels and tilts, and the pinned fields of every data-solve sweep."""
    sweeps: dict[str, list] = {k: [] for k in SWEEP_FIELDS}

    def record(_k: int, sweep: lin.Sweep) -> None:
        sweeps["resid"].append(torch.from_numpy(sweep.point.resid.copy()))
        sweeps["step"].append(torch.from_numpy(sweep.step.copy()))
        sweeps["eta"].append(sweep.eta)
        sweeps["n_halved"].append(sweep.n_halved)
        sweeps["error_estimate"].append(sweep.error_estimate)

    point = lin.solve_linear(prob, it, record)
    return {"Phi": point.Phi, "Phi_hat": point.Phi_hat_new, "sweeps": sweeps}


def write_fixture(path: Path = FIXTURE) -> None:
    torch.save({name: solve_with_history(p, settings()) for name, p in problems().items()}, path)
