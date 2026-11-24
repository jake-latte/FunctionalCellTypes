"""`solve_linear(..., start=...)`: a warm start from given tilts. Without `start` the solve is
the cold solve from Φ̂ = 0, bit for bit."""

import dataclasses

import numpy as np
import pytest
import torch

import fct.linear_meanfield as lin
from tests.test_linear_spatial import (
    PICARD,
    TIGHT,
    deep_problem,
    rel_per_layer,
    solve,
    wide_problem,
)


def history(prob, settings, **kwargs):
    """The returned point and the residual of every accepted sweep."""
    seen = []
    point = lin.solve_linear(prob, settings, lambda _k, sweep: seen.append(sweep), **kwargs)
    return point, [sweep.point.resid.copy() for sweep in seen]


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_a_zero_start_is_the_cold_solve_bit_for_bit(accel):
    """Φ̂ = 0 given explicitly takes the same path as the default start: every sweep's residual
    and the returned point are equal, not close."""
    prob = deep_problem()
    settings = dataclasses.replace(PICARD, accel=accel)
    reference = lin.reference_saddle(prob, settings)
    cold, cold_history = history(prob, settings, reference=reference)
    zero = torch.zeros(prob.L, *prob.Phi0.shape, dtype=torch.float64)
    warm, warm_history = history(prob, settings, reference=reference, start=zero)
    for name in ("Phi_hat", "Phi", "Phi_hat_new"):
        assert torch.equal(getattr(cold, name), getattr(warm, name)), name
    assert len(cold_history) == len(warm_history)
    for a, b in zip(cold_history, warm_history, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_start_at_the_saddle_point_converges_in_one_sweep_to_it():
    prob = deep_problem()
    cold = solve(prob, TIGHT)
    reference = lin.reference_saddle(prob, TIGHT)
    warm, sweeps = history(prob, TIGHT, reference=reference, start=cold.Phi_hat)
    assert len(sweeps) == 1
    assert rel_per_layer(warm.Phi, cold.Phi) < 1e-12


def test_a_warm_start_from_a_nearby_problem_converges_faster_to_the_same_point():
    """The six-decade problem that defeats η = 1 from the prior is reached at η = 1 from the
    solution of a problem with 10% weaker targets."""
    prob, *_ = wide_problem()
    settings = dataclasses.replace(TIGHT, tol=1e-12)
    small = dataclasses.replace(settings, eta=0.05)
    near = solve(dataclasses.replace(prob, Y=0.9 * prob.Y), small)
    expected, cold_sweeps = history(prob, small)
    warm, warm_sweeps = history(prob, settings, start=near.Phi_hat)
    assert rel_per_layer(warm.Phi, expected.Phi) < 1e-10
    assert len(warm_sweeps) < len(cold_sweeps)


def test_a_start_of_the_wrong_shape_or_not_normalisable_is_refused():
    prob = deep_problem()
    with pytest.raises(ValueError, match=r"\(L, P, P\)"):
        lin.solve_linear(prob, TIGHT, start=torch.zeros(prob.L - 1, *prob.Phi0.shape))
    # a strongly negative tilt makes I + λ S T S indefinite in the first layer
    bad = -1e6 * torch.eye(prob.Phi0.shape[0], dtype=torch.float64).expand(prob.L, -1, -1)
    with pytest.raises(ValueError, match="not normalisable in layer 0"):
        lin.solve_linear(prob, TIGHT, start=bad.clone())
