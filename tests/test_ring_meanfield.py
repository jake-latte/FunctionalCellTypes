"""fct.ring_meanfield: the spatial mean-field solve read as the ring theory's tuning-map spectra.

The mapping is tested on a hand-built solution with a known answer; the ground truth of the whole
chain is that at gamma = 0 the exact finite-data spatial solve is `predicted_spectra` (the note
linear_meanfield_iteration.tex, sec:spatial, "eq:linear-soln and predicted_spectra"), on every
setting of the ring presets."""

import numpy as np
import pytest
import torch

import fct.linear_meanfield as lin
from fct import ring_meanfield as rm
from fct.exp import expand, preset
from fct.linear_ring import predicted_law
from fct.linear_theory import predicted_spectra

F64 = torch.float64
IDENTITY_RTOL = 1e-8  # the work item's bound on |D_solve / D_predicted - 1| at gamma = 0


def _solution(values, blocks, V_r):
    moments = lin.ModeMoments(
        values=torch.tensor(values, dtype=F64),
        weights=torch.full((len(values),), 1.0 / (2 * len(values)), dtype=F64),
        blocks=torch.tensor(blocks, dtype=F64),
    )
    P = V_r.shape[0]
    zero = torch.zeros(1, P, P, dtype=F64)
    return lin.SpatialSolution(zero, zero, torch.tensor(V_r, dtype=F64), (moments,))


def test_mode_power_projects_each_spatial_block_on_each_latent_direction():
    rng = np.random.default_rng(0)
    P, r = 6, 2
    V_r, _ = np.linalg.qr(rng.standard_normal((P, r)))
    blocks = np.array([[[2.0, 0.5], [0.5, 1.0]], [[3.0, 0.0], [0.0, 4.0]]])
    U = V_r @ np.array([[1.0, 0.0], [0.0, 1.0]])  # latent directions = range basis
    lam = np.array([0.7, 0.2, 0.2, 0.7])  # the spectrum in DFT order: two distinct values
    D = rm.mode_power(_solution([0.2, 0.7], blocks, V_r), lam, U)
    # value 0.2 is block 0, value 0.7 block 1; mode k reads the diagonal entry k
    np.testing.assert_allclose(D, [[3.0, 2.0, 2.0, 3.0], [4.0, 1.0, 1.0, 4.0]], rtol=1e-14)


def test_mode_power_of_a_rotated_direction_is_its_quadratic_form():
    rng = np.random.default_rng(1)
    P, r = 5, 2
    V_r, _ = np.linalg.qr(rng.standard_normal((P, r)))
    block = np.array([[2.0, 0.5], [0.5, 1.0]])
    u = V_r @ np.array([0.6, 0.8])
    D = rm.mode_power(_solution([1.0], block[None], V_r), np.array([1.0, 1.0]), u[:, None])
    np.testing.assert_allclose(D, [[np.array([0.6, 0.8]) @ block @ np.array([0.6, 0.8])] * 2])


def test_mode_power_gives_zero_power_to_a_dropped_zero_eigenvalue():
    V_r = np.eye(2)
    D = rm.mode_power(_solution([1.0], np.eye(2)[None], V_r), np.array([1.0, 0.0]), V_r)
    np.testing.assert_array_equal(D[:, 1], [0.0, 0.0])


def test_mode_power_refuses_a_spectrum_the_solution_was_not_solved_with():
    V_r = np.eye(2)
    with pytest.raises(ValueError, match="not among the solution's"):
        rm.mode_power(_solution([1.0], np.eye(2)[None], V_r), np.array([1.0, 0.5]), V_r)


def test_mode_power_refuses_a_frame_of_the_wrong_size():
    V_r = np.eye(2)
    with pytest.raises(ValueError, match="rows"):
        rm.mode_power(_solution([1.0], np.eye(2)[None], V_r), np.array([1.0]), np.eye(3))


def _settings(name):
    exp = preset(name)
    return [(exp, i) for i in range(len(expand(exp)))]


@pytest.mark.parametrize(
    ("exp", "index"),
    _settings("linear_ring_tiny") + _settings("linear_ring") + _settings("linear_ring_equivalence"),
)
def test_the_solve_at_gamma_zero_is_predicted_spectra(exp, index):
    case = predicted_law(exp, index)
    D = rm.solve_spectra(case.cfg, case.dataset, gamma=0.0)
    predicted = predicted_spectra(case.cfg, case.dataset).d
    np.testing.assert_allclose(D, predicted, rtol=IDENTITY_RTOL, atol=0)


def test_the_readout_term_lowers_the_coarse_power_of_the_first_mode():
    case = predicted_law(preset("linear_ring_tiny"), 0)
    D = rm.solve_spectra(case.cfg, case.dataset)  # the config's own gamma = D_out / N = 1/4
    predicted = predicted_spectra(case.cfg, case.dataset).d
    assert D[0, 0] < predicted[0, 0]


def test_comparison_rows_name_every_statistic_and_are_one_at_gamma_zero():
    case = predicted_law(preset("linear_ring_tiny"), 0)
    predicted = predicted_spectra(case.cfg, case.dataset).d
    rows = rm.compare_statistics(case, predicted, predicted)
    K = predicted.shape[0]
    assert [r.statistic for r in rows][-1] == "q0 power, mode 1"
    assert len(rows) == 3 * K + 2
    for row in rows:
        assert row.ratio == pytest.approx(1.0, rel=1e-14)
