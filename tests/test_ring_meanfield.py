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
from fct.data import make_dataset
from fct.exp import ExpConfig, expand, preset, setting_config
from fct.linear_ring import predicted_law
from fct.linear_theory import predicted_spectra

F64 = torch.float64
# The gamma = 0 bound on |D_solve / D_predicted - 1|: the solves stop at linear_tol 1e-10 on the
# residual, which left errors up to 6.2e-10 on the rings; 1e-8 is well above that and far below
# the readout term the comparison is about (1.6e-2 on linear_ring, 5e-2 on the tiny ring).
IDENTITY_RTOL = 1e-8


def _solution(values, blocks, V_r):
    moments = lin.ModeMoments(
        values=torch.tensor(values, dtype=F64),
        weights=torch.full((len(values),), 1.0 / (2 * len(values)), dtype=F64),
        blocks=torch.tensor(blocks, dtype=F64),
    )
    P = V_r.shape[0]
    zero = torch.zeros(1, P, P, dtype=F64)
    return lin.SpatialSolution(zero, zero, torch.tensor(V_r, dtype=F64), (moments,))


def _rotated_frame(P, r, seed):
    """A random range basis V_r (P, r) and a frame U = V_r R spanning it, R a rotation."""
    rng = np.random.default_rng(seed)
    V_r, _ = np.linalg.qr(rng.standard_normal((P, r)))
    angle = 0.3
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return V_r, V_r @ R, R


def test_mode_power_reads_the_diagonal_of_each_spatial_block_in_the_frame():
    V_r, U, R = _rotated_frame(6, 2, 0)
    in_frame = [np.diag([2.0, 1.0]), np.diag([3.0, 4.0])]  # moments diagonal in U
    blocks = np.array([R @ m @ R.T for m in in_frame])  # the same moments on the range basis
    lam = np.array([0.7, 0.2, 0.2, 0.7])  # the spectrum in DFT order: two distinct values
    D = rm.mode_power(_solution([0.2, 0.7], blocks, V_r), lam, U)
    # value 0.2 is block 0, value 0.7 block 1; mode k reads the diagonal entry k
    np.testing.assert_allclose(D, [[3.0, 2.0, 2.0, 3.0], [4.0, 1.0, 1.0, 4.0]], rtol=1e-14)


def test_mode_power_refuses_a_solution_not_diagonal_in_the_frame():
    V_r, U, R = _rotated_frame(6, 2, 1)
    block = R @ np.array([[2.0, 0.5], [0.5, 1.0]]) @ R.T  # off-diagonal 0.5 in U
    with pytest.raises(ValueError, match="not diagonal in the frame"):
        rm.mode_power(_solution([1.0], block[None], V_r), np.array([1.0, 1.0]), U)


def test_mode_power_refuses_a_range_outside_the_frame():
    V_r, U, _ = _rotated_frame(5, 2, 2)
    with pytest.raises(ValueError, match="not in the span of the frame"):
        rm.mode_power(_solution([1.0], np.eye(2)[None], V_r), np.array([1.0, 1.0]), U[:, :1])


def test_a_gaussian_teacher_breaks_the_shared_basis_and_is_refused():
    # X X^T = Z W_X^T W_X Z^T is no longer proportional to Z Z^T, so the solve is not diagonal in
    # the latent frame and its diagonal there is not the solution
    tree = preset("linear_ring_tiny").model_dump()
    tree["linear_teacher"] = dict(tree["linear_teacher"], teacher="gaussian")
    case = _config_and_data(ExpConfig.model_validate(tree))
    with pytest.raises(ValueError, match="not diagonal in the frame"):
        rm.solve_spectra(*case)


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
    D = rm.solve_spectra(case.cfg, case.dataset, gamma=0.0).D
    predicted = predicted_spectra(case.cfg, case.dataset).d
    np.testing.assert_allclose(D, predicted, rtol=IDENTITY_RTOL, atol=0)


def test_identity_error_skips_frequencies_below_the_solves_round_off_zero():
    lam = np.array([1.0, 0.5, 1e-16, 0.0])  # 1e-16 is below lin.SPECTRUM_RTOL: the solve's zero
    predicted = np.array([[2.0, 1.0, 1e-16, 0.0]])
    solved = np.array([[2.0, 1.0 + 1e-9, 0.0, 0.0]])
    error = rm.identity_error(solved, predicted, lam)
    assert error.max_relative == pytest.approx(1e-9, rel=1e-6)
    assert error.dropped_share == pytest.approx(1e-16 / 3.0, rel=1e-6)


def test_identity_error_refuses_power_where_the_prediction_has_none():
    lam = np.array([1.0, 0.5])
    with pytest.raises(ValueError, match="predicts zero"):
        rm.identity_error(np.array([[1.0, 0.1]]), np.array([[1.0, 0.0]]), lam)


def test_the_readout_term_lowers_the_coarse_power_of_the_first_mode():
    case = predicted_law(preset("linear_ring_tiny"), 0)
    solve = rm.solve_spectra(case.cfg, case.dataset)  # the config's own gamma
    assert solve.gamma == pytest.approx(4 / 16)  # D_out / N
    D = solve.D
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


def _config_and_data(exp):
    """(cfg, dataset) of setting 0, without the theory, which refuses a Gaussian teacher."""
    cfg = setting_config(exp, expand(exp)[0])
    return cfg, make_dataset(cfg.data, torch.device("cpu"), F64)
