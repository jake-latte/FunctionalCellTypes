"""The linear-ansatz solver: the unique physical root of eq:linear-soln per data mode and gamma,
on the Fourier modes of a periodic lattice."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from fct.linear_theory import (
    ansatz_poles,
    ansatz_roots,
    lattice_q,
    pi_lam,
    solve_mode,
)

NOTEBOOK_ND, NOTEBOOK_A, NOTEBOOK_L = 1000, 0.1, 1.0


def isotropic_root(h: float, s: float, delta: float) -> float:
    """Largest root of the cubic from multiplying eq:linear-soln (all h_q = h) through by
    c (c^2 - s h), s = gamma^2 sY2hat:  c^3 - (delta + h) c^2 - s h c + delta s h = 0.
    The other roots lie below the pole sqrt(s h); the largest is the physical one."""
    roots = np.roots([1.0, -(delta + h), -s * h, delta * s * h])
    return float(roots.real[np.abs(roots.imag) < 1e-12].max())


def gaussian_lam(q: torch.Tensor, lam0: float = 1.0, l: float = NOTEBOOK_L) -> np.ndarray:
    return (lam0 * torch.exp(-0.5 * q.square().sum(dim=1) / l**2)).numpy()


@pytest.mark.parametrize(
    "gamma, sx, sy, r, delta",
    [
        (0.0, 1.0, 1.0, 1e-3, 2e-4),
        (0.0, 0.7, 1.9, 0.3, 0.05),
        (0.5, 1.0, 1.0, 1e-3, 2e-4),
        (1.0, 1.5, 0.6, 0.1, 1e-3),  # sX != sY: h with sY in its denominator would fail
        (2.0, 0.8, 1.3, 1e-2, 0.2),
        (1.0, 2.0, 1.0, 0.0, 1e-4),
    ],
)
def test_constant_spectrum_recovers_the_closed_form_root(gamma, sx, sy, r, delta):
    lam, N = 0.8, 50
    sx2, sy2 = sx**2, sy**2
    c = ansatz_roots(
        np.full(N, lam), np.array([sx2]), np.array([sy2]), r, delta, np.array([gamma])
    )[0, 0]
    alpha = lam * sx2
    h = lam * alpha / (1 + r * alpha)
    assert c == pytest.approx(isotropic_root(h, gamma**2 * sy2, delta), rel=1e-10)
    if gamma == 0:
        assert c == pytest.approx(h + delta, rel=1e-12)


def test_vanishing_delta_matches_the_quadratic():
    # tex eq:isotropic-solution: c = [h + sqrt(h^2 + 4 s h)] / 2 as delta -> 0
    h, s = 0.37, 1.7
    sx2, r = 0.37, 0.0  # r = 0 and lam = 1: h = sx2
    c = ansatz_roots(np.ones(20), np.array([sx2]), np.array([s]), r, 1e-12, np.array([1.0]))[0, 0]
    assert c == pytest.approx((h + math.sqrt(h**2 + 4 * s * h)) / 2, rel=1e-9)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_root_is_the_unique_physical_one_on_the_notebook_lattice(gamma):
    k, m, n, p, beta, r, lam0 = 1, 1, 1, 2, 1e4, 1e-3, 1.0
    q = lattice_q(NOTEBOOK_ND, NOTEBOOK_A, 1)
    lam = gaussian_lam(q, lam0)
    sx2 = np.array([1.0, 2.0]) * k / m
    sy2 = np.array([1.0, 0.5]) / k
    delta = p * n / (k * beta)
    gammas = np.array([gamma])
    c = ansatz_roots(lam, sx2, sy2, r, delta, gammas)[0]
    pole = ansatz_poles(lam, sx2, sy2, r, gammas)[0]
    for mu in range(p):
        h = pi_lam(lam, sx2[mu], 0.0, r)
        s = gamma**2 * sy2[mu]
        assert c[mu] > pole[mu]
        resid = 1 - delta / c[mu] - np.mean(c[mu] * h / (c[mu] ** 2 - s * h))
        assert abs(resid) < 1e-10
        d = solve_mode(lam, sx2[mu], s, 0.0, r, delta).d
        assert (d > 0).all()
        # the mean of lam_q d_q + delta is c itself (the defining self-consistency)
        assert np.mean(lam * d) + delta == pytest.approx(c[mu], rel=1e-9)


def test_pole_is_gamma_sy_sqrt_max_h():
    lam = np.array([0.5, 1.0, 0.2])
    sx2, sy2, r = np.array([2.0]), np.array([3.0]), 0.1
    h = pi_lam(lam, 2.0, 0.0, r)
    pole = ansatz_poles(lam, sx2, sy2, r, np.array([0.0, 2.0]))
    assert pole[0, 0] == 0.0
    assert pole[1, 0] == pytest.approx(2.0 * math.sqrt(3.0 * h.max()))


def test_roots_have_one_row_per_gamma_and_column_per_mode():
    c = ansatz_roots(
        np.ones(8),
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 1.0, 1.0]),
        0.0,
        0.1,
        np.linspace(0, 2, 5),
    )
    assert c.shape == (5, 3)
    assert (np.diff(c, axis=0) > 0).all()  # a stronger target raises c


def test_lattice_has_Nd_to_the_d_modes_and_is_symmetric():
    Nd, a = 8, 0.5
    q = lattice_q(Nd, a, 2)
    assert q.shape == (Nd**2, 2)
    assert q.abs().max() <= math.pi / a + 1e-12
    rows = {tuple(np.round(row, 9)) for row in q.numpy()}
    assert len(rows) == Nd**2  # no repeated mode
    nyquist = -math.pi / a
    for row in q.numpy():
        if (row == nyquist).any():
            continue  # the Nyquist mode has no partner on the grid
        assert tuple(np.round(-row, 9)) in rows


def test_lattice_is_2pi_over_L_times_integers():
    Nd, a = 10, 0.3
    q = lattice_q(Nd, a, 1)[:, 0].numpy()
    assert np.allclose(np.sort(q * Nd * a / (2 * math.pi)), np.arange(-Nd // 2, Nd // 2))


def real_space_kernel(lam: np.ndarray, Nd: int, a: float) -> np.ndarray:
    """K_ij = (1/N) sum_q lam_q exp(i q (x_i - x_j)) on a 1-d periodic lattice."""
    q = lattice_q(Nd, a, 1)[:, 0].numpy()
    x = a * np.arange(Nd)
    dx = x[:, None] - x[None, :]
    return np.einsum("q,ijq->ij", lam, np.exp(1j * q[None, None, :] * dx[:, :, None])) / Nd


def test_constant_spectrum_gives_a_kernel_proportional_to_the_identity():
    Nd, a, lam0 = 12, 0.4, 0.8
    K = real_space_kernel(np.full(Nd, lam0), Nd, a)
    assert np.allclose(K, lam0 * np.eye(Nd), atol=1e-12)


def test_kernel_diagonal_is_the_mean_of_lam_over_the_lattice():
    Nd, a = 64, 0.5
    q = lattice_q(Nd, a, 1)
    lam = gaussian_lam(q)
    K = real_space_kernel(lam, Nd, a)
    assert np.allclose(K.imag, 0, atol=1e-12)
    assert np.allclose(np.diag(K).real, lam.mean(), rtol=1e-12)
    assert np.allclose(K.real, K.real.T)
    # (1/N) sum_q -> a int dq/(2 pi); a Gaussian of width 1 integrates to a / sqrt(2 pi)
    assert lam.mean() == pytest.approx(a / math.sqrt(2 * math.pi), rel=1e-6)


def test_notebook_executes_and_saves_the_figure():
    import nbformat
    from nbclient import NotebookClient

    repo = Path(__file__).parents[1]
    nb = nbformat.read(repo / "notebooks" / "linear_ansatz_solutions.ipynb", 4)
    NotebookClient(
        nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(repo)}}
    ).execute()
    assert (repo / "tmp" / "linear_ansatz_solutions.png").stat().st_size > 0
