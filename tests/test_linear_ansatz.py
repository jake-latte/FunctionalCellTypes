"""The linear-ansatz solver: the unique physical root of eq:linear-soln per data mode and gamma,
on the Fourier modes of a periodic lattice."""

import math
import os
from pathlib import Path

import nbformat
import numpy as np
import pytest
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

from fct.linear_theory import ansatz_solution, lattice_q, pi_lam, solve_mode

REPO = Path(__file__).parents[1]
NOTEBOOK = REPO / "notebooks" / "linear_ansatz_solutions.ipynb"
NOTEBOOK_ND, NOTEBOOK_A = 1000, 0.1


def isotropic_root(h: float, s: float, delta: float) -> float:
    """Largest root of the cubic from multiplying eq:linear-soln (all h_q = h) through by
    c (c^2 - s h):  c^3 - (delta + h) c^2 - s h c + delta s h = 0, s = gamma^2 sY2hat.
    The other roots lie below the pole sqrt(s h); the largest is the physical one."""
    roots = np.roots([1.0, -(delta + h), -s * h, delta * s * h])
    return float(roots.real[np.abs(roots.imag) < 1e-12].max())


def gaussian_lam(q: np.ndarray, lam0: float = 1.0, l: float = 1.0) -> np.ndarray:
    """The notebook's spectrum lam0 exp(-q^2 / (2 l^2))."""
    return lam0 * np.exp(-0.5 * (q**2).sum(axis=1) / l**2)


def residual(c: np.ndarray, h: np.ndarray, s: float, delta: float) -> np.ndarray:
    """f(c) = 1 - delta/c - mean_q(c h_q / (c^2 - s h_q)), vectorised over the array c."""
    col = c[:, None]
    return 1 - delta / c - np.mean(col * h / (col**2 - s * h), axis=1)


def notebook_inputs():
    k, m, n, p, beta = 1, 1, 1, 2, 1e4
    lam = gaussian_lam(lattice_q(NOTEBOOK_ND, NOTEBOOK_A, 1))
    sx2 = np.array([1.0, 2.0]) * k / m
    sy2 = np.array([1.0, 0.5]) / k
    return lam, sx2, sy2, 1e-3, p * n / (k * beta)


# ----------------------------------------------------------------------- the root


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
    c, _ = ansatz_solution(np.full(N, lam), [sx2], [sy2], r, delta, [gamma])
    alpha = lam * sx2
    h = lam * alpha / (1 + r * alpha)
    assert c[0, 0] == pytest.approx(isotropic_root(h, gamma**2 * sy2, delta), rel=1e-10)
    if gamma == 0:
        assert c[0, 0] == pytest.approx(h + delta, rel=1e-12)


def test_vanishing_delta_matches_the_quadratic():
    # tex eq:isotropic-solution: c = [h + sqrt(h^2 + 4 s h)] / 2 as delta -> 0
    h, s = 0.37, 1.7
    c, _ = ansatz_solution(np.ones(20), [h], [s], 0.0, 1e-12, [1.0])  # lam = 1, r = 0: h = sx2
    assert c[0, 0] == pytest.approx((h + math.sqrt(h**2 + 4 * s * h)) / 2, rel=1e-9)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0, 2.0])
def test_root_is_above_the_pole_with_positive_spectrum_on_the_notebook_lattice(gamma):
    lam, sx2, sy2, r, delta = notebook_inputs()
    c, pole = ansatz_solution(lam, sx2, sy2, r, delta, [gamma])
    for mu in range(2):
        h = pi_lam(lam, sx2[mu], 0.0, r)
        s = gamma**2 * sy2[mu]
        assert c[0, mu] > pole[0, mu]
        d = solve_mode(lam, sx2[mu], s, 0.0, r, delta).d
        assert (d > 0).all()
        # the defining self-consistency: c = mean(lam d) + delta
        assert np.mean(lam * d) + delta == pytest.approx(c[0, mu], rel=1e-9)
        # independent of the solver: one sign change of the residual above the pole, bracketing c
        grid = pole[0, mu] + np.logspace(-12, 2, 6000)
        flips = np.flatnonzero(np.diff(np.sign(residual(grid, h, s, delta))))
        assert len(flips) == 1
        assert grid[flips[0]] <= c[0, mu] <= grid[flips[0] + 1]


def test_roots_between_poles_exist_but_lie_below_the_physical_branch():
    """Between adjacent poles f runs from -inf to +inf, so there is a root there (the old solver
    accepted such roots, c > 0 being its only criterion); it lies below the top pole, where
    d_q < 0 for the top frequency."""
    lam, sx2, sy2, r, delta = notebook_inputs()
    gamma, mu = 1.0, 0
    c, pole = ansatz_solution(lam, sx2, sy2, r, delta, [gamma])
    h = pi_lam(lam, sx2[mu], 0.0, r)
    s = gamma**2 * sy2[mu]
    poles = np.sqrt(s * np.unique(h))  # ascending
    lo, hi = poles[-2], poles[-1]
    assert hi == pytest.approx(pole[0, mu])
    f = residual(np.array([lo * (1 + 1e-9), hi * (1 - 1e-9)]), h, s, delta)
    assert f[0] < 0 < f[1]  # a root lies strictly between the two poles
    assert hi < c[0, mu]


def test_roots_have_one_row_per_gamma_and_column_per_mode():
    c, pole = ansatz_solution(
        np.ones(8), [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 0.0, 0.1, np.linspace(0, 2, 5)
    )
    assert c.shape == pole.shape == (5, 3)
    assert (np.diff(c, axis=0) > 0).all()  # a stronger target raises c
    assert (c > pole).all()


def test_pole_is_gamma_sy_sqrt_max_h():
    lam = np.array([0.5, 1.0, 0.2])
    _, pole = ansatz_solution(lam, [2.0], [3.0], 0.1, 0.01, [0.0, 2.0])
    h = pi_lam(lam, 2.0, 0.0, 0.1)
    assert pole[0, 0] == 0.0
    assert pole[1, 0] == pytest.approx(2.0 * math.sqrt(3.0 * h.max()))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"lam": np.array([1.0, -0.1])}, "lam"),
        ({"r": -1e-3}, "r must be"),
        ({"r": float("nan")}, "r must be"),
        ({"sx2": [1.0, -1.0]}, "sx2"),
        ({"sy2": [1.0, -1.0]}, "sy2"),
        ({"gammas": [0.0, -0.5]}, "gammas"),
        ({"sx2": 1.0}, "1-D"),
        ({"gammas": 1.0}, "1-D"),
        ({"lam": np.ones((4, 2))}, "1-D"),
        ({"sx2": [1.0], "sy2": [1.0, 1.0]}, "same shape"),
        ({"delta": 0.0}, "delta"),
        ({"delta": float("nan")}, "delta"),
        ({"r": float("inf")}, "r must be finite"),
        ({"gammas": []}, "gammas must not be empty"),
        ({"sx2": [], "sy2": []}, "sx2 must not be empty"),
        ({"lam": np.array([])}, "lam must not be empty"),
    ],
)
def test_invalid_inputs_are_rejected(kwargs, match):
    args = {"lam": np.ones(8), "sx2": [1.0, 1.0], "sy2": [1.0, 1.0], "r": 0.0, "delta": 0.1}
    args["gammas"] = [0.5]
    with pytest.raises(ValueError, match=match):
        ansatz_solution(**{**args, **kwargs})


# ----------------------------------------------------------------------- the q-grid


def test_lattice_has_Nd_to_the_d_modes_and_is_symmetric():
    Nd, a = 8, 0.5
    q = lattice_q(Nd, a, 2)
    assert q.shape == (Nd**2, 2)
    assert q.dtype == np.float64
    assert np.abs(q).max() <= math.pi / a + 1e-12
    rows = {tuple(np.round(row, 9)) for row in q}
    assert len(rows) == Nd**2  # no repeated mode
    for row in q:
        if (row == -math.pi / a).any():
            continue  # the Nyquist mode has no partner on the grid
        assert tuple(np.round(-row, 9)) in rows


def test_lattice_is_2pi_over_L_times_integers():
    Nd, a = 10, 0.3
    q = lattice_q(Nd, a, 1)[:, 0]
    assert np.allclose(np.sort(q * Nd * a / (2 * math.pi)), np.arange(-Nd // 2, Nd // 2))


def real_space_kernel(lam: np.ndarray, Nd: int, a: float) -> np.ndarray:
    """K_ij = (1/N) sum_q lam_q exp(i q (x_i - x_j)) on a 1-d periodic lattice."""
    q = lattice_q(Nd, a, 1)[:, 0]
    dx = a * (np.arange(Nd)[:, None] - np.arange(Nd)[None, :])
    return np.einsum("q,ijq->ij", lam, np.exp(1j * q[None, None, :] * dx[:, :, None])) / Nd


def test_constant_spectrum_gives_a_kernel_proportional_to_the_identity():
    Nd, a, lam0 = 12, 0.4, 0.8
    K = real_space_kernel(np.full(Nd, lam0), Nd, a)
    assert np.allclose(K, lam0 * np.eye(Nd), atol=1e-12)


def periodic_gaussian(dx: np.ndarray, width: float, L: float, images: int = 5) -> np.ndarray:
    """sum over periodic images of exp(-(dx + nL)^2 / (2 width^2))."""
    return sum(np.exp(-((dx + n * L) ** 2) / (2 * width**2)) for n in range(-images, images + 1))


@pytest.mark.parametrize("l", [1.0, 2.0])
def test_kernel_diagonal_and_rows_match_the_real_space_gaussian(l):
    """lam = exp(-q^2 / (2 l^2)) is the spectrum of a real-space Gaussian of width 1/l (not l):
    K_ij = a l / sqrt(2 pi) exp(-l^2 dx^2 / 2), periodised. a is small enough that the spectrum
    is negligible at the zone edge pi/a for both l."""
    Nd, a = 128, 0.25
    lam = gaussian_lam(lattice_q(Nd, a, 1), l=l)
    K = real_space_kernel(lam, Nd, a)
    assert np.allclose(K.imag, 0, atol=1e-12)
    assert np.allclose(np.diag(K).real, lam.mean(), rtol=1e-12)  # K_ii = (1/N) sum_q lam_q
    assert np.allclose(K.real, K.real.T)
    dx = a * np.arange(Nd)
    expected = a * l / math.sqrt(2 * math.pi) * periodic_gaussian(dx, 1 / l, Nd * a)
    assert np.allclose(K.real[0], expected, rtol=1e-6, atol=1e-7)
    assert lam.mean() == pytest.approx(a * l / math.sqrt(2 * math.pi), rel=1e-6)


# ----------------------------------------------------------------------- the notebook


def run_notebook(figure_dir: Path) -> None:
    """Execute the notebook; its figure lands in `figure_dir` (read from $LINEAR_ANSATZ_FIGURE_DIR)."""
    nb = nbformat.read(NOTEBOOK, 4)
    os.environ["LINEAR_ANSATZ_FIGURE_DIR"] = str(figure_dir)
    try:
        NotebookClient(
            nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(REPO)}}
        ).execute()
    finally:
        del os.environ["LINEAR_ANSATZ_FIGURE_DIR"]


def test_notebook_executes_and_saves_the_figure(tmp_path):
    try:
        run_notebook(tmp_path)
    except CellExecutionError as e:
        pytest.fail(f"the notebook raised:\n{e}")
    assert (tmp_path / "linear_ansatz_solutions.png").stat().st_size > 0
