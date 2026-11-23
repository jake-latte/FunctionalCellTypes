"""The ansatz-restricted mean-field solve (`fct.ansatz_meanfield`): Φ_l and Φ̂_l diagonal in a fixed
orthonormal basis.

The oracles never call the code under test to build their reference:
- the general exact solve (`fct.linear_meanfield.solve_linear`), which the ansatz must equal when
  X Xᵀ and Y Yᵀ commute (both are then diagonal in a shared basis, and so is the saddle point);
- a backward shooting of the per-mode equations from φ_L down to σ_1, root-found by brentq per
  mode (the solver iterates them forwards from the prior);
- the restricted action itself, written with P × P matrices and differentiated by autograd
  (slogdet of I + T Σ), whose gradient in the diagonal coordinates must vanish at the solution.
"""

import dataclasses
import warnings

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.ansatz_meanfield as am
import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import Dataset
from fct.model import make_net

F64 = {"device": "cpu", "dtype": torch.float64}
TIGHT = lin.IterationSettings(tol=1e-13, eta=1.0, eta_min=1e-6, max_sweeps=20_000)


def seeded(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def silent(_msg):
    pass


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def commuting_data(P, D_in, x_eig, y_eig, seed):
    """X (P, D_in), Y (P, P) with X Xᵀ / D_in = U diag(x_eig, 0...) Uᵀ and Y Yᵀ = U diag(y_eig) Uᵀ
    for one random orthonormal U: a shared eigenbasis; modes D_in..P-1 carry no input."""
    U, _ = torch.linalg.qr(torch.randn(P, P, generator=seeded(seed), **F64))
    X = U[:, :D_in] * (torch.tensor(x_eig, **F64) * D_in).sqrt()
    Y = U * torch.tensor(y_eig, **F64).sqrt()
    return X, Y


X_EIG = [0.4, 0.7, 1.0, 1.3, 1.6, 2.0]
Y_EIG = [0.5, 1.0, 2.0, 0.0, 0.3, 1.5, 1.0, 0.7, 0.0, 2.0]  # last four modes: no input
READOUT_GAIN = {"N": 1.0, "sqrt_D_over_N": float(np.sqrt(len(Y_EIG)))}


def problem(X, Y, L, readout, gamma, lambda_r=0.2, beta=40.0, g=1.1):
    """The exact solve's problem (`fct.meanfield.linear_problem`), with alpha and the learning
    prefactor left to the network so that the readout gain changes them."""
    cfg = MeanFieldConfig(beta=beta)
    return mf.linear_problem(
        X, Y, L, 1.0, lambda_r, g, cfg, mf.action_readout_gain(readout, Y.shape[1]), gamma=gamma
    )


def general_kernels(prob):
    return lin.solve_linear(prob, TIGHT).Phi


# ----------------------------------------------------------------------------- the main test
@pytest.mark.parametrize("readout", ["N", "sqrt_D_over_N"])
@pytest.mark.parametrize("gamma", [0.0, 1 / 8, 1.0])
@pytest.mark.parametrize("L", [1, 2, 3])
def test_when_xx_and_yy_commute_the_ansatz_is_the_general_solve(L, gamma, readout):
    X, Y = commuting_data(10, 6, X_EIG, Y_EIG, seed=3)
    prob = problem(X, Y, L, readout, gamma)
    Phi = general_kernels(prob)
    for name in am.BASES:
        result = am.solve_ansatz(prob, am.ansatz_basis(prob, name), TIGHT)
        for l in range(L):
            assert rel(result.Phi[l], Phi[l]) < 1e-8, (name, l)
        distance = am.ansatz_distance(Phi, result)
        assert distance.kernel.max() < 1e-8
        assert distance.predictor < 1e-8
        assert distance.mse_ansatz == pytest.approx(distance.mse_general, rel=1e-8)


def test_a_degenerate_input_spectrum_is_resolved_by_the_targets():
    """X Xᵀ with a repeated eigenvalue: eigh's basis of that span is arbitrary, and Y Yᵀ is not
    diagonal in it; the basis must diagonalise Y Yᵀ inside the span to be the shared one."""
    X, Y = commuting_data(8, 5, [1.0, 1.0, 1.0, 0.5, 2.0], [0.2, 1.0, 3.0, 0.4, 0.8, 0, 0, 1], 7)
    prob = problem(X, Y, 2, "N", 1 / 8)
    U = am.ansatz_basis(prob, "xx")
    YY = U.T @ prob.Y @ prob.Y.T @ U
    assert (YY - torch.diag(torch.diagonal(YY))).norm() < 1e-12 * YY.norm()
    result = am.solve_ansatz(prob, U, TIGHT)
    Phi = general_kernels(prob)
    assert max(rel(result.Phi[l], Phi[l]) for l in range(2)) < 1e-8


def test_the_bases_are_orthonormal_and_ordered_by_their_eigenvalues():
    X, Y = gaussian_teacher(12, 4, 3, 2, seed=5)
    prob = problem(X, Y, 1, "N", 0.0)
    for name, A in [("xx", prob.Phi0), ("yy", prob.Y @ prob.Y.T)]:
        U = am.ansatz_basis(prob, name)
        torch.testing.assert_close(U.T @ U, torch.eye(12, **F64), atol=1e-13, rtol=0)
        d = torch.diagonal(U.T @ A @ U)
        assert (d[:-1] >= d[1:] - 1e-12 * d[0]).all()


# ----------------------------------------------------------------------------- per-mode oracle
def shoot(phi_L, x, y, L, s0, s, alpha, c, gamma, lam):
    """σ_1 - s0 x of the per-mode chain run backwards from the last kernel φ_L: (c) gives h_L,
    (a) solved for the prior gives σ_l = φ_l / (1 - t_l φ_l), σ_l = s φ_{l-1} gives the kernel
    below, (b) its tilt. Zero exactly at a solution of the 2L per-mode equations. A sign change in a
    narrow bracket around the solver's φ_L proves a root there, not that it is the only one."""
    phi = phi_L
    t = -2 * c * y / (alpha + phi) ** 2 + gamma / (alpha + phi) + lam
    for layer in range(L, 0, -1):
        sigma = phi / (1 - t * phi)
        if layer > 1:
            phi = sigma / s
            t = s * t / (1 + sigma * t) + lam
    return sigma - s0 * x


@pytest.mark.parametrize("L", [1, 2, 3])
def test_every_mode_is_a_root_of_the_per_mode_equations(L):
    X, Y = commuting_data(10, 6, X_EIG, Y_EIG, seed=3)
    prob = problem(X, Y, L, "sqrt_D_over_N", 1 / 8)
    U = am.ansatz_basis(prob, "xx")
    result = am.solve_ansatz(prob, U, TIGHT)
    x = torch.diagonal(U.T @ prob.Phi0 @ U).numpy()
    y = torch.diagonal(U.T @ prob.Y @ prob.Y.T @ U).numpy()
    k = (prob.prior_scale, prob.s, prob.alpha, prob.learning_prefactor, prob.gamma, prob.rate_tilt)
    phi_L = result.phi[-1].numpy()
    n_checked = 0
    for mode in range(10):
        if x[mode] < 1e-10:
            assert np.abs(result.phi[:, mode].numpy()).max() < 1e-14
            continue
        args = (x[mode], y[mode], L, *k)
        lo, hi = 0.999 * phi_L[mode], 1.001 * phi_L[mode]
        assert shoot(lo, *args) * shoot(hi, *args) < 0
        root = scipy.optimize.brentq(shoot, lo, hi, args=args, xtol=1e-15, rtol=1e-15)
        assert root == pytest.approx(phi_L[mode], rel=1e-10)
        n_checked += 1
    assert n_checked == 6


def test_modes_without_input_carry_no_kernel_and_their_tilts_follow_the_null_recursion():
    X, Y = commuting_data(10, 6, X_EIG, Y_EIG, seed=3)
    prob = problem(X, Y, 3, "N", 1 / 8)
    U = am.ansatz_basis(prob, "xx")
    result = am.solve_ansatz(prob, U, TIGHT)
    y = torch.diagonal(U.T @ prob.Y @ prob.Y.T @ U)
    null = torch.diagonal(U.T @ prob.Phi0 @ U) < 1e-10
    a, c, s, lam = prob.alpha, prob.learning_prefactor, prob.s, prob.rate_tilt
    h = -2 * c * y[null] / a**2 + prob.gamma / a
    torch.testing.assert_close(result.h[-1, null], h, rtol=1e-12, atol=0)
    for l in (1, 0):
        h = s * (h + lam)
        torch.testing.assert_close(result.h[l, null], h, rtol=1e-12, atol=0)


# ----------------------------------------------------------------------------- non-commuting data
def gaussian_teacher(P, D_in, D_out, K, seed):
    """Task (ii): X = Z W_Xᵀ, Y = Z W_Yᵀ with centred latents and Gaussian maps; X Xᵀ and Y Yᵀ
    do not commute."""
    gen = seeded(seed)
    Z = 2 * torch.rand(P, K, generator=gen, **F64) - 1
    Z = Z - Z.mean(0)
    W_X = torch.randn(D_in, K, generator=gen, **F64) / np.sqrt(K)
    W_Y = torch.randn(D_out, K, generator=gen, **F64) / np.sqrt(K)
    return Z @ W_X.T, Z @ W_Y.T


def restricted_action(prob, U, phi, h):
    """S of `fct.linear_meanfield` at Φ_l = U diag(φ_l) Uᵀ, Φ̂_l = U diag(h_l) Uᵀ, with P × P
    matrices: -½ Σ Tr Φ Φ̂ + c Tr Yᵀ(αI + Φ_L)⁻¹Y + (γ/2) ln det(αI + Φ_L) + ½ Σ ln det(I + T Σ)."""
    eye = torch.eye(U.shape[0], **F64)
    mats = [U @ torch.diag(p) @ U.T for p in phi]
    S = -0.5 * (phi * h).sum()
    M = prob.alpha * eye + mats[-1]
    S = S + prob.learning_prefactor * torch.trace(prob.Y.T @ torch.linalg.solve(M, prob.Y))
    S = S + 0.5 * prob.gamma * torch.linalg.slogdet(M)[1]
    for l in range(prob.L):
        Sigma = prob.prior_scale * prob.Phi0 if l == 0 else prob.s * mats[l - 1]
        T = U @ torch.diag(h[l] + prob.rate_tilt) @ U.T
        S = S + 0.5 * torch.linalg.slogdet(eye + T @ Sigma)[1]
    return S


@pytest.mark.parametrize("name", am.BASES)
@pytest.mark.parametrize("L", [1, 2])
def test_on_non_commuting_data_the_ansatz_is_off_the_general_solve_but_restricted_stationary(
    L, name
):
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, L, "N", 1 / 8, beta=10.0)
    YY = prob.Y @ prob.Y.T
    assert (prob.Phi0 @ YY - YY @ prob.Phi0).norm() > 1e-2 * prob.Phi0.norm() * YY.norm()
    U = am.ansatz_basis(prob, name)
    result = am.solve_ansatz(prob, U, TIGHT)
    distance = am.ansatz_distance(general_kernels(prob), result)
    assert (distance.kernel > 1e-6).all() and distance.predictor > 1e-6

    phi = result.phi.clone().requires_grad_(True)
    h = result.h.clone().requires_grad_(True)
    d_phi, d_h = torch.autograd.grad(restricted_action(prob, U, phi, h), (phi, h))
    # ∂S/∂h = ½(φ^a - φ) on the scale of the kernels, ∂S/∂φ = -½(h - G(φ)) on that of the tilts
    assert d_h.abs().max() < 1e-10 * result.phi.abs().max()
    assert d_phi.abs().max() < 1e-10 * (result.h.abs().max() + prob.rate_tilt)


def test_in_a_basis_that_does_not_diagonalise_xx_the_first_layer_couples_the_modes():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 1, "N", 0.0, beta=10.0)
    assert not am.decouples(prob, am.ansatz_basis(prob, "yy"))
    assert am.decouples(prob, am.ansatz_basis(prob, "xx"))


# ----------------------------------------------------------------------------- the result
def test_the_kernels_are_reconstructed_in_the_basis_and_the_history_is_per_sweep():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 2, "N", 1 / 8, beta=10.0)
    U = am.ansatz_basis(prob, "xx")
    result = am.solve_ansatz(prob, U, TIGHT)
    for l in range(2):
        torch.testing.assert_close(result.Phi[l], U @ torch.diag(result.phi[l]) @ U.T)
        torch.testing.assert_close(result.Phi_hat[l], U @ torch.diag(result.h[l]) @ U.T)
    n = len(result.history["resid"])
    assert n >= 1 and all(len(v) == n for v in result.history.values())
    assert result.history["resid"][-1].max() < TIGHT.tol
    assert result.n_sweeps == n


def test_the_distance_is_zero_against_itself_and_relative_frobenius_otherwise():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 2, "N", 1 / 8, beta=10.0)
    result = am.solve_ansatz(prob, am.ansatz_basis(prob, "xx"), TIGHT)
    same = am.ansatz_distance(result.Phi, result)
    assert same.kernel.max() == 0 and same.predictor == 0
    other = 1.1 * result.Phi
    d = am.ansatz_distance(other, result)
    np.testing.assert_allclose(d.kernel, 0.1 / 1.1, rtol=1e-12)


def test_the_distance_relative_to_the_learned_part():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 1, "N", 1 / 8, beta=10.0)
    general = general_kernels(prob)
    prior = lin.reference_saddle(prob, TIGHT).Phi
    result = am.solve_ansatz(prob, am.ansatz_basis(prob, "xx"), TIGHT)
    d = am.ansatz_distance(general, result, prior=prior)
    expected = ((result.Phi - general).norm() / (general - prior).norm()).item()
    assert d.of_learned[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("L", [2, 3])
def test_compare_bases_on_commuting_data_reports_round_off_whatever_the_settings_acceleration(
    L, gamma
):
    """The general solves in `compare_bases` are Picard like the ansatz solve, so where the two
    agree exactly the distance is round-off, not the error of an Anderson solve (about 1e-10 at
    linear_tol 1e-10: the settings' default acceleration would have put that floor under it)."""
    X, Y = commuting_data(10, 6, X_EIG, Y_EIG, seed=3)
    prob = problem(X, Y, L, "N", gamma)
    settings = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10_000)
    assert settings.accel == "anderson"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        d = am.compare_bases(prob, settings, bases=("xx",)).distance["xx"]
    assert d.kernel.max() < 1e-13 and d.of_learned.max() < 1e-13, (d.kernel, d.of_learned)


# ----------------------------------------------------------------------------- failing loudly
def test_a_basis_that_is_not_orthonormal_is_refused():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 1, "N", 0.0)
    with pytest.raises(ValueError, match="orthonormal"):
        am.solve_ansatz(prob, 1.01 * torch.eye(12, **F64), TIGHT)
    with pytest.raises(ValueError, match="P x P"):
        am.solve_ansatz(prob, torch.eye(11, **F64), TIGHT)
    with pytest.raises(ValueError, match="basis"):
        am.ansatz_basis(prob, "zz")


@pytest.mark.parametrize("name", am.BASES)
def test_a_prior_that_is_not_normalisable_raises(name):
    """In the yy basis layer 1 is coupled, and its normalisability is decided on Φ0's range."""
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 1, "N", 0.0, lambda_r=-50.0)
    with pytest.raises(lin.LinearIterationError, match="not normalisable in layer 0"):
        am.solve_ansatz(prob, am.ansatz_basis(prob, name), TIGHT)


def test_the_sweep_cap_raises():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 3, "N", 1 / 8, beta=10.0)
    capped = lin.IterationSettings(tol=1e-15, eta=1.0, eta_min=1e-6, max_sweeps=2)
    with pytest.raises(lin.LinearIterationError, match="max_sweeps"):
        am.solve_ansatz(prob, am.ansatz_basis(prob, "xx"), capped)


# ----------------------------------------------------------------------------- the problem
def small_config(**meanfield):
    return Config(
        data=DataConfig(P=12, D_in=8),
        net=NetConfig(N=16, L=2, phi="id", readout="sqrt_D_over_N"),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=1e-2),
        meanfield=MeanFieldConfig(beta=10.0, **meanfield),
        device="cpu",
    )


def small_dataset(cfg, dtype):
    x = torch.randn(cfg.data.P, cfg.data.D_in, generator=seeded(60), **F64)
    y = torch.randn(cfg.data.P, cfg.data.d, generator=seeded(61), **F64)
    return Dataset(x=x.to(dtype), y=y.to(dtype), Q=None, period=None)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("n_points", [None, 9])
def test_the_config_problem_is_the_one_run_meanfield_solves(tmp_path, n_points, dtype):
    """All points or a subset (alpha from the subset), and float32 data as the presets train on."""
    cfg = small_config(n_points=n_points)
    dataset = small_dataset(cfg, dtype)
    net = make_net(cfg.net, cfg.data.D_in, cfg.data.d, "cpu", dtype)
    expected = mf.run_meanfield(cfg, dataset, net, tmp_path, log=silent)
    prob, settings = mf.config_linear_problem(cfg, dataset)
    assert settings.tol == cfg.meanfield.solver.linear_tol
    assert prob.gamma == cfg.data.d / cfg.net.N
    assert prob.Phi0.shape[0] == (n_points or cfg.data.P) and prob.Phi0.dtype == torch.float64
    torch.testing.assert_close(lin.solve_linear(prob, settings).Phi, expected.Phi, rtol=0, atol=0)


def test_the_config_problem_makes_run_meanfields_refusals():
    dataset = small_dataset(small_config(), torch.float64)
    tanh = small_config().model_copy(
        update={"net": NetConfig(N=16, L=2, phi="tanh", readout="sqrt_D_over_N")}
    )
    with pytest.raises(mf.NonlinearMeanFieldDeferred):
        mf.config_linear_problem(tanh, dataset)
    with pytest.raises(mf.SampledLinearSingleSiteDisabled):
        mf.config_linear_problem(small_config(linear_single_site="sampled"), dataset)
    with pytest.raises(ValueError, match="n_points"):
        mf.config_linear_problem(small_config(n_points=13), dataset)
    with pytest.raises(ValueError, match="dataset has P=12"):
        mf.config_linear_problem(
            small_config().model_copy(update={"data": DataConfig(P=13, D_in=8)}), dataset
        )


def test_linear_problem_refuses_a_sampled_single_site():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    with pytest.raises(mf.SampledLinearSingleSiteDisabled):
        mf.linear_problem(X, Y, 1, 1.0, 0.0, 1.0, MeanFieldConfig(linear_single_site="sampled"),
                          gamma=0.0)  # fmt: skip


# ----------------------------------------------------------------------------- shared rules
def test_the_coupled_first_layer_equals_the_per_mode_one_on_a_decoupling_basis():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 2, "N", 1 / 8)
    U = am.ansatz_basis(prob, "xx")
    mp = am.mode_problem(prob, U)
    assert mp.sigma1 is not None
    w, basis = lin.range_basis(prob.Phi0, prob.Y)
    coupled = dataclasses.replace(
        mp, sigma1=None, W=U.T @ basis.V_r, Sigma_r=torch.diag(prob.prior_scale * w)
    )
    t1 = 0.3 * torch.rand(12, generator=seeded(4), **F64) - 0.1
    per_mode = am.first_layer_kernel(mp, t1)
    torch.testing.assert_close(am.first_layer_kernel(coupled, t1), per_mode, rtol=0, atol=1e-13)


@pytest.mark.parametrize("L", [1, 2, 3])
def test_on_commuting_data_the_ansatz_takes_the_general_iterations_sweeps(L):
    """The iteration rules are duplicated from fct.linear_meanfield's damped iteration (accel
    "none"; the ansatz is never accelerated): the same damping, halvings and residuals, sweep for
    sweep, where the general iteration stays diagonal. γ = 1 with a small alpha makes the
    iteration halve η and take hundreds of sweeps."""
    X, Y = commuting_data(10, 6, X_EIG, Y_EIG, seed=3)
    cfg = MeanFieldConfig(prior_scale=1.0, alpha=0.05, learning_prefactor=0.5, rate_tilt=0.0)
    prob = mf.linear_problem(X, Y, L, 1.0, 0.0, 1.0, cfg, gamma=1.0)
    settings = lin.IterationSettings(
        tol=1e-11, eta=1.0, eta_min=1e-6, max_sweeps=5000, accel="none"
    )
    general = []
    lin.solve_linear(prob, settings, lambda _k, sw: general.append(sw), lin.Reference(None, 0))
    h = am.solve_ansatz(prob, am.ansatz_basis(prob, "xx"), settings).history
    assert len(h["resid"]) == len(general) > 20
    assert h["eta"] == [sw.eta for sw in general]
    assert h["n_halved"] == [sw.n_halved for sw in general]
    assert sum(h["n_halved"]) > 0
    resid_general = np.array([sw.point.resid for sw in general])
    np.testing.assert_allclose(np.array(h["resid"]), resid_general, rtol=1e-6, atol=1e-14)


# ----------------------------------------------------------------------------- learned floor
def test_the_distance_relative_to_an_unresolved_learned_part_is_flagged_not_divided():
    X, Y = gaussian_teacher(12, 4, 3, 3, seed=11)
    prob = problem(X, Y, 1, "N", 1 / 8, beta=10.0)
    result = am.solve_ansatz(prob, am.ansatz_basis(prob, "xx"), TIGHT)
    general = general_kernels(prob)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning, match="resolution floor"):
        d = am.ansatz_distance(general, result, prior=general.clone())
    assert not d.learned_resolved.any() and np.isnan(d.of_learned).all()
    resolved = am.ansatz_distance(general, result, prior=lin.reference_saddle(prob, TIGHT).Phi)
    assert resolved.learned_resolved.all() and np.isfinite(resolved.of_learned).all()
