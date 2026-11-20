"""Synthetic checks of scripts/large_data_theory.py: every prediction it makes for the large_data
run is first recovered here on a problem whose answer is known independently (the Wishart prior,
quadrature of the exact K = 1 density, exact Gaussian sampling of the readout, an explicit P x P
Phi, and synthetic chains with a known mean)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "latex" / "notes" / "scripts"))

import check_large_data_saddle_point as chk
import large_data_theory as th

from fct.large_data import phi_summary

N_SE = 4.0


def small_teacher(rng, P, D, widths):
    Z, W_X, W_Y = chk.teacher(rng, P, D, widths)
    return Z, W_X, W_Y, th.Moments(*chk.latent_moments(Z, W_X, W_Y))


def test_posterior_q_is_the_wishart_prior_when_the_data_are_switched_off():
    rng = np.random.default_rng(0)
    _, _, _, m = small_teacher(rng, P=30, D=20, widths=(1.0, 0.7, 0.4))
    lam, N = 1.3, 40
    post = th.posterior_q(m, N=N, D=20, beta=1e-9, lam=lam, c2=1.0, n_draws=200_000, rng=rng)
    mean = th.weighted_mean(post.Q, post.w)
    se = th.weighted_se(post.Q, post.w)
    assert np.all(np.abs(mean - m.Omega_X / lam) < N_SE * se)
    assert post.ess > 0.9 * len(post.w)  # proposal and target nearly coincide


def test_posterior_q_matches_quadrature_of_the_exact_k1_density():
    rng = np.random.default_rng(1)
    _, _, _, m = small_teacher(rng, P=9, D=5, widths=(1.0,))
    N, D, beta, lam = 6, 5, 12.0, 1.3
    exact = chk.exact_mean_q(N, D, beta, lam, m.Sigma_z[0, 0], m.Omega_X[0, 0], m.Omega_Y[0, 0])
    post = th.posterior_q(m, N=N, D=D, beta=beta, lam=lam, c2=1.0, n_draws=400_000, rng=rng)
    mean = th.weighted_mean(post.Q, post.w)[0, 0]
    se = th.weighted_se(post.Q, post.w)[0, 0]
    assert abs(mean - exact) < N_SE * se
    assert abs(exact - m.Omega_X[0, 0] / lam) > 20 * se  # the data move <q>: not vacuous


def sampled_readout_mse(rng, F, Fs, Y, Ys, kappa, lam, c, n_samples):
    """Train and held-out mse of readouts V drawn exactly from
    p(V | U) ~ exp(-lam/2 |V|^2 - N kappa / 2 |c F V / N - Y|^2), F (P, N) the train features,
    Fs those of held-out inputs with targets Ys."""
    N = F.shape[1]
    prec = lam * np.eye(N) + kappa * c**2 / N * F.T @ F
    mean = np.linalg.solve(prec, kappa * c * F.T @ Y)
    chol = np.linalg.cholesky(np.linalg.inv(prec))
    V = mean + np.einsum("ij,sjd->sid", chol, rng.normal(size=(n_samples, N, Y.shape[1])))
    out = []
    for feats, target in ((F, Y), (Fs, Ys)):
        mse = np.mean((c * np.einsum("pi,sid->spd", feats, V) / N - target) ** 2, axis=(1, 2))
        out.append((mse.mean(), mse.std(ddof=1) / np.sqrt(n_samples)))
    return out


def test_sample_mse_with_a_scaled_readout_carries_c2_in_its_variance_term():
    rng = np.random.default_rng(2)
    P, N, D, beta, lam = 11, 6, 7, 10.0, 1.3
    Z, W_X, W_Y, m = small_teacher(rng, P, D, (1.0, 0.7, 0.4))
    Zs = rng.uniform(size=(13, 3)) * np.array([1.0, 0.7, 0.4])
    c2 = float(D)
    u = rng.normal(size=(N, D)) / np.sqrt(lam) @ W_X / np.sqrt(D)
    Q = u.T @ u / N
    (train, train_se), (test, test_se) = sampled_readout_mse(
        rng, Z @ u.T, Zs @ u.T, Z @ W_Y.T, Zs @ W_Y.T, beta / (P * D), lam, np.sqrt(c2), 100_000
    )
    Sigma_test = Zs.T @ Zs / len(Zs)
    bias, var = th.mse_terms(Q, m, m.Sigma_z, N, D, beta, lam, c2)
    bias_t, var_t = th.mse_terms(Q, m, Sigma_test, N, D, beta, lam, c2)
    assert abs(train - (bias + var)) < N_SE * train_se
    assert abs(test - (bias_t + var_t)) < N_SE * test_se
    # the c2-less variance term (mse_formula called with the effective ridge) is far off
    tau_eff = lam * D / beta / c2
    wrong = chk.mse_formula(Q, tau_eff, lam, N, m.Sigma_z, m.Omega_Y)[1]
    assert abs(train - wrong) > 20 * train_se


def test_phi_statistics_from_q_equal_those_of_the_explicit_phi():
    rng = np.random.default_rng(3)
    P, K = 40, 3
    Z = rng.uniform(size=(P, K))
    A = rng.normal(size=(5, K, K))
    Q = A @ np.swapaxes(A, -1, -2) + 0.1 * np.eye(K)  # 5 positive-definite draws
    u = np.linalg.qr(rng.normal(size=(P, 2)))[0]
    stats = th.phi_statistics(Z, Q, u, n_eigs=3)
    Phi = Z @ Q @ Z.T  # (5, P, P)
    explicit = phi_summary(Phi)
    for name, value in explicit.items():
        np.testing.assert_allclose(stats[name], value, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(stats["phi_trace"], np.trace(Phi, axis1=1, axis2=2) / P)
    np.testing.assert_allclose(stats["phi_top_eigs"], np.linalg.eigvalsh(Phi)[:, ::-1][:, :3])
    np.testing.assert_allclose(stats["phi_proj"], np.einsum("pk,spq,qk->sk", u, Phi, u))


def test_debiased_mse_of_the_chain_average_recovers_the_mean_predictor():
    rng = np.random.default_rng(4)
    B, M, n_rep = 8, 500, 400
    mu, y = rng.normal(size=M), rng.normal(size=M)
    truth = np.mean((mu - y) ** 2)
    z = []
    for _ in range(n_rep):
        chain_means = mu + 0.7 * rng.normal(size=(B, M))  # chains centred on the posterior mean
        est, se = th.posterior_mean_mse(chain_means, y)
        z.append((est - truth) / se)
    z = np.asarray(z)
    # unbiased, and its jackknife SE is calibrated
    assert abs(z.mean()) < N_SE / np.sqrt(n_rep)
    assert 0.8 < z.std() < 1.25


def test_posterior_mean_mse_refuses_too_few_chains():
    with pytest.raises(ValueError, match="at least 3 chains"):
        th.posterior_mean_mse(np.zeros((2, 4)), np.zeros(4))


def test_prior_q_has_the_wishart_mean():
    rng = np.random.default_rng(5)
    _, _, _, m = small_teacher(rng, P=30, D=20, widths=(1.0, 0.7, 0.4))
    Q = th.prior_q(m, N=50, lam=1.3, n_draws=100_000, rng=rng)
    se = Q.std(axis=0) / np.sqrt(len(Q))
    assert np.all(np.abs(Q.mean(axis=0) - m.Omega_X / 1.3) < N_SE * se)


def test_euler_variance_factor_is_the_ar1_stationary_variance():
    rng = np.random.default_rng(6)
    H, step, beta, n = 0.8, 0.3, 2.0, 400_000
    x, xs = 0.0, np.empty(n)
    noise = np.sqrt(2 * step / beta) * rng.normal(size=n)
    for t in range(n):
        x = (1 - step * H) * x + noise[t]
        xs[t] = x
    measured = xs[1000:].var() * beta * H
    assert abs(measured / th.euler_variance_factor(H, step) - 1) < 0.02
    assert th.euler_variance_factor(H, 0.0) == 1.0
    with pytest.raises(ValueError, match="diverges"):
        th.euler_variance_factor(H, 2.5)


def test_the_latent_exponent_with_a_readout_gain_is_the_kernel_exponent_of_scaled_weights():
    # A readout gain c multiplies F, so Phi by c^2: the P x P exponent at U scaled by c is the
    # K x K exponent at c2 = c^2 (the density the importance sampler targets).
    rng = np.random.default_rng(7)
    P, N, D, beta, lam = 11, 6, 7, 4.0, 1.3
    Z, W_X, W_Y, m = small_teacher(rng, P, D, (1.0, 0.7, 0.4))
    U = rng.normal(size=(N, D))
    u = U @ W_X / np.sqrt(D)
    Q = u.T @ u / N
    for c2 in (1.0, float(D), 3.7):
        kernel = chk.exponent_kernel(np.sqrt(c2) * U, Z, W_X, W_Y, beta, lam)
        latent = chk.exponent_latent(Q, m.Sigma_z, m.Omega_Y, N, D, beta, lam, c2)
        assert abs(kernel - latent) < 1e-9 * max(1.0, abs(kernel))


def test_readout_euler_excess_weights_each_mode_by_its_share_of_the_variance():
    a, var, step, beta, lam = np.array([0.6, 0.2]), 0.08, 0.1, 10.0, 1.0
    expected = var * sum(
        ak / a.sum() * (1 / (1 - step * lam / (beta * (1 - ak)) / 2) - 1) for ak in a
    )
    assert th.readout_euler_excess(a, var, step, beta, lam) == pytest.approx(expected, rel=1e-12)
    assert th.readout_euler_excess(a, var, 0.0, beta, lam) == 0.0


def test_delta_method_se_of_a_linear_function_is_the_weighted_se():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(5000, 2, 2))
    w = rng.uniform(size=5000)
    w /= w.sum()

    def fun(A):
        return 2.0 * A[0, 1] - A[1, 1]

    expected = th.weighted_se(2.0 * X[:, 0, 1] - X[:, 1, 1], w)
    assert th.delta_method_se(fun, X, w) == pytest.approx(expected, rel=1e-6)


def test_beta_crossing_finds_the_root_and_refuses_a_bracket_without_one():
    def fun(b):
        return 1.0 / b

    assert th.beta_crossing(fun, 0.02, 1.0, 1e4) == pytest.approx(50.0, rel=1e-6)
    with pytest.raises(ValueError, match="no crossing"):
        th.beta_crossing(fun, 2.0, 1.0, 1e4)  # already below the level at the first point
    with pytest.raises(ValueError, match="no crossing"):
        th.beta_crossing(fun, 1e-6, 1.0, 1e4)  # never reaches it
