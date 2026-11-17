"""fct.large_data on synthetic data with a known answer: AR(1) chains of known integrated
autocorrelation time, iid and shifted chains for R-hat and the energy test, chains with a shared
component, networks of known weights for Phi, and teachers whose Gram matrices commute (or not)
for the data spectra. Every random draw is seeded."""

import math

import numpy as np
import pytest
import torch
from scipy import signal, stats

from fct import large_data as ld
from fct.config import NetConfig
from fct.model import MLP, EnsembleMLP, make_net
from fct.train import LossCoefficients, compute_loss

CPU, F64 = torch.device("cpu"), torch.float64


def ar1(rng: np.random.Generator, rho: float, shape: tuple[int, ...], x0=None) -> np.ndarray:
    """Stationary AR(1) chains along the last axis, x_t = rho x_{t-1} + sqrt(1 - rho^2) e_t with
    unit marginal variance, so tau_int = (1 + rho) / (1 - rho). `x0` (shape[:-1]) fixes the first
    value of each chain (default: a stationary N(0, 1) draw)."""
    noise = rng.standard_normal(shape)
    first = noise[..., 0] if x0 is None else np.asarray(x0, dtype=float)
    # Direct-form-II state rho * x_0 makes the filter's first output rho x_0 + c e_1.
    c = math.sqrt(1 - rho**2)
    rest, _ = signal.lfilter([c], [1, -rho], noise[..., 1:], axis=-1, zi=rho * first[..., None])
    return np.concatenate([first[..., None], rest], axis=-1)


# --- 1. integrated autocorrelation time and ESS --------------------------------------------


def test_autocorrelation_of_white_noise_is_a_delta():
    x = np.random.default_rng(0).standard_normal(4000)
    rho = ld.autocorrelation(x)
    assert rho.shape == (4000,) and rho[0] == pytest.approx(1.0)
    assert np.abs(rho[1:20]).max() < 4 / math.sqrt(4000)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8, 0.9])
def test_tau_int_recovers_the_ar1_value_within_its_standard_error(rho):
    """The estimator's SE is the spread of its estimates over 200 seeded replicate chains; the
    mean estimate lies within one SE of tau = (1 + rho)/(1 - rho) (the bias is well under the
    SE), and so does the ESS = S / tau."""
    S, R = 2000, 200
    tau = (1 + rho) / (1 - rho)
    chains = ar1(np.random.default_rng(1), rho, (R, S))
    tau_hat = ld.integrated_autocorr_time(chains)
    assert tau_hat.shape == (R,)
    se = tau_hat.std(ddof=1)
    assert abs(tau_hat.mean() - tau) < se
    assert abs(tau_hat[0] - tau) < 3 * se
    ess = ld.effective_sample_size(chains)
    np.testing.assert_allclose(ess, S / tau_hat)
    assert abs(np.mean(ess) - S / tau) < 3 * ess.std(ddof=1)


def test_tau_int_of_a_single_dense_record():
    """A dense, evenly spaced record (a loss history) is a 1-d array: one chain, a scalar tau."""
    x = ar1(np.random.default_rng(2), 0.95, (20000,))
    tau_hat = ld.integrated_autocorr_time(x)
    assert np.ndim(tau_hat) == 0
    assert tau_hat == pytest.approx(39.0, rel=0.25)


@pytest.mark.parametrize("rho", [0.0, 0.7])
def test_multichain_ess_recovers_b_s_over_tau(rho):
    """B chains of S samples carry B S / tau independent draws; the SE is again the spread over
    seeded replicate ensembles."""
    B, S, R = 8, 1000, 40
    tau = (1 + rho) / (1 - rho)
    reps = ar1(np.random.default_rng(3), rho, (R, B, S))
    for split, rank in [(False, False), (True, True)]:
        ess = np.array([ld.multichain_ess(c, split=split, rank_normalise=rank) for c in reps])
        se = ess.std(ddof=1)
        assert abs(ess.mean() - B * S / tau) < 1.5 * se, (split, rank)


def test_within_chain_measures_refuse_single_samples():
    one = np.zeros((5, 1))
    for f in (ld.integrated_autocorr_time, ld.effective_sample_size, ld.multichain_ess):
        with pytest.raises(ValueError, match="S = 1"):
            f(one)


def test_tau_int_refuses_a_constant_chain():
    chains = np.vstack([np.random.default_rng(0).standard_normal(50), np.ones(50)])
    with pytest.raises(ValueError, match="chain 1 is constant"):
        ld.integrated_autocorr_time(chains)


def test_tau_int_validates_the_shape():
    with pytest.raises(ValueError, match="theta"):
        ld.integrated_autocorr_time(np.zeros((2, 3, 4)))


# --- 2. rank-normalised split-R-hat ---------------------------------------------------------


def test_rhat_is_about_one_for_iid_chains():
    theta = np.random.default_rng(4).standard_normal((4, 1000))
    r = ld.rhat(theta)
    assert r.bulk < 1.01 and r.folded < 1.01 and r.rhat == max(r.bulk, r.folded)
    assert abs(ld.split_rhat(theta) - 1) < 0.01


def test_rhat_detects_a_chain_with_a_shifted_mean():
    """One chain of four two standard deviations off (one off by one sd gives about 1.09: the
    rank normalisation compresses the shift)."""
    theta = np.random.default_rng(5).standard_normal((4, 1000))
    theta[0] += 2.0
    assert ld.rhat(theta).bulk > 1.1


def test_rhat_detects_a_non_stationary_chain_by_splitting():
    """A chain drifting from -1 to 1 has the right overall mean but different halves."""
    theta = np.random.default_rng(6).standard_normal((4, 1000)) * 0.3
    theta[0] += np.linspace(-1, 1, 1000)
    assert ld.rhat(theta).bulk > 1.1


def test_folded_rhat_detects_a_chain_with_inflated_variance():
    """Same mean, three times the spread: the location (bulk) statistic barely moves, the folded
    |theta - median| sees the scale difference."""
    theta = np.random.default_rng(7).standard_normal((4, 1000))
    theta[0] *= 3.0
    r = ld.rhat(theta)
    assert r.bulk < 1.05
    assert r.folded > 1.1 and r.rhat == r.folded


def test_rhat_refuses_too_few_samples():
    with pytest.raises(ValueError, match="S = 1"):
        ld.rhat(np.zeros((4, 1)))
    with pytest.raises(ValueError, match="S >= 4"):
        ld.rhat(np.random.default_rng(0).standard_normal((4, 3)))
    with pytest.raises(ValueError, match="B >= 2"):
        ld.rhat(np.zeros((1, 10)))


# --- 3. between-chain energy permutation test -----------------------------------------------


def test_energy_distance_matches_its_definition():
    rng = np.random.default_rng(8)
    a, b = rng.standard_normal((5, 2)), rng.standard_normal((7, 2)) + 1

    def mean_dist(u, v):
        return np.mean([np.linalg.norm(p - q) for p in u for q in v])

    expected = 2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)
    assert ld.energy_distance(a, b) == pytest.approx(expected)


def test_energy_test_is_calibrated_under_the_null():
    """iid chains from one distribution: chain 0's p-value over seeded repetitions is uniform
    (each repetition is independent, unlike the B p-values of one run)."""
    rng = np.random.default_rng(9)
    pvalues = [
        ld.energy_test(rng.standard_normal((4, 10, 3)), rng, n_permutations=199).pvalues[0]
        for _ in range(200)
    ]
    assert stats.kstest(pvalues, "uniform").pvalue > 0.01


def test_energy_test_detects_a_shifted_chain():
    rng = np.random.default_rng(10)
    samples = rng.standard_normal((6, 30, 3))
    samples[0] += 1.5
    result = ld.energy_test(samples, rng, n_permutations=499)
    assert result.pvalues.shape == (6,)
    assert result.pvalues[0] < 0.01 and result.pvalues.argmin() == 0


def test_energy_test_reports_ks_and_qq_and_is_seeded():
    samples = np.random.default_rng(11).standard_normal((8, 12, 2))
    first = ld.energy_test(samples, np.random.default_rng(0), n_permutations=99)
    again = ld.energy_test(samples, np.random.default_rng(0), n_permutations=99)
    np.testing.assert_array_equal(first.pvalues, again.pvalues)
    assert np.all((first.pvalues > 0) & (first.pvalues <= 1))
    assert first.ks_pvalue == pytest.approx(stats.kstest(first.pvalues, "uniform").pvalue)
    np.testing.assert_allclose(first.qq_uniform, (np.arange(8) + 0.5) / 8)
    np.testing.assert_array_equal(first.qq_observed, np.sort(first.pvalues))


def test_energy_test_accepts_a_scalar_observable_and_validates():
    rng = np.random.default_rng(12)
    assert ld.energy_test(rng.standard_normal((3, 10)), rng, n_permutations=19).pvalues.shape == (
        3,
    )
    with pytest.raises(ValueError, match="samples"):
        ld.energy_test(np.zeros((3, 4, 2, 2)), rng)
    with pytest.raises(ValueError, match="B >= 2"):
        ld.energy_test(np.zeros((1, 4, 2)), rng)
    with pytest.raises(TypeError, match="rng"):
        ld.energy_test(np.zeros((3, 4, 2)), 0)


# --- 4. cross-chain decorrelation -----------------------------------------------------------


def test_cross_chain_correlation_is_zero_for_independent_chains():
    theta = ar1(np.random.default_rng(13), 0.5, (8, 500))
    r = ld.cross_chain_correlation(theta)
    assert r.pairs.shape == (28,)
    assert abs(r.mean) < 3 * r.se


def test_cross_chain_correlation_detects_a_shared_component():
    """theta_b,s = c_s + e_b,s with equal variances: every pair correlates at about 1/2."""
    rng = np.random.default_rng(14)
    theta = rng.standard_normal(500) + rng.standard_normal((8, 500))
    r = ld.cross_chain_correlation(theta)
    assert r.mean == pytest.approx(0.5, abs=0.1)
    assert r.mean > 5 * r.se


def test_cross_chain_correlation_needs_samples_in_time():
    with pytest.raises(ValueError, match="S >= 3"):
        ld.cross_chain_correlation(np.zeros((4, 2)))


# --- 5. initialisation forgetting -----------------------------------------------------------


def test_initial_correlation_decays_like_the_ar1_memory():
    """Chains started at independent theta_0: corr(theta_s, theta_0) over chains is rho^s."""
    B, S, rho = 2000, 30, 0.8
    rng = np.random.default_rng(15)
    theta0 = rng.standard_normal(B)
    chains = ar1(rng, rho, (B, S + 1), x0=theta0)
    r = ld.initial_state_correlation(chains[:, 1:], theta0)
    assert r.r.shape == r.se.shape == (S,)
    expected = rho ** np.arange(1, S + 1)
    assert np.all(np.abs(r.r - expected) < 4 * r.se)
    assert abs(r.r[-1]) < 4 * r.se[-1]


def test_initial_correlation_works_for_one_sample_and_validates():
    rng = np.random.default_rng(16)
    assert ld.initial_state_correlation(
        rng.standard_normal((10, 1)), rng.standard_normal(10)
    ).r.shape == (1,)
    with pytest.raises(ValueError, match="theta0"):
        ld.initial_state_correlation(np.zeros((10, 3)), np.zeros(9))


# --- order parameter and observables --------------------------------------------------------


def _x(P: int, D: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(P, D, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _net(N=6, D=4, D_out=2, B=1, seed=0, phi="tanh") -> MLP | EnsembleMLP:
    return make_net(NetConfig(N=N, L=1, phi=phi, B=B, seed=seed), D, D_out, CPU, F64)


def test_order_parameter_equals_the_explicit_sum():
    gen = torch.Generator().manual_seed(1)
    N, D, P = 5, 3, 4
    U, V = torch.randn(N, D, dtype=F64, generator=gen), torch.randn(N, 2, dtype=F64, generator=gen)
    net = MLP.from_weights(U, [], V, g=1.0, phi=torch.tanh)
    X = _x(P, D)
    u, x = U.tolist(), X.tolist()  # plain floats: the reference shares no code with the library

    def phi_i(i: int, mu: int) -> float:
        return math.tanh(sum(u[i][d] * x[mu][d] for d in range(D)) / math.sqrt(D))

    explicit = torch.tensor(
        [
            [sum(phi_i(i, mu) * phi_i(i, nu) for i in range(N)) / N for nu in range(P)]
            for mu in range(P)
        ],
        dtype=F64,
    )
    torch.testing.assert_close(ld.order_parameter(net, X), explicit)
    torch.testing.assert_close(ld.order_parameter({"U": U}, X, phi=torch.tanh), explicit)


def test_order_parameter_batches_over_ensemble_members():
    ens, X = _net(B=3), _x(7, 4)
    phi = ld.order_parameter(ens, X)
    assert phi.shape == (3, 7, 7)
    for b in range(3):
        torch.testing.assert_close(phi[b], ld.order_parameter(ens.member(b), X))


def test_order_parameter_validates():
    with pytest.raises(ValueError, match="X"):
        ld.order_parameter(_net(), _x(5, 3))
    with pytest.raises(ValueError, match="L = 1"):
        ld.order_parameter(make_net(NetConfig(N=4, L=2), 4, 2, CPU, F64), _x(5, 4))
    with pytest.raises(ValueError, match="phi"):
        ld.order_parameter({"U": torch.zeros(3, 4, dtype=F64)}, _x(5, 4))


def _inputs(P=9, D=4, D_out=2, n_test=5, k=3) -> ld.ObservableInputs:
    x, y = _x(P, D, seed=2), _x(P, D_out, seed=3)
    return ld.observable_inputs(
        x, y, _x(n_test, D, seed=4), LossCoefficients(prior=0.1, rate=0.01), n_dirs=k, n_eigs=k
    )


def test_observables_match_their_definitions():
    net, inputs = _net(D=4), _inputs()
    obs = ld.observables(net, inputs)
    _, parts = compute_loss(net, inputs.x, inputs.y, inputs.coefficients)
    torch.testing.assert_close(obs["mse"], parts["mse"])
    torch.testing.assert_close(obs["loss"], parts["loss"])
    torch.testing.assert_close(obs["f_test"], net(inputs.x_test)[1].flatten())
    phi = ld.order_parameter(net, inputs.x)
    P = inputs.x.shape[0]
    torch.testing.assert_close(obs["phi_trace"], phi.trace() / P)
    torch.testing.assert_close(obs["phi_top_eigs"], torch.linalg.eigvalsh(phi).flip(0)[:3])
    u = inputs.u
    torch.testing.assert_close(obs["phi_proj"], torch.einsum("pk, pq, qk -> k", u, phi, u))


def test_observable_directions_are_the_top_left_singular_vectors_of_x():
    inputs = _inputs()
    u = torch.linalg.svd(inputs.x, full_matrices=False)[0][:, :3]
    torch.testing.assert_close(inputs.u.abs(), u.abs())


def test_observables_batch_over_members():
    ens, inputs = _net(B=3, D=4), _inputs()
    obs = ld.observables(ens, inputs)
    for b in range(3):
        single = ld.observables(ens.member(b), inputs)
        assert set(single) == set(obs)
        for name, value in single.items():
            torch.testing.assert_close(obs[name][b], value, msg=name)


def test_observables_of_a_state_dict_use_the_template():
    net, other, inputs = _net(D=4, seed=0), _net(D=4, seed=5), _inputs()
    from_state = ld.observables(other.state_dict(), inputs, template=net)
    for name, value in ld.observables(other, inputs).items():
        torch.testing.assert_close(from_state[name], value)
    torch.testing.assert_close(net.U, _net(D=4, seed=0).U)  # the template is untouched
    with pytest.raises(ValueError, match="template"):
        ld.observables(other.state_dict(), inputs)


def test_observable_inputs_validate_their_shapes():
    coef = LossCoefficients(prior=0.1, rate=0.0)
    with pytest.raises(ValueError, match="y"):
        ld.observable_inputs(_x(9, 4), _x(8, 2), _x(3, 4), coef)
    with pytest.raises(ValueError, match="x_test"):
        ld.observable_inputs(_x(9, 4), _x(9, 2), _x(3, 5), coef)
    with pytest.raises(ValueError, match="n_dirs"):
        ld.observable_inputs(_x(9, 4), _x(9, 2), _x(3, 4), coef, n_dirs=5)
    with pytest.raises(ValueError, match="x has D_in"):
        ld.observables(_net(D=3), _inputs())


# --- Phi across settings --------------------------------------------------------------------


def test_phi_summary_of_a_known_matrix():
    phi = np.array([[2.0, 0.5, -0.5], [0.5, 4.0, 1.5], [-0.5, 1.5, 6.0]])
    s = ld.phi_summary(phi)
    assert s["diag_mean"] == pytest.approx(4.0)
    assert s["diag_std"] == pytest.approx(np.std([2.0, 4.0, 6.0]))
    assert s["offdiag_mean"] == pytest.approx(0.5)
    assert s["offdiag_std"] == pytest.approx(np.std([0.5, -0.5, 1.5, 0.5, -0.5, 1.5]))
    assert s["trace_over_P"] == pytest.approx(4.0)
    assert s["fro_over_P"] == pytest.approx(np.linalg.norm(phi) / 3)
    assert s["lambda_max_over_P"] == pytest.approx(np.linalg.eigvalsh(phi)[-1] / 3)


def test_loglog_slope_recovers_a_power_law():
    N = np.array([32, 64, 128, 256, 512, 1024])
    y = 3 * N**-0.5 * np.exp(0.02 * np.random.default_rng(17).standard_normal(6))
    slope, se = ld.loglog_slope(N, y)
    assert abs(slope + 0.5) < 3 * se and se < 0.05
    with pytest.raises(ValueError, match="y"):
        ld.loglog_slope(N, -y)


def test_phi_entries_are_order_one_for_random_networks_at_growing_n():
    """Random-weight ReLU nets at fixed nu = P/N and alpha = P/D: the entries of Phi, its
    trace / P, ||Phi||_F / P and lambda_max / P neither grow nor shrink with N (slope ~ 0).
    ||Phi||_F^2 / P^2 = (rms off-diagonal entry)^2 + (rms diagonal entry)^2 / P carries a 1/P
    correction, which is why the widths start at N = 64 (at N = 32 it alone gives a slope of
    about -0.1)."""
    nu, alpha, members = 2, 2, 4
    Ns = [64, 128, 256, 512]
    phis = []
    for N in Ns:
        P = nu * N
        X = _x(P, P // alpha, seed=N)
        phis.append(ld.order_parameter(_net(N=N, D=P // alpha, B=members, seed=N, phi="relu"), X))
    table = ld.phi_across_settings(Ns, phis)
    for name in ("diag_mean", "offdiag_mean", "trace_over_P", "fro_over_P", "lambda_max_over_P"):
        assert table.values[name].shape == (4,)
        slope, se = table.slopes[name]
        assert abs(slope) < 0.1, (name, slope, se)


def test_phi_across_settings_validates():
    with pytest.raises(ValueError, match="phis"):
        ld.phi_across_settings([8, 16], [np.eye(3)])
    with pytest.raises(ValueError, match="square"):
        ld.phi_across_settings([8, 16], [np.eye(3), np.zeros((3, 4))])


# --- data spectra ---------------------------------------------------------------------------


def _dense_commutator(X, Y):
    A, B = X @ X.T, Y @ Y.T
    C = A @ B - B @ A
    return C, np.linalg.norm(C) / (np.linalg.norm(A) * np.linalg.norm(B))


def _gaussian_teacher(P=40, D=10, K=3, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (P, K))
    return Z @ rng.standard_normal((D, K)).T / math.sqrt(K), Z @ rng.standard_normal(
        (D, K)
    ).T / math.sqrt(K)


def test_low_rank_spectra_match_the_dense_computation():
    X, Y = _gaussian_teacher()
    spec = ld.data_spectra(X, Y)
    np.testing.assert_allclose(spec.sv_x, np.linalg.svd(X, compute_uv=False), atol=1e-12)
    np.testing.assert_allclose(spec.sv_y, np.linalg.svd(Y, compute_uv=False), atol=1e-12)
    C, size = _dense_commutator(X, Y)
    np.testing.assert_allclose(C, -C.T, atol=1e-12)
    dense = np.sort(np.abs(np.linalg.eigvals(C)))[::-1]
    m = spec.commutator_eigs.size
    assert m <= 2 * 3  # the column spaces of X and Y have dimension K = 3 each
    np.testing.assert_allclose(spec.commutator_eigs, dense[:m], rtol=1e-8, atol=1e-10)
    assert np.abs(dense[m:]).max() < 1e-9 * dense[0]
    assert spec.commutator_size == pytest.approx(size, rel=1e-10)
    assert spec.commutator_size > 1e-2  # a generic Gaussian teacher does not commute


def test_commutator_vanishes_for_an_orthonormal_teacher():
    """With orthonormal teacher maps (W_X^T W_X = W_Y^T W_Y = I_K), XX^T = Z W_X^T W_X Z^T = Z Z^T
    = YY^T, and a matrix commutes with itself. The relative map W_Y = W_X R (R orthogonal K x K)
    does not matter here, and it is not what makes the commutator vanish: with a Gaussian W_X,
    W_Y^T W_Y = R^T (W_X^T W_X) R differs from W_X^T W_X and the commutator is generically
    nonzero."""
    rng = np.random.default_rng(1)
    P, D, K = 50, 12, 3
    Z = rng.uniform(-1, 1, (P, K))
    W_X = np.linalg.qr(rng.standard_normal((D, K)))[0]
    W_Y = np.linalg.qr(rng.standard_normal((D, K)))[0]
    assert ld.data_spectra(Z @ W_X.T, Z @ W_Y.T).commutator_size < 1e-12
    W_gauss = rng.standard_normal((D, K))
    R = np.linalg.qr(rng.standard_normal((K, K)))[0]
    assert ld.data_spectra(Z @ W_gauss.T, Z @ (W_gauss @ R).T).commutator_size > 1e-3


def test_commutator_vanishes_for_shared_left_singular_vectors_with_different_spectra():
    """X = U S_x V_x^T and Y = U S_y V_y^T: XX^T = U S_x^2 U^T and YY^T = U S_y^2 U^T are
    diagonal in the same basis U, so they commute although they differ."""
    rng = np.random.default_rng(2)
    P, D, K = 60, 10, 4
    U = np.linalg.qr(rng.standard_normal((P, K)))[0]
    V_x, V_y = (np.linalg.qr(rng.standard_normal((D, K)))[0] for _ in range(2))
    X, Y = U @ np.diag([4.0, 3.0, 2.0, 1.0]) @ V_x.T, U @ np.diag([1.0, 5.0, 0.5, 2.0]) @ V_y.T
    spec = ld.data_spectra(X, Y)
    assert spec.commutator_size < 1e-12
    np.testing.assert_allclose(spec.sv_x[:K], [4.0, 3.0, 2.0, 1.0])


def test_data_spectra_at_large_p():
    """P = 20000 would need two 3.2 GB P x P Gram matrices; the low-rank path never forms them."""
    X, Y = _gaussian_teacher(P=20000, D=30, K=4, seed=3)
    spec = ld.data_spectra(X, Y)
    assert spec.commutator_eigs.size <= 8 and spec.commutator_size > 0


def test_data_spectra_validate():
    with pytest.raises(ValueError, match="Y"):
        ld.data_spectra(np.zeros((5, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="X"):
        ld.data_spectra(np.zeros(5), np.zeros((5, 3)))
