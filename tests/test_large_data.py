"""fct.large_data on synthetic data with a known answer: networks of known weights for Phi and
the observables, random networks for the scaling of Phi with N, and teachers whose Gram matrices
commute (or not) for the data spectra. Every random draw is seeded."""

import math

import numpy as np
import pytest
import torch

from fct import large_data as ld
from fct.config import NetConfig
from fct.model import MLP, EnsembleMLP, make_net
from fct.train import LossCoefficients, compute_loss

CPU, F64 = torch.device("cpu"), torch.float64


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
    assert s["fro_over_P"] == pytest.approx(np.linalg.norm(phi) / 3)
    assert s["lambda_max_over_P"] == pytest.approx(np.linalg.eigvalsh(phi)[-1] / 3)


def test_loglog_slope_recovers_a_power_law():
    N = np.array([32, 64, 128, 256, 512, 1024])
    y = 3 * N**-0.5 * np.exp(0.02 * np.random.default_rng(17).standard_normal(6))
    slope, se = ld.loglog_slope(N, y)
    assert abs(slope + 0.5) < 3 * se and se < 0.05
    with pytest.raises(ValueError, match="y"):
        ld.loglog_slope(N, -y)


def _random_phis(Ns, phi: str, members: int = 4, nu: int = 2, alpha: int = 2) -> list:
    """Phi of `members` random-weight nets at each width N, with P = nu N and D = P / alpha."""
    phis = []
    for N in Ns:
        P = nu * N
        net = _net(N=N, D=P // alpha, B=members, seed=N, phi=phi)
        phis.append(ld.order_parameter(net, _x(P, P // alpha, seed=N)))
    return phis


def test_phi_entries_are_order_one_for_random_networks_at_growing_n():
    """Random-weight ReLU nets at fixed nu = P/N and alpha = P/D: tr(Phi) / P, ||Phi||_F / P and
    lambda_max / P neither grow nor shrink with N (slope ~ 0), and the (positive, for ReLU)
    mean off-diagonal entry stays put on a linear scale. ||Phi||_F^2 / P^2 = (rms off-diagonal
    entry)^2 + (rms diagonal entry)^2 / P carries a 1/P correction, which is why the widths
    start at N = 64 (at N = 32 it alone gives a slope of about -0.1)."""
    Ns = [64, 128, 256, 512]
    table = ld.phi_across_settings(Ns, _random_phis(Ns, "relu"))
    assert set(table.slopes) == set(ld.POSITIVE_STATISTICS)
    for name in ("diag_mean", "fro_over_P", "lambda_max_over_P"):
        slope, se = table.slopes[name]
        assert abs(slope) < 0.1, (name, slope, se)
    off = table.values["offdiag_mean"]
    assert off.shape == (4,) and np.all(off > 0) and off.max() / off.min() < 1.2


def test_signed_offdiag_mean_is_reported_on_a_linear_scale():
    """For tanh nets the mean off-diagonal entry is about 0 and can change sign with N: it
    gets no log-log slope, only its value and its SE over the members."""
    Ns = [32, 64, 128, 256]
    table = ld.phi_across_settings(Ns, _random_phis(Ns, "tanh", members=6))
    assert "offdiag_mean" not in table.slopes
    off, se = table.values["offdiag_mean"], table.ses["offdiag_mean"]
    assert off.shape == se.shape == (4,) and np.all(se > 0)
    assert np.all(np.abs(off) < 0.1)


def test_phi_ses_are_the_se_of_the_mean_over_chains():
    rng = np.random.default_rng(18)
    A = rng.standard_normal((5, 3, 3))
    phis = A @ np.swapaxes(A, -1, -2)
    table = ld.phi_across_settings([8, 16, 32], [phis, phis, phis[:1]])
    diag = np.array([np.trace(p) / 3 for p in phis])
    assert table.values["diag_mean"][0] == pytest.approx(diag.mean())
    assert table.ses["diag_mean"][0] == pytest.approx(diag.std(ddof=1) / math.sqrt(5))
    assert math.isnan(table.ses["diag_mean"][2])  # one Phi: no spread to estimate
    with pytest.raises(ValueError, match="weighted"):
        ld.phi_across_settings([8, 16, 32], [phis, phis, phis[:1]], weighted=True)


def test_weighted_loglog_slope_uses_the_given_standard_errors():
    """y_i with 2% errors: the weighted SE is the propagated one, 0.02 / sqrt(sum dx^2) for
    equal relative errors, and the slope is within three of it."""
    N = np.array([32, 64, 128, 256, 512, 1024])
    rel = 0.02
    y = 3 * N**-0.5 * (1 + rel * np.random.default_rng(19).standard_normal(6))
    slope, se = ld.loglog_slope(N, y, y_se=rel * y)
    dx = np.log(N) - np.log(N).mean()
    assert se == pytest.approx(rel / math.sqrt(dx @ dx))
    assert abs(slope + 0.5) < 3 * se
    with pytest.raises(ValueError, match="y_se"):
        ld.loglog_slope(N, y, y_se=np.zeros(6))


def test_scaling_from_summaries_equals_scaling_from_phi():
    """Summaries computed one Phi at a time give the table the whole Phi arrays give."""
    Ns = [16, 32, 64]
    phis = _random_phis(Ns, "relu")
    direct = ld.phi_across_settings(Ns, phis, weighted=True)
    kept = ld.phi_scaling_from_summaries(Ns, [ld.phi_summary(p) for p in phis], weighted=True)
    for name in direct.values:
        np.testing.assert_array_equal(kept.values[name], direct.values[name])
        np.testing.assert_array_equal(kept.ses[name], direct.ses[name])
    assert kept.slopes == direct.slopes
    with pytest.raises(ValueError, match="one summary per width"):
        ld.phi_scaling_from_summaries([8, 16], [ld.phi_summary(phis[0])])


def _ar1_chains(R, B, S, rho, seed):
    """(R, B, S) stationary AR(1) chains of unit variance and autocorrelation rho."""
    rng = np.random.default_rng(seed)
    x = np.empty((R, B, S))
    x[..., 0] = rng.standard_normal((R, B))
    for t in range(1, S):
        x[..., t] = rho * x[..., t - 1] + math.sqrt(1 - rho**2) * rng.standard_normal((R, B))
    return x


def test_se_of_the_mean_over_autocorrelated_chains_is_the_true_se():
    """AR(1) chains, rho = 0.9 (tau_int = 19), B = 8 chains of S = 101: the variance of one
    chain's mean is (1/S^2) sum_ij rho^|i-j| exactly, and the mean over B chains has 1/B of it.
    The mean over replicates of the squared SE estimate is that value within 10% (the
    estimator is unbiased; its relative sd over 400 replicates of 7 df is about 3%), while the
    SE that pools all B S entries as independent is far too small."""
    B, S, rho = 8, 101, 0.9
    idx = np.arange(S)
    true_var = np.sum(rho ** np.abs(idx[:, None] - idx[None, :])) / S**2 / B
    x = _ar1_chains(400, B, S, rho, seed=0)
    chain_ses = np.array([ld._se_of_mean(r) for r in x])
    assert math.sqrt(np.mean(chain_ses**2)) == pytest.approx(math.sqrt(true_var), rel=0.1)
    naive = np.array([r.std(ddof=1) / math.sqrt(r.size) for r in x])
    assert np.median(naive) < 0.4 * math.sqrt(true_var)


def test_phi_scaling_ses_use_the_chains_not_the_pooled_samples():
    """summaries (B, S) of an autocorrelated statistic: the table's SE is that over the B chain
    means, not over the B S entries."""
    x = 1.0 + 0.1 * _ar1_chains(1, 6, 50, 0.9, seed=1)[0]  # (B, S) positive
    summaries = [
        {n: x * (k + 1) for n in ld.POSITIVE_STATISTICS + ld.SIGNED_STATISTICS} for k in range(3)
    ]
    table = ld.phi_scaling_from_summaries([8, 16, 32], summaries)
    means = x.mean(axis=1)
    assert table.ses["diag_mean"][0] == pytest.approx(means.std(ddof=1) / math.sqrt(6))
    assert table.ses["diag_mean"][2] == pytest.approx(3 * means.std(ddof=1) / math.sqrt(6))


# --- phi_summary_from_features --------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5, 9), (9, 5), (7, 7), (2, 3), (3, 2, 12, 6), (4, 30, 11)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_summary_from_features_equals_the_summary_of_the_explicit_phi(shape, seed):
    F = torch.randn(*shape, dtype=F64, generator=torch.Generator().manual_seed(seed)) + 0.3
    N = shape[-1]
    expected = ld.phi_summary(F @ F.transpose(-1, -2) / N)
    got = ld.phi_summary_from_features(F)
    assert set(got) == set(expected)
    for name, value in expected.items():
        assert got[name].shape == value.shape
        # offdiag_std's variance is a difference of sums of squares: its error is eps times the
        # squared rms entry, so the standard deviation's is sqrt(eps) rms (when the true value
        # is 0, as for P = 2); allow 10 of those. The rest is exact to round-off.
        rms = expected["fro_over_P"] * 1.0
        atol = 10 * math.sqrt(np.finfo(float).eps) * rms.max() if name == "offdiag_std" else 1e-12
        np.testing.assert_allclose(got[name], value, rtol=1e-9, atol=atol, err_msg=name)


def test_summary_from_features_refuses_one_row_and_non_finite_features():
    with pytest.raises(ValueError, match="P >= 2"):
        ld.phi_summary_from_features(torch.ones(1, 4, dtype=F64))
    with pytest.raises(ValueError, match="non-finite"):
        ld.phi_summary_from_features(torch.full((3, 4), float("nan"), dtype=F64))


def test_bare_phis_have_nan_ses_and_a_weighted_fit_refuses_them():
    """A bare (P, P) Phi per width is one chain: SEs are NaN, as documented, not an error."""
    Ns = [8, 16, 32]
    phis = _random_phis(Ns, "relu", members=1)  # B = 1: a plain MLP, one (P, P) Phi
    assert phis[0].ndim == 2
    table = ld.phi_across_settings(Ns, phis)
    assert all(np.isnan(se).all() for se in table.ses.values())
    assert table.values["diag_mean"].shape == (3,)
    with pytest.raises(ValueError, match="phis: a weighted fit needs"):
        ld.phi_across_settings(Ns, phis, weighted=True)


def test_the_weighted_error_names_the_caller_s_argument():
    summaries = [{n: np.array([1.0]) for n in ld.POSITIVE_STATISTICS + ld.SIGNED_STATISTICS}] * 3
    with pytest.raises(ValueError, match="summaries: a weighted fit needs"):
        ld.phi_scaling_from_summaries([8, 16, 32], summaries, weighted=True)


def test_misfit_scaling_leaves_a_consistent_fit_alone_and_widens_an_inconsistent_one():
    N = np.array([32.0, 64, 128, 256, 512])
    y = 3 * N**-0.5
    se = 0.01 * y
    slope, plain = ld.loglog_slope(N, y, se)
    assert ld.loglog_slope(N, y, se, scale_by_misfit=True) == (slope, plain)  # chi2 = 0
    wobble = y * np.array([1.05, 0.93, 1.04, 0.95, 1.03])  # far outside 1% SEs
    slope, plain = ld.loglog_slope(N, wobble, se)
    w = (wobble / se) ** 2
    lx, ly = np.log(N), np.log(wobble)
    dx = lx - np.average(lx, weights=w)
    resid = ly - np.average(ly, weights=w) - slope * dx
    chi2 = np.sum(w * resid**2) / 3
    assert chi2 > 10
    scaled = ld.loglog_slope(N, wobble, se, scale_by_misfit=True)
    assert scaled == (pytest.approx(slope), pytest.approx(plain * math.sqrt(chi2)))


def _coverage(quenched, weighted, R=600, seed=0):
    """Fraction of simulations whose 95% slope interval holds the true slope -0.5: 5 widths,
    B = 8 chains each with a chain-to-chain sd of 5% (falling as N^-1/2), and `quenched`
    relative variation of one dataset per width."""
    N = np.array([64, 128, 256, 512, 1024.0])
    rel_sd = 0.05 * (N / 64) ** -0.5
    rng = np.random.default_rng(seed)
    names = (*ld.POSITIVE_STATISTICS, *ld.SIGNED_STATISTICS)
    hits = 0
    for _ in range(R):
        q = 1 + quenched * rng.standard_normal(5)
        chains = (N**-0.5 * q)[:, None] * (1 + rel_sd[:, None] * rng.standard_normal((5, 8)))
        table = ld.phi_scaling_from_summaries(N, [{n: c for n in names} for c in chains], weighted)
        lo, hi = table.slope_intervals["diag_mean"]
        hits += lo <= -0.5 <= hi
    return hits / R


def test_the_t_quantile_is_that_of_n_minus_2_degrees_of_freedom():
    Ns = [8, 16, 32, 64, 128]
    table = ld.phi_across_settings(Ns, _random_phis(Ns, "relu"))
    assert table.t_quantile == pytest.approx(3.182446, rel=1e-6)
    slope, se = table.slopes["diag_mean"]
    assert table.slope_intervals["diag_mean"] == pytest.approx(
        (slope - table.t_quantile * se, slope + table.t_quantile * se)
    )


@pytest.mark.parametrize("quenched", [0.0, 0.01, 0.03])
def test_the_unweighted_slope_interval_covers_at_about_95_percent(quenched):
    """Simulated coverage (600 runs, so +-0.01): the unweighted interval, slope +- t_3 se, covers
    0.94 at every level of dataset-to-dataset variation (it measures the scatter about the
    line, which holds that variation); accept 0.90 to 0.98."""
    assert 0.90 <= _coverage(quenched, weighted=False) <= 0.98


@pytest.mark.parametrize("quenched", [0.0, 0.01, 0.03])
def test_the_weighted_slope_interval_scaled_by_the_misfit_does_not_undercover(quenched):
    """With the chain SEs alone the weighted 1.96 se interval covered 0.89, 0.66 and 0.31 at
    these levels; scaled by the misfit and widened to t_3 it covers 0.99, 0.97 and 0.93
    (conservative when the dataset variation is absent). Accept at least 0.90."""
    assert _coverage(quenched, weighted=True) >= 0.90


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
