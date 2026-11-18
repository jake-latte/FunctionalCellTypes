"""fct.mixing on synthetic chains with a known answer: AR(1) chains of known integrated
autocorrelation time, iid and shifted chains for R-hat and the energy test, and chains with a
shared component. Every random draw is seeded."""

import math
import warnings

import numpy as np
import pytest
from scipy import signal, stats

from fct import mixing as mx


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
    rho = mx.autocorrelation(x)
    assert rho.shape == (4000,) and rho[0] == pytest.approx(1.0)
    assert np.abs(rho[1:20]).max() < 4 / math.sqrt(4000)


def _recovers(estimates: np.ndarray, truth: float, upward_allowance: float) -> bool:
    """Whether the mean of replicate estimates lies within [-3 SE, allowance + 3 SE] of the
    truth, relatively, with SE = sd / sqrt(R) the standard error of the mean (not of one
    estimate). The allowance is a documented, one-sided finite-S bias."""
    rel_bias = estimates.mean() / truth - 1
    rel_se = estimates.std(ddof=1) / math.sqrt(estimates.size) / truth
    return -3 * rel_se <= rel_bias <= upward_allowance + 3 * rel_se


# The estimator's finite-S bias depends on S / tau. At S = 2000 and these rho (S / tau >= 100)
# it is upward, +2.5% to +3.6% (measured over 400 seeded replicates; about +1.5% at S = 5000),
# and the tau test allows +5%. It turns strongly negative once S / tau is about 10 or less
# (-24% at S = 200, rho = 0.9): an overestimated ESS, which `ShortChainWarning` flags.
TAU_ALLOWANCE = 0.05


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8, 0.9])
def test_tau_int_recovers_the_ar1_value_within_the_se_of_the_mean(rho):
    """tau = (1 + rho)/(1 - rho): the mean of 400 seeded replicate estimates is within three
    standard errors of the mean of it, up to the documented upward bias; an estimator 10% too
    large fails the same check, and so does the ESS = S / tau."""
    S, R = 2000, 400
    tau = (1 + rho) / (1 - rho)
    chains = ar1(np.random.default_rng(1), rho, (R, S))
    tau_hat = mx.integrated_autocorr_time(chains)
    assert tau_hat.shape == (R,)
    assert _recovers(tau_hat, tau, TAU_ALLOWANCE)
    assert not _recovers(1.1 * tau_hat, tau, TAU_ALLOWANCE)
    ess = mx.effective_sample_size(chains)
    np.testing.assert_allclose(ess, S / tau_hat)


def test_tau_int_of_a_single_dense_record():
    """A dense, evenly spaced record (a loss history) is a 1-d array: one chain, a scalar tau."""
    x = ar1(np.random.default_rng(2), 0.95, (20000,))
    tau_hat = mx.integrated_autocorr_time(x)
    assert np.ndim(tau_hat) == 0
    assert tau_hat == pytest.approx(39.0, rel=0.25)


@pytest.mark.parametrize("rho", [0.0, 0.7])
def test_multichain_ess_recovers_b_s_over_tau(rho):
    """B chains of S samples carry B S / tau independent draws: the mean over 100 seeded
    replicate ensembles is within three SEs of the mean of it, allowing 3% for the finite-S
    bias (measured below 1% here); an ESS 10% too large fails."""
    B, S, R = 8, 1000, 100
    target = B * S * (1 - rho) / (1 + rho)
    reps = ar1(np.random.default_rng(3), rho, (R, B, S))
    for split, rank in [(False, False), (True, True)]:
        ess = np.array([mx.multichain_ess(c, split=split, rank_normalise=rank) for c in reps])
        assert _recovers(ess, target, 0.03) and _recovers(target**2 / ess, target, 0.03)
        assert not _recovers(1.1 * ess, target, 0.03), (split, rank)


def _stan_ess_reference(chains: np.ndarray) -> float:
    """arviz's `_ess` (the port of Stan's compute_effective_sample_size), written out loop by
    loop as the reference for `multichain_ess(split=False, rank_normalise=False)`."""
    n_chain, n_draw = chains.shape
    acov = np.array(
        [
            [
                np.sum((c[: n_draw - t] - c.mean()) * (c[t:] - c.mean())) / n_draw
                for t in range(n_draw)
            ]
            for c in chains
        ]
    )
    mean_var = np.mean(acov[:, 0]) * n_draw / (n_draw - 1.0)
    var_plus = mean_var * (n_draw - 1.0) / n_draw
    if n_chain > 1:
        var_plus += np.var(chains.mean(axis=1), ddof=1)
    rho_hat_t = np.zeros(n_draw)
    rho_hat_even = 1.0
    rho_hat_t[0] = rho_hat_even
    rho_hat_odd = 1.0 - (mean_var - np.mean(acov[:, 1])) / var_plus
    rho_hat_t[1] = rho_hat_odd
    t = 1
    while t < (n_draw - 3) and (rho_hat_even + rho_hat_odd) > 0.0:
        rho_hat_even = 1.0 - (mean_var - np.mean(acov[:, t + 1])) / var_plus
        rho_hat_odd = 1.0 - (mean_var - np.mean(acov[:, t + 2])) / var_plus
        if (rho_hat_even + rho_hat_odd) >= 0:
            rho_hat_t[t + 1] = rho_hat_even
            rho_hat_t[t + 2] = rho_hat_odd
        t += 2
    max_t = t - 2
    if rho_hat_even > 0:
        rho_hat_t[max_t + 1] = rho_hat_even
    t = 1
    while t <= max_t - 2:
        if (rho_hat_t[t + 1] + rho_hat_t[t + 2]) > (rho_hat_t[t - 1] + rho_hat_t[t]):
            rho_hat_t[t + 1] = (rho_hat_t[t - 1] + rho_hat_t[t]) / 2.0
            rho_hat_t[t + 2] = rho_hat_t[t + 1]
        t += 2
    n = n_chain * n_draw
    tau_hat = -1.0 + 2.0 * np.sum(rho_hat_t[: max_t + 1]) + np.sum(rho_hat_t[max_t + 1 : max_t + 2])
    return n / max(tau_hat, 1 / np.log10(n))


@pytest.mark.parametrize(
    "shape, rho", [((4, 100), 0.6), ((3, 57), 0.9), ((1, 200), 0.3), ((2, 9), 0.0), ((4, 5), 0.5)]
)
@pytest.mark.filterwarnings("ignore::fct.mixing.ShortChainWarning")
def test_ess_matches_stan_on_fixed_arrays(shape, rho):
    """Initial positive and monotone sequences, the last-even-lag term and the floor all as in
    Stan; the AR(1) draws only fix the arrays (odd and tiny S included)."""
    chains = ar1(np.random.default_rng(20), rho, shape)
    expected = _stan_ess_reference(chains)
    ess = mx.multichain_ess(chains, split=False, rank_normalise=False)
    assert ess == pytest.approx(expected, rel=1e-10)
    per_chain = [_stan_ess_reference(c[None]) for c in chains]
    np.testing.assert_allclose(mx.effective_sample_size(chains), per_chain, rtol=1e-10)


def test_monotone_sequence_changes_the_estimate():
    """A fixed rho whose pair sums rise again before they turn negative: the initial positive
    sequence alone sums them as they are, the monotone step caps the rise."""
    rho = np.array([1.0, 0.5, 0.1, 0.0, 0.3, 0.2, -0.4, -0.2, 0.0, 0.0])
    # Pairs 1.5, 0.1, 0.5, -0.6 (J = 3): stop at m* = 3; monotone 1.5, 0.1, 0.1; the last even
    # lag rho_6 = -0.4 is not positive, so it is left out.
    assert mx._geyer_tau(rho, 10**6) == pytest.approx(-1 + 2 * (1.5 + 0.1 + 0.1))


@pytest.mark.parametrize("S", [2, 3, 4])
def test_tau_and_ess_refuse_fewer_than_five_draws(S):
    """With S = 2 the pair sums give tau = 0 (an infinite ESS) and with S = 3 a negative tau;
    up to S = 4 the pair scan never runs, so the floor alone would set tau. These raise."""
    chains = np.random.default_rng(21).standard_normal((4, S))
    for f in (mx.integrated_autocorr_time, mx.effective_sample_size):
        with pytest.raises(ValueError, match="S >= 5"):
            f(chains)
    with pytest.raises(ValueError, match="S >= 5"):
        mx.multichain_ess(chains, split=False)
    with pytest.raises(ValueError, match="S >= 10"):
        mx.multichain_ess(np.random.default_rng(21).standard_normal((4, 2 * S + 1)))


def test_stuck_chains_at_eight_draws_raise():
    """Four chains stuck at 0, 10, 20, 30 (R-hat 2.7) split into halves of 4 draws: the old
    minimum floored tau and reported an ESS of 32 log10(32) = 48 > 32 draws."""
    stuck = np.repeat([[0.0], [10.0], [20.0], [30.0]], 8, axis=1)
    stuck += 1e-3 * np.random.default_rng(24).standard_normal(stuck.shape)
    with pytest.raises(ValueError, match="S >= 10"):
        mx.multichain_ess(stuck)


def test_tau_is_floored_for_short_and_antithetic_chains_with_a_warning():
    """Every estimate is positive and finite, tau >= 1/log10(n) (Stan's floor), and a floored
    estimate is never silent."""
    short = np.random.default_rng(22).standard_normal((50, 5))
    with pytest.warns(mx.ShortChainWarning) as record:
        assert np.all(mx.integrated_autocorr_time(short) >= 1 / math.log10(5))
    # At S = 5 every chain is also short relative to tau: S / tau <= 5 log10(5) = 3.5.
    messages = [str(w.message) for w in record]
    assert any("floor" in m for m in messages) and any("S / tau < 20" in m for m in messages)
    alternating = np.tile([1.0, -1.0], 50)
    with pytest.warns(mx.ShortChainWarning, match="floor"):
        assert mx.integrated_autocorr_time(alternating) == pytest.approx(1 / math.log10(100))
    with pytest.warns(mx.ShortChainWarning, match="floor"):
        assert mx.effective_sample_size(alternating) == pytest.approx(100 * math.log10(100))
    with pytest.warns(mx.ShortChainWarning, match="floor"):
        mx.multichain_ess(np.tile([1.0, -1.0], (4, 50)), split=False, rank_normalise=False)


def test_short_chains_relative_to_tau_warn():
    """S = 200 draws of chains with tau = 39 (S / tau about 5): the ESS is overestimated there,
    so it warns, per chain and over chains; long chains do not."""
    slow = ar1(np.random.default_rng(25), 0.95, (4, 200))
    with pytest.warns(mx.ShortChainWarning, match="S / tau < 20"):
        mx.effective_sample_size(slow)
    with pytest.warns(mx.ShortChainWarning, match="S / tau < 20"):
        mx.multichain_ess(slow)
    with warnings.catch_warnings():
        warnings.simplefilter("error", mx.ShortChainWarning)
        mx.effective_sample_size(ar1(np.random.default_rng(26), 0.5, (4, 2000)))
        mx.multichain_ess(ar1(np.random.default_rng(26), 0.5, (4, 2000)))


def test_multichain_ess_of_one_chain_is_its_single_chain_ess():
    """M = 1 drops the undefined between-chain variance, as Stan does."""
    chain = ar1(np.random.default_rng(23), 0.5, (1, 100))
    ess = mx.multichain_ess(chain, split=False, rank_normalise=False)
    assert ess > 0 and ess == pytest.approx(mx.effective_sample_size(chain)[0])


def test_within_chain_measures_refuse_single_samples():
    one = np.zeros((5, 1))
    for f in (mx.integrated_autocorr_time, mx.effective_sample_size, mx.multichain_ess):
        with pytest.raises(ValueError, match="S = 1"):
            f(one)


def test_tau_int_refuses_a_constant_chain():
    chains = np.vstack([np.random.default_rng(0).standard_normal(50), np.ones(50)])
    with pytest.raises(ValueError, match="chain 1 is constant"):
        mx.integrated_autocorr_time(chains)


def test_tau_int_validates_the_shape():
    with pytest.raises(ValueError, match="theta"):
        mx.integrated_autocorr_time(np.zeros((2, 3, 4)))


# --- 2. rank-normalised split-R-hat ---------------------------------------------------------


def test_rhat_is_about_one_for_iid_chains():
    theta = np.random.default_rng(4).standard_normal((4, 1000))
    r = mx.rhat(theta)
    assert r.bulk < 1.01 and r.folded < 1.01 and r.rhat == max(r.bulk, r.folded)
    assert abs(mx.split_rhat(theta) - 1) < 0.01


def test_rhat_detects_a_chain_with_a_shifted_mean():
    """One chain of four two standard deviations off (one off by one sd gives about 1.09: the
    rank normalisation compresses the shift)."""
    theta = np.random.default_rng(5).standard_normal((4, 1000))
    theta[0] += 2.0
    assert mx.rhat(theta).bulk > 1.1


def test_rhat_detects_a_non_stationary_chain_by_splitting():
    """A chain drifting from -1 to 1 has the right overall mean but different halves."""
    theta = np.random.default_rng(6).standard_normal((4, 1000)) * 0.3
    theta[0] += np.linspace(-1, 1, 1000)
    assert mx.rhat(theta).bulk > 1.1


def test_folded_rhat_detects_a_chain_with_inflated_variance():
    """Same mean, three times the spread: the location (bulk) statistic barely moves, the folded
    |theta - median| sees the scale difference."""
    theta = np.random.default_rng(7).standard_normal((4, 1000))
    theta[0] *= 3.0
    r = mx.rhat(theta)
    assert r.bulk < 1.05
    assert r.folded > 1.1 and r.rhat == r.folded


def test_rhat_refuses_too_few_samples():
    with pytest.raises(ValueError, match="S = 1"):
        mx.rhat(np.zeros((4, 1)))
    with pytest.raises(ValueError, match="S >= 4"):
        mx.rhat(np.random.default_rng(0).standard_normal((4, 3)))
    with pytest.raises(ValueError, match="B >= 2"):
        mx.rhat(np.zeros((1, 10)))


# --- 3. between-chain energy permutation test -----------------------------------------------


def test_energy_distance_matches_its_definition():
    rng = np.random.default_rng(8)
    a, b = rng.standard_normal((5, 2)), rng.standard_normal((7, 2)) + 1

    def mean_dist(u, v):
        return np.mean([np.linalg.norm(p - q) for p in u for q in v])

    expected = 2 * mean_dist(a, b) - mean_dist(a, a) - mean_dist(b, b)
    assert mx.energy_distance(a, b) == pytest.approx(expected)


def test_energy_test_is_calibrated_under_the_null():
    """iid chains from one distribution: chain 0's p-value over seeded repetitions is uniform
    (each repetition is independent, unlike the B p-values of one run)."""
    rng = np.random.default_rng(9)
    pvalues = [
        mx.energy_test(rng.standard_normal((4, 10, 3)), rng, n_permutations=199).pvalues[0]
        for _ in range(200)
    ]
    assert stats.kstest(pvalues, "uniform").pvalue > 0.01


def test_energy_test_detects_a_shifted_chain():
    rng = np.random.default_rng(10)
    samples = rng.standard_normal((6, 30, 3))
    samples[0] += 1.5
    result = mx.energy_test(samples, rng, n_permutations=499)
    assert result.pvalues.shape == (6,)
    assert result.pvalues[0] < 0.01 and result.pvalues.argmin() == 0


def test_energy_test_reports_ks_and_qq_and_is_seeded():
    samples = np.random.default_rng(11).standard_normal((8, 12, 2))
    first = mx.energy_test(samples, np.random.default_rng(0), n_permutations=99)
    again = mx.energy_test(samples, np.random.default_rng(0), n_permutations=99)
    np.testing.assert_array_equal(first.pvalues, again.pvalues)
    assert np.all((first.pvalues > 0) & (first.pvalues <= 1))
    assert first.ks_pvalue == pytest.approx(stats.kstest(first.pvalues, "uniform").pvalue)
    np.testing.assert_allclose(first.qq_uniform, (np.arange(8) + 0.5) / 8)
    np.testing.assert_array_equal(first.qq_observed, np.sort(first.pvalues))


def test_energy_test_accepts_a_scalar_observable_and_validates():
    rng = np.random.default_rng(12)
    assert mx.energy_test(rng.standard_normal((3, 10)), rng, n_permutations=19).pvalues.shape == (
        3,
    )
    with pytest.raises(ValueError, match="samples"):
        mx.energy_test(np.zeros((3, 4, 2, 2)), rng)
    with pytest.raises(ValueError, match="B >= 2"):
        mx.energy_test(np.zeros((1, 4, 2)), rng)
    with pytest.raises(TypeError, match="rng"):
        mx.energy_test(np.zeros((3, 4, 2)), 0)


# --- 4. cross-chain decorrelation -----------------------------------------------------------


def test_cross_chain_correlation_is_zero_for_independent_chains():
    theta = ar1(np.random.default_rng(13), 0.5, (8, 500))
    r = mx.cross_chain_correlation(theta)
    assert r.pairs.shape == (28,)
    assert abs(r.mean) < 3 * r.se


def test_cross_chain_correlation_detects_a_shared_component():
    """theta_b,s = c_s + e_b,s with equal variances: every pair correlates at about 1/2."""
    rng = np.random.default_rng(14)
    theta = rng.standard_normal(500) + rng.standard_normal((8, 500))
    r = mx.cross_chain_correlation(theta)
    assert r.mean == pytest.approx(0.5, abs=0.1)
    assert r.mean > 5 * r.se


def test_cross_chain_correlation_needs_samples_in_time():
    with pytest.raises(ValueError, match="S >= 3"):
        mx.cross_chain_correlation(np.zeros((4, 2)))


# --- 5. initialisation forgetting -----------------------------------------------------------


def test_initial_correlation_decays_like_the_ar1_memory():
    """Chains started at independent theta_0: corr(theta_s, theta_0) over chains is rho^s."""
    B, S, rho = 2000, 30, 0.8
    rng = np.random.default_rng(15)
    theta0 = rng.standard_normal(B)
    chains = ar1(rng, rho, (B, S + 1), x0=theta0)
    r = mx.initial_state_correlation(chains[:, 1:], theta0)
    assert r.r.shape == r.se.shape == (S,)
    expected = rho ** np.arange(1, S + 1)
    assert np.all(np.abs(r.r - expected) < 4 * r.se)
    assert abs(r.r[-1]) < 4 * r.se[-1]


def test_initial_correlation_works_for_one_sample_and_validates():
    rng = np.random.default_rng(16)
    assert mx.initial_state_correlation(
        rng.standard_normal((10, 1)), rng.standard_normal(10)
    ).r.shape == (1,)
    with pytest.raises(ValueError, match="theta0"):
        mx.initial_state_correlation(np.zeros((10, 3)), np.zeros(9))


def test_folded_rhat_takes_the_median_over_all_draws():
    """For odd S splitting drops each chain's middle draw; the folding median still uses it."""
    theta = np.random.default_rng(30).standard_normal((3, 7))
    theta[:, 3] = 50.0  # the dropped middle draws: they move the full median, not the halves'
    halves = mx.split_chains(np.abs(theta - np.median(theta)))
    z = mx.normal_scores(halves)
    W = z.var(axis=1, ddof=1).mean()
    S = z.shape[1]
    var_plus = (S - 1) / S * W + z.mean(axis=1).var(ddof=1)
    assert mx.rhat(theta).folded == pytest.approx(math.sqrt(var_plus / W))


def test_energy_test_with_two_chains_has_no_ks_test():
    """Each chain is the other's pool: one statistic and one p-value, twice."""
    rng = np.random.default_rng(31)
    result = mx.energy_test(rng.standard_normal((2, 15, 2)), rng, n_permutations=99)
    assert result.statistics[0] == pytest.approx(result.statistics[1])
    assert result.pvalues[0] == result.pvalues[1]
    assert math.isnan(result.ks_statistic) and math.isnan(result.ks_pvalue)


def test_energy_test_refuses_too_many_points():
    rng = np.random.default_rng(32)
    with pytest.raises(ValueError, match="max_points"):
        mx.energy_test(rng.standard_normal((4, 30)), rng, max_points=100)


@pytest.mark.parametrize(
    "call",
    [
        lambda: mx.integrated_autocorr_time(np.zeros((3, 4))),  # too few draws
        lambda: mx.integrated_autocorr_time(np.ones((3, 20))),  # constant
        lambda: mx.multichain_ess(np.arange(40.0).reshape(4, 10)[:, :6]),  # split needs S >= 10
        lambda: mx.rhat(np.ones((4, 20))),  # constant
        lambda: mx.cross_chain_correlation(np.zeros((2, 10))),  # too few chains
        lambda: mx.initial_state_correlation(np.arange(40.0).reshape(4, 10), np.ones(4)),
    ],
)
def test_undefined_measures_raise_the_undefined_error_a_value_error(call):
    with pytest.raises(mx.UndefinedMeasureError):
        call()
    assert issubclass(mx.UndefinedMeasureError, ValueError)


def test_bad_input_raises_a_plain_value_error_not_the_undefined_one():
    for call in (
        lambda: mx.initial_state_correlation(np.zeros((4, 10)), np.zeros(5)),  # shape
        lambda: mx.integrated_autocorr_time(np.full((3, 20), np.nan)),  # non-finite
    ):
        with pytest.raises(ValueError) as caught:
            call()
        assert not isinstance(caught.value, mx.UndefinedMeasureError)
