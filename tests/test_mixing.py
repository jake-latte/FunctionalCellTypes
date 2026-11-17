"""fct.mixing on synthetic chains with a known answer: AR(1) chains of known integrated
autocorrelation time, iid and shifted chains for R-hat and the energy test, and chains with a
shared component. Every random draw is seeded."""

import math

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


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.8, 0.9])
def test_tau_int_recovers_the_ar1_value_within_its_standard_error(rho):
    """The estimator's SE is the spread of its estimates over 200 seeded replicate chains; the
    mean estimate lies within one SE of tau = (1 + rho)/(1 - rho) (the bias is well under the
    SE), and so does the ESS = S / tau."""
    S, R = 2000, 200
    tau = (1 + rho) / (1 - rho)
    chains = ar1(np.random.default_rng(1), rho, (R, S))
    tau_hat = mx.integrated_autocorr_time(chains)
    assert tau_hat.shape == (R,)
    se = tau_hat.std(ddof=1)
    assert abs(tau_hat.mean() - tau) < se
    assert abs(tau_hat[0] - tau) < 3 * se
    ess = mx.effective_sample_size(chains)
    np.testing.assert_allclose(ess, S / tau_hat)
    assert abs(np.mean(ess) - S / tau) < 3 * ess.std(ddof=1)


def test_tau_int_of_a_single_dense_record():
    """A dense, evenly spaced record (a loss history) is a 1-d array: one chain, a scalar tau."""
    x = ar1(np.random.default_rng(2), 0.95, (20000,))
    tau_hat = mx.integrated_autocorr_time(x)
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
        ess = np.array([mx.multichain_ess(c, split=split, rank_normalise=rank) for c in reps])
        se = ess.std(ddof=1)
        assert abs(ess.mean() - B * S / tau) < 1.5 * se, (split, rank)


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
