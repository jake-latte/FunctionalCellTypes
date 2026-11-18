"""Mixing diagnostics for MCMC samples held as arrays: B chains of S samples of a scalar
observable theta (B, S), chain b's s-th sample at theta[b, s], or of a vector of observables
(B, S, d). How the samples were stored or spaced in time does not matter.

Five measures: the integrated autocorrelation time and effective sample size (per chain, for
a dense record, and over chains), the rank-normalised split-R-hat, a between-chain energy
permutation test, the cross-chain correlation at equal sample index, and the correlation with
the initial state. The within-chain measures are undefined for S = 1 and raise there; each
function states its own minimum S and B. Everything works in float64 numpy.

References:
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. Statistical Science 7(4), 473-483.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Buerkner, P.-C. (2021).
  Rank-normalization, folding, and localization: an improved R-hat for assessing convergence
  of MCMC. Bayesian Analysis 16(2), 667-718.
- Szekely, G. J. and Rizzo, M. L. (2004). Testing for equal distributions in high dimension.
  InterStat 5.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import stats


class UndefinedMeasureError(ValueError):
    """A measure is undefined for these samples: too few draws or chains for it, or a constant
    chain or observable. A ValueError subclass, so callers that do not care catch ValueError;
    one that reports undefined measures catches this and lets shape and finiteness errors
    (plain ValueError: bad input) propagate."""


# --- array validation -----------------------------------------------------------------------


def as_float64(a, name: str, ndims: tuple[int, ...]) -> np.ndarray:
    """`a` (numpy or torch) as a float64 numpy array, ValueError naming `name` unless its number
    of dimensions is one of `ndims` and every entry is finite."""
    # Duck-typed so this module needs neither torch nor its import time.
    if type(a).__module__.startswith("torch"):
        a = a.detach().cpu().numpy()
    arr = np.asarray(a, dtype=np.float64)
    if arr.ndim not in ndims:
        want = " or ".join(str(n) for n in ndims)
        raise ValueError(f"{name} must have {want} dimensions, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} has non-finite entries")
    return arr


def _chains(theta, name: str = "theta") -> np.ndarray:
    """theta (B, S) as float64; a 1-d record is one chain (1, S)."""
    arr = as_float64(theta, name, (1, 2))
    return arr[None] if arr.ndim == 1 else arr


def _require_samples(S: int, minimum: int, what: str) -> None:
    if S == 1:
        raise UndefinedMeasureError(
            f"{what} is a within-chain measure and is undefined for S = 1 sample per chain"
        )
    if S < minimum:
        raise UndefinedMeasureError(f"{what} needs S >= {minimum} samples per chain, got S = {S}")


def _require_chains(B: int, minimum: int, what: str) -> None:
    if B < minimum:
        raise UndefinedMeasureError(f"{what} needs B >= {minimum} chains, got B = {B}")


# --- 1. autocorrelation, integrated autocorrelation time, ESS -------------------------------


def autocorrelation(x) -> np.ndarray:
    """rho_t (..., S) of each record x (..., S) along its last axis, t = 0..S-1:

        rho_t = gamma_t / gamma_0,  gamma_t = (1/S) sum_{s=0}^{S-1-t} (x_s - xbar)(x_{s+t} - xbar),

    the standard biased autocovariance (divided by S, not S - t), computed by FFT. ValueError for
    a constant record (gamma_0 = 0), whose autocorrelation is undefined."""
    arr = as_float64(x, "x", (1, 2))
    _check_not_constant(_chains(arr, "x"), "x")
    gamma = _autocovariance(arr)
    return gamma / gamma[..., :1]


def _autocovariance(x: np.ndarray) -> np.ndarray:
    """gamma_t (..., S) along the last axis (`autocorrelation`); zero-padding to 2S makes the
    circular FFT correlation the linear one."""
    S = x.shape[-1]
    centred = x - x.mean(axis=-1, keepdims=True)
    f = np.fft.rfft(centred, n=2 * S, axis=-1)
    return np.fft.irfft(f * np.conj(f), n=2 * S, axis=-1)[..., :S] / S


# Fewest draws per chain for tau and the ESS. Geyer's pair scan (`_geyer_tau`) first looks
# past the lag-0 pair at S = 5: with S <= 4 it never runs, tau is the floor whatever the data
# (four stuck chains at S = 4 would get an ESS above their draw count). Stan and arviz stop
# returning NaN at 4 draws, but the pair sums are not estimable there.
MIN_DRAWS = 5

# Below this many draws per estimated tau (S / tau, per chain) the ESS is flagged: the
# estimator's bias turns strongly negative in tau (the ESS too large) around S / tau ~ 10.
MIN_DRAWS_PER_TAU = 20


class ShortChainWarning(UserWarning):
    """tau or an ESS rests on too short a chain: S / tau < `MIN_DRAWS_PER_TAU`, or the floor
    tau >= 1/log10(n) decided the value. Filter or record it by this category."""


def _warn_if_short(S: int, tau: np.ndarray, n_total: int, what: str) -> None:
    """A `ShortChainWarning` naming `what` if any of the tau (one per chain, or the combined
    one) of chains of S draws was floored at 1/log10(n_total), or has S / tau below
    `MIN_DRAWS_PER_TAU`."""
    floored = int(np.sum(tau <= 1.0 / math.log10(n_total)))
    if floored:
        warnings.warn(
            f"{what}: the floor tau >= 1/log10({n_total}) decided {floored} of {tau.size} "
            f"estimates, which then do not depend on the data (S = {S} draws per chain is "
            "too short to estimate tau)",
            ShortChainWarning,
            stacklevel=3,
        )
    short = int(np.sum(S / tau < MIN_DRAWS_PER_TAU))
    if short:
        warnings.warn(
            f"{what}: {short} of {tau.size} estimates have S / tau < {MIN_DRAWS_PER_TAU} (min "
            f"{np.min(S / tau):.3g}); there the estimator underestimates tau, and so "
            "overestimates the ESS, by up to tens of percent",
            ShortChainWarning,
            stacklevel=3,
        )


def _stan_rho(chains: np.ndarray) -> np.ndarray:
    """The combined autocorrelation (S,) of chains (M, S), as Stan and arviz compute it:

        rho_0 = 1,   rho_t = 1 - (W - (1/M) sum_m gamma_{m,t}) / var_plus,
        W = (1/M) sum_m S/(S-1) gamma_{m,0},   var_plus = (S-1)/S W + var_b(thetabar_m),

    gamma_{m,t} chain m's autocovariance (`_autocovariance`) and var_b(thetabar_m) the
    variance (ddof 1) of the chain means, a term dropped for M = 1, where it is undefined.
    For one chain this is gamma_t / gamma_0 - 1/(S-1): the plain autocorrelation, shifted by
    the bias of the variance estimate. ValueError when var_plus is not positive and finite."""
    M, S = chains.shape
    gamma = _autocovariance(chains)
    W = gamma[:, 0].mean() * S / (S - 1)
    var_plus = W * (S - 1) / S
    if M > 1:
        var_plus += chains.mean(axis=1).var(ddof=1)
    if not (np.isfinite(var_plus) and var_plus > 0):
        raise UndefinedMeasureError(
            f"theta: var_plus = {var_plus} (constant chains?), so tau is undefined"
        )
    rho = 1.0 - (W - gamma.mean(axis=0)) / var_plus
    rho[0] = 1.0
    return rho


def _geyer_tau(rho: np.ndarray, n_total: int) -> float:
    """tau_int from the autocorrelation rho (S,), rho_0 = 1, as Stan computes it
    (stan/analyze/mcmc/compute_effective_sample_size.hpp; arviz `ess`):

    1. Initial positive sequence (Geyer 1992). The pair sums Gamma_m = rho_{2m} + rho_{2m+1}
       of a reversible chain are positive. They are scanned for m = 0..J, J the largest m with
       2m < S - 2, up to the first m* with Gamma_{m*} <= 0 (m* = J if there is none).
    2. Initial monotone sequence (Geyer 1992). Gamma_m <- min(Gamma_0, ..., Gamma_m) for
       m < m*, since the true pair sums also decrease.
    3. tau = -1 + 2 sum_{m < m*} Gamma_m + rho_{2m*}. The last even lag enters once, and
       when the scan stopped at a non-positive pair only if rho_{2m*} > 0.
    4. tau = max(tau, 1 / log10(n_total)), n_total the number of draws over all chains:
       Stan's floor, which keeps the ESS positive and finite (at most n log10 n) for
       antithetic chains or noisy short ones, where the sum can be <= 0."""
    S = rho.size
    J = max(0, (S - 3) // 2)
    pairs = rho[0 : 2 * J + 2 : 2] + rho[1 : 2 * J + 2 : 2]
    non_positive = np.flatnonzero(pairs <= 0)
    if non_positive.size:
        stop = int(non_positive[0])
        last_even = max(rho[2 * stop], 0.0)
    else:
        stop, last_even = J, rho[2 * J]
    monotone = np.minimum.accumulate(pairs[:stop])
    tau = -1.0 + 2.0 * monotone.sum() + last_even
    return max(float(tau), 1.0 / math.log10(n_total))


def _check_not_constant(chains: np.ndarray, name: str = "theta") -> None:
    """ValueError naming `name` if a chain of chains (B, S) is constant (its autocorrelation is
    undefined). The range is exactly 0 then; gamma_0 can be lifted off 0 by rounding."""
    constant = np.flatnonzero(np.ptp(chains, axis=-1) == 0)
    if constant.size:
        raise UndefinedMeasureError(
            f"{name}: chain {constant[0]} is constant, so rho_t is undefined"
        )


def integrated_autocorr_time(theta) -> np.ndarray | float:
    """tau_int of each chain of theta (B, S) on its own, or of one evenly spaced record (S,)
    such as a loss history (then a float):

        tau_int = 1 + 2 sum_{t>=1} rho_t,

    rho_t the chain's autocorrelation in Stan's single-chain form (`_stan_rho` with M = 1),
    the sum truncated and regularised as in Stan (`_geyer_tau`: Geyer's initial positive and
    initial monotone sequences, and the floor tau >= 1/log10(S)). tau_int is in units of the
    record's spacing: for a dense record it says how many steps apart two values must be to
    count as independent, so a sample interval >> tau_int gives effectively independent
    samples.

    For most short chains the floor, not the data, decides the answer: among white-noise
    chains it is applied to about 99.6% at S = 5, 86% at S = 8, 54% at S = 16 and 22% at
    S = 32. The estimator's bias depends on S / tau: slightly upward (+2.5% to +3.6% for tau)
    at S / tau of 100 or more, but strongly downward once S / tau is about 10 or less (-24%
    for tau, so an ESS 30% too large, at S = 200 with tau = 19), which is the dangerous
    direction for a mixing check. A `ShortChainWarning` flags a floored estimate and one with
    S / tau < `MIN_DRAWS_PER_TAU` = 20.

    ValueError for S < 5 (`MIN_DRAWS`) or a constant chain."""
    arr = as_float64(theta, "theta", (1, 2))
    chains = _chains(arr)
    S = chains.shape[1]
    _require_samples(S, MIN_DRAWS, "tau_int")
    _check_not_constant(chains)
    tau = np.array([_geyer_tau(_stan_rho(chain[None]), S) for chain in chains])
    _warn_if_short(S, tau, S, "tau_int")
    return float(tau[0]) if arr.ndim == 1 else tau


def effective_sample_size(theta) -> np.ndarray | float:
    """ESS = S / tau_int of each chain of theta (B, S) (or of one record (S,)), with tau_int
    from `integrated_autocorr_time`; at most S log10 S, by its floor, which decides it for
    most short chains. A `ShortChainWarning` flags floored or short (S / tau < 20) chains."""
    S = as_float64(theta, "theta", (1, 2)).shape[-1]
    return S / integrated_autocorr_time(theta)


def multichain_ess(theta, split: bool = True, rank_normalise: bool = True) -> float:
    """The multi-chain ESS of theta (B, S) (Vehtari et al. 2021), as Stan and arviz compute it:

        ESS = M S' / tau,

    over the M chains of S' samples (M = 2B, S' = floor(S/2) when `split`, which halves every
    chain so a drift within a chain counts against mixing), tau from the combined
    autocorrelation `_stan_rho` (between-chain variance included, so chains that disagree have
    a small ESS) by `_geyer_tau`, floored at 1/log10(M S'). One chain (M = 1, possible only
    without `split`) gives the single-chain ESS. `rank_normalise` replaces the draws by their
    normal scores (`normal_scores`), the bulk-ESS of the paper.

    Short chains are as in `integrated_autocorr_time`, with S read as S', the draws per
    (split) chain: the floor decides most estimates at small S' (the shares quoted there are
    for single white-noise chains), the bias turns strongly negative in tau (the ESS too
    large) once S' / tau is about 10 or less, and a `ShortChainWarning` flags both cases.

    ValueError for fewer than `MIN_DRAWS` samples per chain after splitting (S < 10 split,
    S < 5 unsplit) or constant chains."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 2 * MIN_DRAWS if split else MIN_DRAWS, "the multi-chain ESS")
    if split:
        arr = split_chains(arr)
    if rank_normalise:
        arr = normal_scores(arr)
    if np.ptp(arr) == 0:
        raise UndefinedMeasureError("theta is constant over every chain, so the ESS is undefined")
    tau = _geyer_tau(_stan_rho(arr), arr.size)
    _warn_if_short(arr.shape[1], np.array([tau]), arr.size, "the multi-chain ESS")
    return arr.size / tau


# --- 2. rank-normalised split-R-hat ---------------------------------------------------------


class RHat(NamedTuple):
    bulk: float  # split-R-hat of the rank-normalised draws
    folded: float  # split-R-hat of the rank-normalised |theta - median|
    rhat: float  # max(bulk, folded): the paper's convergence statistic, pass if < 1.01


def split_chains(theta: np.ndarray) -> np.ndarray:
    """(2B, floor(S/2)): each chain's first and second half as two chains (the middle sample
    dropped for odd S)."""
    S = theta.shape[1]
    half = S // 2
    return np.concatenate([theta[:, :half], theta[:, S - half :]], axis=0)


def normal_scores(theta: np.ndarray) -> np.ndarray:
    """The normal scores of the pooled draws (Vehtari et al. 2021):

        z = Phi^{-1}((r - 3/8) / (n + 1/4)),

    r the rank of each draw among all n = B S (ties get their average rank), Phi^{-1} the
    standard normal quantile. Same shape as theta."""
    ranks = stats.rankdata(theta, method="average").reshape(theta.shape)
    return stats.norm.ppf((ranks - 0.375) / (theta.size + 0.25))


def _variances(theta: np.ndarray) -> tuple[float, float]:
    """(W, var_plus) of chains theta (M, S):

        W = (1/M) sum_m s_m^2,   B_var = S/(M-1) sum_m (thetabar_m - thetabar)^2,
        var_plus = (S-1)/S W + B_var / S,

    s_m^2 chain m's sample variance (ddof 1)."""
    S = theta.shape[1]
    W = theta.var(axis=1, ddof=1).mean()
    between = S * theta.mean(axis=1).var(ddof=1)
    return float(W), float((S - 1) / S * W + between / S)


def split_rhat(theta) -> float:
    """Split-R-hat of theta (B, S) as given (no rank normalisation):

        R-hat = sqrt(var_plus / W)

    over the 2B half-chains (`split_chains`, `_variances`). ValueError for S < 4."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 4, "R-hat")
    _require_chains(arr.shape[0], 2, "R-hat")
    return _rhat_of_split(split_chains(arr))


def rhat(theta) -> RHat:
    """The rank-normalised split-R-hat of theta (B, S) (Vehtari et al. 2021):

        bulk   = sqrt(var_plus(z) / W(z)),        z   = normal_scores(theta_split),
        folded = sqrt(var_plus(z_f) / W(z_f)),    z_f = normal_scores(|theta_split - median|),
        rhat   = max(bulk, folded),

    theta_split the 2B half-chains (`split_chains`), the median over all B S draws of theta
    (the middle draw that splitting drops for odd S included), and
    W, var_plus as in `_variances`.

    The bulk statistic detects chains that disagree in location (or drift, by the split), the
    folded one chains that disagree in scale. The criterion is rhat < 1.01. ValueError for
    S < 4 or B < 2."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 4, "R-hat")
    _require_chains(arr.shape[0], 2, "R-hat")
    halves = split_chains(arr)
    folded = split_chains(np.abs(arr - np.median(arr)))
    bulk_r = _rhat_of_split(normal_scores(halves))
    folded_r = _rhat_of_split(normal_scores(folded))
    return RHat(bulk=bulk_r, folded=folded_r, rhat=max(bulk_r, folded_r))


def _rhat_of_split(halves: np.ndarray) -> float:
    """sqrt(var_plus / W) of chains that are already split (`_variances`)."""
    W, var_plus = _variances(halves)
    if W == 0:
        raise UndefinedMeasureError(
            "theta is constant within every half-chain, so R-hat is undefined"
        )
    return math.sqrt(var_plus / W)


# --- 3. between-chain energy permutation test -----------------------------------------------


@dataclass(frozen=True)
class EnergyTest:
    statistics: np.ndarray  # (B,) energy distance of each chain to the pool of the others
    pvalues: np.ndarray  # (B,) permutation p-values
    ks_statistic: float  # KS distance of the B p-values from Uniform(0, 1); NaN for B = 2
    ks_pvalue: float  # NaN for B = 2 (see `energy_test`)
    qq_uniform: np.ndarray  # (B,) uniform quantiles (i + 1/2) / B, i = 0..B-1
    qq_observed: np.ndarray  # (B,) the sorted p-values, to plot against qq_uniform


def energy_distance(a, b) -> float:
    """The energy distance (Szekely and Rizzo 2004) between samples a (n, d) and b (m, d):

        E = 2/(n m) sum_{i,j} |a_i - b_j| - 1/n^2 sum_{i,i'} |a_i - a_i'| - 1/m^2 sum_{j,j'} |b_j - b_j'|,

    |.| the Euclidean norm (V-statistics: the zero self-distances are in the means). E >= 0,
    with equality in the large-sample limit only for equal distributions."""
    a, b = as_float64(a, "a", (2,)), as_float64(b, "b", (2,))
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"a and b must have the same dimension, got {a.shape} and {b.shape}")
    pooled = np.concatenate([a, b])
    D = _distances(pooled)
    indicator = np.zeros((1, len(pooled)))
    indicator[0, : len(a)] = 1
    return float(_energy_statistics(D, indicator, len(a))[0])


def _distances(points: np.ndarray) -> np.ndarray:
    """(n, n) Euclidean distances between the rows of points (n, d)."""
    sq = np.sum(points**2, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2 * points @ points.T
    return np.sqrt(np.clip(d2, 0.0, None))  # clip: rounding can make d2 slightly negative


def _energy_statistics(D: np.ndarray, indicators: np.ndarray, n_a: int) -> np.ndarray:
    """The energy distance between group A (indicators[k] == 1, n_a points) and the rest, for
    every row k of indicators (K, n), from the distance matrix D (n, n) by sums:
    s_AA = a^T D a, s_AB = a^T D 1 - s_AA, s_BB = 1^T D 1 - s_AA - 2 s_AB."""
    n_b = D.shape[0] - n_a
    DA = indicators @ D
    s_aa = np.sum(DA * indicators, axis=1)
    s_ab = DA.sum(axis=1) - s_aa
    s_bb = D.sum() - s_aa - 2 * s_ab
    return 2 * s_ab / (n_a * n_b) - s_aa / n_a**2 - s_bb / n_b**2


# Most pooled points the energy test accepts: its distance matrix is (B S)^2 float64, 800 MB
# at 10_000 points (3.2 GB at 20_000), and each split costs O((B S)^2).
MAX_ENERGY_POINTS = 10_000


def energy_test(
    samples,
    rng: np.random.Generator,
    n_permutations: int = 999,
    max_points: int = MAX_ENERGY_POINTS,
) -> EnergyTest:
    """A permutation test of each chain against the pool of the others, on samples (B, S, d) of
    a vector of observables (or (B, S) of a scalar one).

    Each observable is standardised over all B S samples, so no single one dominates the
    distances. Chain b's statistic is E_b = energy_distance(chain b, other chains). Under the
    null that every chain samples one distribution and its samples are independent, the B S
    points are exchangeable, so E_b is compared with E over `n_permutations` random splits of
    the pooled points into S and (B-1) S:

        p_b = (1 + #{k : E_k^perm >= E_b}) / (1 + n_permutations).

    The pool is the same for every chain, so one set of random splits serves all B tests.
    Autocorrelated samples within a chain break exchangeability and make the test reject too
    often: thin to samples spaced by >> tau_int first. The B p-values share their pool, so they
    are not independent and the KS test of their uniformity (`scipy.stats.kstest`) is a
    summary, not an exact test. For B = 2 the two chains are each other's pool, so E_0 = E_1
    and the two p-values are equal: the KS test is meaningless and its outputs are NaN.
    `rng` (a seeded numpy Generator) draws the splits.

    Cost: the (B S) x (B S) distance matrix takes 8 (B S)^2 bytes and the splits
    O(n_permutations (B S)^2) operations. ValueError above `max_points` pooled points: thin
    the chains (or use fewer of them) first."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator (np.random.default_rng(seed)), got {rng!r}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    arr = as_float64(samples, "samples", (2, 3))
    arr = arr[..., None] if arr.ndim == 2 else arr
    B, S, d = arr.shape
    _require_chains(B, 2, "the energy test")
    if B * S > max_points:
        raise ValueError(
            f"samples: B S = {B * S} pooled points exceed max_points = {max_points}; the "
            f"distance matrix alone would take {8 * (B * S) ** 2 / 1e9:.1f} GB. Thin the chains "
            "or raise max_points"
        )
    points = arr.reshape(B * S, d)
    scale = points.std(axis=0)
    if np.any(scale == 0):
        raise ValueError(f"samples: observables {np.flatnonzero(scale == 0).tolist()} are constant")
    D = _distances((points - points.mean(axis=0)) / scale)
    chains = np.repeat(np.eye(B), S, axis=1)  # (B, B S): row b marks chain b's points
    observed = _energy_statistics(D, chains, S)
    null = _energy_statistics(D, _random_subsets(rng, n_permutations, B * S, S), S)
    pvalues = (1 + np.sum(null[None, :] >= observed[:, None], axis=1)) / (1 + n_permutations)
    # B = 2: the two p-values are one number twice (docstring), so no KS test.
    ks_stat, ks_p = (math.nan, math.nan) if B == 2 else stats.kstest(pvalues, "uniform")
    return EnergyTest(
        statistics=observed,
        pvalues=pvalues,
        ks_statistic=float(ks_stat),
        ks_pvalue=float(ks_p),
        qq_uniform=(np.arange(B) + 0.5) / B,
        qq_observed=np.sort(pvalues),
    )


def _random_subsets(rng: np.random.Generator, k: int, n: int, size: int) -> np.ndarray:
    """(k, n) indicators of k uniformly random `size`-subsets of n points (the first `size`
    entries of a uniform random permutation)."""
    chosen = rng.random((k, n)).argsort(axis=1)[:, :size]
    indicators = np.zeros((k, n))
    np.put_along_axis(indicators, chosen, 1.0, axis=1)
    return indicators


# --- 4. cross-chain decorrelation -----------------------------------------------------------


@dataclass(frozen=True)
class CrossChainCorrelation:
    pairs: np.ndarray  # (B (B-1) / 2,) r_bc for b < c, in row-major order
    mean: float  # mean of r_bc over the pairs: about 0 for independent chains
    se: float  # its standard error, std(r_bc) / sqrt(number of pairs)


def cross_chain_correlation(theta) -> CrossChainCorrelation:
    """The correlation of a scalar observable between pairs of chains at equal sample index:

        r_bc = sum_s (theta_bs - thetabar_b)(theta_cs - thetabar_c)
               / sqrt(sum_s (theta_bs - thetabar_b)^2 sum_s (theta_cs - thetabar_c)^2),

    for every pair b < c of theta (B, S), with mean rbar over the pairs and standard error
    std(r_bc) / sqrt(n_pairs). For independent chains the r_bc have mean 0 and are
    uncorrelated with one another (pairs that share a chain included), so rbar is about 0
    within its SE; the empirical spread of r_bc already includes the inflation from
    autocorrelation within the chains. A shared component (common noise, a common initial
    state not yet forgotten) makes rbar > 0. The SE is valid under the null only: with a
    shared component the pairs that share a chain are correlated with one another, and
    std / sqrt(n_pairs) understates the uncertainty of rbar. ValueError for S < 3 or B < 3."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 3, "the cross-chain correlation")
    _require_chains(arr.shape[0], 3, "the cross-chain correlation")
    constant = np.flatnonzero(arr.std(axis=1) == 0)
    if constant.size:
        raise UndefinedMeasureError(
            f"theta: chain {constant[0]} is constant, so its correlation is undefined"
        )
    upper = np.triu_indices(arr.shape[0], k=1)
    pairs = np.corrcoef(arr)[upper]
    return CrossChainCorrelation(
        pairs=pairs, mean=float(pairs.mean()), se=float(pairs.std(ddof=1) / math.sqrt(pairs.size))
    )


# --- 5. initialisation forgetting -----------------------------------------------------------


@dataclass(frozen=True)
class InitialCorrelation:
    r: np.ndarray  # (S,) r_s = corr over chains of theta[:, s] and theta0
    se: np.ndarray  # (S,) its standard error (1 - r_s^2) / sqrt(B - 1)


def initial_state_correlation(theta, theta0) -> InitialCorrelation:
    """How far the chains have forgotten their initial states: for each sample index s,

        r_s = corr_b(theta_bs, theta0_b),

    the Pearson correlation over the B chains of theta (B, S) with the observable at each
    chain's initial state theta0 (B,), with the large-B standard error (1 - r_s^2)/sqrt(B - 1)
    of a bivariate-normal correlation. r_s decays to 0 when the chains forget where they
    started; a chain that never moves keeps r_s = 1. The r_s at different s come from the
    same chains, so they are correlated (as strongly as the samples of a chain are): read the
    curve's decay, not its individual wiggles, and do not treat its points as independent
    tests. Works for S = 1. ValueError for B < 3 or for a constant theta0 or column of
    theta."""
    arr = _chains(theta)
    init = as_float64(theta0, "theta0", (1,))
    B = arr.shape[0]
    if init.shape != (B,):
        raise ValueError(f"theta0 must have shape (B,) = ({B},), got {init.shape}")
    _require_chains(B, 3, "the initial-state correlation")
    if init.std() == 0:
        raise UndefinedMeasureError(
            "theta0 is the same for every chain, so its correlation is undefined"
        )
    spread = arr.std(axis=0)
    if np.any(spread == 0):
        raise UndefinedMeasureError(
            f"theta: samples {np.flatnonzero(spread == 0).tolist()} are equal over the chains"
        )
    centred = arr - arr.mean(axis=0)
    centred0 = init - init.mean()
    r = centred0 @ centred / (B * spread * init.std())
    return InitialCorrelation(r=r, se=(1 - r**2) / math.sqrt(B - 1))
