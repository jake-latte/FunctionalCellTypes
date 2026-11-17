"""Analysis functions for large-data SGLD runs of single-hidden-layer nets: invariant observables
of a sample, five mixing diagnostics over B chains of S samples, the spectra of the teacher's
data, and the scaling of the order parameter Phi with the width N.

Samples enter as arrays, never as files: a scalar observable is theta (B, S), chain b's s-th
sample at theta[b, s]; a vector observable is (B, S, d). How the samples were stored or spaced
in time does not matter. The within-chain measures need S >= 2 (R-hat S >= 4) and raise for
S = 1, where they are undefined.

Raw weights are not identifiable (hidden-unit permutations and sign flips leave the posterior
unchanged), so mixing is judged on invariant observables (`observables`). The mixing measures
work in float64 numpy; the network functions work in torch, batched over an `EnsembleMLP`'s
member axis.

References:
- Geyer, C. J. (1992). Practical Markov chain Monte Carlo. Statistical Science 7(4), 473-483.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Buerkner, P.-C. (2021).
  Rank-normalization, folding, and localization: an improved R-hat for assessing convergence
  of MCMC. Bayesian Analysis 16(2), 667-718.
- Szekely, G. J. and Rizzo, M. L. (2004). Testing for equal distributions in high dimension.
  InterStat 5.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from fct.activations import Activation
from fct.model import MLP, EnsembleMLP, Net
from fct.train import LossCoefficients, compute_loss

# --- array validation -----------------------------------------------------------------------


def _as_float64(a, name: str, ndims: tuple[int, ...]) -> np.ndarray:
    """`a` (numpy or torch) as a float64 numpy array, ValueError naming `name` unless its number
    of dimensions is one of `ndims` and every entry is finite."""
    if isinstance(a, Tensor):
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
    arr = _as_float64(theta, name, (1, 2))
    return arr[None] if arr.ndim == 1 else arr


def _require_samples(S: int, minimum: int, what: str) -> None:
    if S == 1:
        raise ValueError(
            f"{what} is a within-chain measure and is undefined for S = 1 sample per chain"
        )
    if S < minimum:
        raise ValueError(f"{what} needs S >= {minimum} samples per chain, got S = {S}")


def _require_chains(B: int, minimum: int, what: str) -> None:
    if B < minimum:
        raise ValueError(f"{what} needs B >= {minimum} chains, got B = {B}")


# --- 1. autocorrelation, integrated autocorrelation time, ESS -------------------------------


def autocorrelation(x) -> np.ndarray:
    """rho_t (..., S) of each record x (..., S) along its last axis, t = 0..S-1:

        rho_t = gamma_t / gamma_0,  gamma_t = (1/S) sum_{s=0}^{S-1-t} (x_s - xbar)(x_{s+t} - xbar),

    the standard biased autocovariance (divided by S, not S - t), computed by FFT. ValueError for
    a constant record (gamma_0 = 0), whose autocorrelation is undefined."""
    return _autocorrelation(_as_float64(x, "x", (1, 2)), "x")


def _autocorrelation(arr: np.ndarray, name: str) -> np.ndarray:
    """`autocorrelation` of arr (S,) or (B, S), ValueError naming `name` for a constant chain."""
    # The range is exactly 0 for a constant chain; gamma_0 can be lifted off 0 by rounding.
    constant = np.flatnonzero(np.atleast_1d(np.ptp(arr, axis=-1) == 0))
    if constant.size:
        raise ValueError(f"{name}: chain {constant[0]} is constant, so rho_t is undefined")
    gamma = _autocovariance(arr)
    return gamma / gamma[..., :1]


def _autocovariance(x: np.ndarray) -> np.ndarray:
    """gamma_t (..., S) along the last axis (`autocorrelation`); zero-padding to 2S makes the
    circular FFT correlation the linear one."""
    S = x.shape[-1]
    centred = x - x.mean(axis=-1, keepdims=True)
    f = np.fft.rfft(centred, n=2 * S, axis=-1)
    return np.fft.irfft(f * np.conj(f), n=2 * S, axis=-1)[..., :S] / S


def _geyer_tau(rho: np.ndarray) -> np.ndarray:
    """Geyer's initial positive sequence estimate of tau_int from rho (..., S), rho_0 = 1.

    The pair sums Gamma_m = rho_{2m} + rho_{2m+1} of a reversible chain are positive, so the
    sum is truncated at the first non-positive Gamma_m, where noise has taken over:

        tau_int = 1 + 2 sum_{t>=1} rho_t = -1 + 2 sum_{m=0}^{M} Gamma_m,

    M the last m with Gamma_0, ..., Gamma_M all > 0."""
    n_pairs = rho.shape[-1] // 2
    gamma = rho[..., 0 : 2 * n_pairs : 2] + rho[..., 1 : 2 * n_pairs : 2]
    initial_positive = np.cumprod(gamma > 0, axis=-1).astype(bool)
    return -1.0 + 2.0 * np.sum(np.where(initial_positive, gamma, 0.0), axis=-1)


def integrated_autocorr_time(theta) -> np.ndarray | float:
    """tau_int of each chain of theta (B, S), or of one evenly spaced record (S,) such as a
    loss history (then a float):

        tau_int = 1 + 2 sum_{t>=1} rho_t,

    rho_t the chain's autocorrelation (`autocorrelation`), the sum truncated by Geyer's (1992)
    initial positive sequence (`_geyer_tau`). tau_int is in units of the record's spacing: for
    a dense record it says how many steps apart two values must be to count as independent, so
    a sample interval >> tau_int gives effectively independent samples. ValueError for S = 1 or
    a constant chain."""
    arr = _as_float64(theta, "theta", (1, 2))
    _require_samples(arr.shape[-1], 2, "tau_int")
    tau = _geyer_tau(_autocorrelation(arr, "theta"))
    return float(tau) if arr.ndim == 1 else tau


def effective_sample_size(theta) -> np.ndarray | float:
    """ESS = S / tau_int of each chain of theta (B, S) (or of one record (S,)), with tau_int
    from `integrated_autocorr_time`."""
    S = _as_float64(theta, "theta", (1, 2)).shape[-1]
    _require_samples(S, 2, "the ESS")
    return S / integrated_autocorr_time(theta)


def multichain_ess(theta, split: bool = True, rank_normalise: bool = True) -> float:
    """The multi-chain ESS of theta (B, S) (Vehtari et al. 2021, as in Stan):

        rho_t = 1 - (W - (1/M) sum_m gamma_{m,t}) / var_plus,   ESS = M S' / tau,

    over the M chains of S' samples (M = 2B, S' = floor(S/2) when `split`, which halves every
    chain so a drift within a chain counts against mixing), gamma_{m,t} chain m's
    autocovariance, W the mean within-chain variance and var_plus = (S'-1)/S' W + B_var/S'
    (`_variances`); tau = -1 + 2 sum Gamma_m by Geyer's initial positive sequence with
    rho_0 = 1. Unlike S / tau_int per chain, the between-chain variance enters, so chains that
    disagree have a small ESS. `rank_normalise` replaces the draws by their normal scores
    (`normal_scores`), the bulk-ESS of the paper. ValueError for S = 1 (or S < 4 when split)."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 4 if split else 2, "the multi-chain ESS")
    if split:
        arr = split_chains(arr)
    if rank_normalise:
        arr = normal_scores(arr)
    M, S = arr.shape
    W, var_plus = _variances(arr)
    if var_plus == 0:
        raise ValueError("theta is constant over every chain, so the ESS is undefined")
    rho = 1.0 - (W - _autocovariance(arr).mean(axis=0)) / var_plus
    rho[0] = 1.0
    return M * S / float(_geyer_tau(rho))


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

    theta_split the 2B half-chains (`split_chains`), the median over all their draws, and
    W, var_plus as in `_variances`.

    The bulk statistic detects chains that disagree in location (or drift, by the split), the
    folded one chains that disagree in scale. The criterion is rhat < 1.01. ValueError for
    S < 4 or B < 2."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 4, "R-hat")
    _require_chains(arr.shape[0], 2, "R-hat")
    halves = split_chains(arr)
    folded = np.abs(halves - np.median(halves))
    bulk_r = _rhat_of_split(normal_scores(halves))
    folded_r = _rhat_of_split(normal_scores(folded))
    return RHat(bulk=bulk_r, folded=folded_r, rhat=max(bulk_r, folded_r))


def _rhat_of_split(halves: np.ndarray) -> float:
    """sqrt(var_plus / W) of chains that are already split (`_variances`)."""
    W, var_plus = _variances(halves)
    if W == 0:
        raise ValueError("theta is constant within every half-chain, so R-hat is undefined")
    return math.sqrt(var_plus / W)


# --- 3. between-chain energy permutation test -----------------------------------------------


@dataclass(frozen=True)
class EnergyTest:
    statistics: np.ndarray  # (B,) energy distance of each chain to the pool of the others
    pvalues: np.ndarray  # (B,) permutation p-values
    ks_statistic: float  # KS distance of the B p-values from Uniform(0, 1)
    ks_pvalue: float
    qq_uniform: np.ndarray  # (B,) uniform quantiles (i + 1/2) / B, i = 0..B-1
    qq_observed: np.ndarray  # (B,) the sorted p-values, to plot against qq_uniform


def energy_distance(a, b) -> float:
    """The energy distance (Szekely and Rizzo 2004) between samples a (n, d) and b (m, d):

        E = 2/(n m) sum_{i,j} |a_i - b_j| - 1/n^2 sum_{i,i'} |a_i - a_i'| - 1/m^2 sum_{j,j'} |b_j - b_j'|,

    |.| the Euclidean norm (V-statistics: the zero self-distances are in the means). E >= 0,
    with equality in the large-sample limit only for equal distributions."""
    a, b = _as_float64(a, "a", (2,)), _as_float64(b, "b", (2,))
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


def energy_test(samples, rng: np.random.Generator, n_permutations: int = 999) -> EnergyTest:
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
    summary, not an exact test. `rng` (a seeded numpy Generator) draws the splits."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy Generator (np.random.default_rng(seed)), got {rng!r}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}")
    arr = _as_float64(samples, "samples", (2, 3))
    arr = arr[..., None] if arr.ndim == 2 else arr
    B, S, d = arr.shape
    _require_chains(B, 2, "the energy test")
    points = arr.reshape(B * S, d)
    scale = points.std(axis=0)
    if np.any(scale == 0):
        raise ValueError(f"samples: observables {np.flatnonzero(scale == 0).tolist()} are constant")
    D = _distances((points - points.mean(axis=0)) / scale)
    chains = np.repeat(np.eye(B), S, axis=1)  # (B, B S): row b marks chain b's points
    observed = _energy_statistics(D, chains, S)
    null = _energy_statistics(D, _random_subsets(rng, n_permutations, B * S, S), S)
    pvalues = (1 + np.sum(null[None, :] >= observed[:, None], axis=1)) / (1 + n_permutations)
    ks = stats.kstest(pvalues, "uniform")
    return EnergyTest(
        statistics=observed,
        pvalues=pvalues,
        ks_statistic=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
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
    state not yet forgotten) makes rbar > 0. ValueError for S < 3 or B < 3."""
    arr = _chains(theta)
    _require_samples(arr.shape[1], 3, "the cross-chain correlation")
    _require_chains(arr.shape[0], 3, "the cross-chain correlation")
    constant = np.flatnonzero(arr.std(axis=1) == 0)
    if constant.size:
        raise ValueError(f"theta: chain {constant[0]} is constant, so its correlation is undefined")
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
    started; a chain that never moves keeps r_s = 1. Works for S = 1. ValueError for B < 3 or
    for a constant theta0 or column of theta."""
    arr = _chains(theta)
    init = _as_float64(theta0, "theta0", (1,))
    B = arr.shape[0]
    if init.shape != (B,):
        raise ValueError(f"theta0 must have shape (B,) = ({B},), got {init.shape}")
    _require_chains(B, 3, "the initial-state correlation")
    if init.std() == 0:
        raise ValueError("theta0 is the same for every chain, so its correlation is undefined")
    spread = arr.std(axis=0)
    if np.any(spread == 0):
        raise ValueError(
            f"theta: samples {np.flatnonzero(spread == 0).tolist()} are equal over the chains"
        )
    centred = arr - arr.mean(axis=0)
    centred0 = init - init.mean()
    r = centred0 @ centred / (B * spread * init.std())
    return InitialCorrelation(r=r, se=(1 - r**2) / math.sqrt(B - 1))


# --- order parameter and observables --------------------------------------------------------


def _check_net(net: Net) -> None:
    if not isinstance(net, MLP | EnsembleMLP):
        raise TypeError(f"net must be an MLP or EnsembleMLP, got {type(net).__name__}")
    if net.L != 1:
        raise ValueError(
            f"the order parameter is defined here for single-hidden-layer nets (L = 1), got "
            f"L = {net.L}"
        )


def _check_inputs(X: Tensor, D_in: int, name: str) -> None:
    if not isinstance(X, Tensor) or X.ndim != 2 or X.shape[1] != D_in:
        shape = tuple(X.shape) if hasattr(X, "shape") else type(X).__name__
        raise ValueError(f"{name} must be a tensor of shape (P, D_in={D_in}), got {shape}")


def hidden_features(net_or_weights: Net | Mapping[str, Tensor], X: Tensor, phi=None) -> Tensor:
    """phi(h) (..., P, N), the hidden layer's post-activations on inputs X (P, D_in), with
    h_i^mu = sum_d U_id x_d^mu / sqrt(D_in) (`order_parameter` for the arguments)."""
    if isinstance(net_or_weights, Mapping):
        if phi is None:
            raise ValueError("phi (the activation) is required when weights are given, not a net")
        extra = sorted(set(net_or_weights) - {"U", "V"})
        if extra:
            raise ValueError(f"weights must be those of an L = 1 net (U, V); got also {extra}")
        if "U" not in net_or_weights:
            raise ValueError("weights must contain 'U' (..., N, D_in)")
        U = net_or_weights["U"]
        _check_inputs(X, U.shape[-1], "X")
        return phi(torch.einsum("...id, pd -> ...pi", U, X) / math.sqrt(U.shape[-1]))
    if phi is not None:
        raise ValueError("phi must be None for a net, which carries its own activation")
    _check_net(net_or_weights)
    _check_inputs(X, net_or_weights.D_in, "X")
    H, _ = net_or_weights(X)
    return net_or_weights.phi(H[..., 0, :])


def order_parameter(
    net_or_weights: Net | Mapping[str, Tensor], X: Tensor, phi: Activation | None = None
) -> Tensor:
    """Phi (..., P, P) of a single-hidden-layer net on inputs X (P, D_in):

        Phi^{mu nu} = (1/N) sum_{i=1}^N phi_i^mu phi_i^nu,   phi_i^mu = phi(h_i^mu),

    h the hidden pre-activations. `net_or_weights` is an `MLP` (L = 1), an `EnsembleMLP` (one
    Phi per member, leading axis B) or a mapping holding the effective weight "U" (..., N, D_in),
    with `phi` the activation (only for a mapping). It forms the P x P matrix: for large P use
    `observables`, which reads the summaries off the (P, N) features instead."""
    F = hidden_features(net_or_weights, X, phi)
    return F @ F.transpose(-1, -2) / F.shape[-1]


@dataclass(frozen=True)
class ObservableInputs:
    """The data every sample's observables are measured on, fixed across samples: the train
    set x (P, D_in), y (P, D_out); held-out inputs x_test (P_test, D_in); u (P, k) orthonormal
    directions in sample space (the top left singular vectors of x); the number of top
    eigenvalues of Phi to keep; and the loss's coefficients (`fct.train.loss_coefficients`)
    with its weight penalty (None: the net's own `weight_l2`)."""

    x: Tensor
    y: Tensor
    x_test: Tensor
    u: Tensor
    n_eigs: int
    coefficients: LossCoefficients
    weight_penalty: Callable[[Net], Tensor] | None = None

    def __post_init__(self):
        for name in ("x", "y", "x_test", "u"):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.ndim != 2:
                raise ValueError(f"{name} must be a 2-d tensor, got {value!r:.80}")
        P, D_in = self.x.shape
        if self.y.shape[0] != P:
            raise ValueError(f"y must have P = {P} rows like x, got shape {tuple(self.y.shape)}")
        if self.x_test.shape[1] != D_in:
            raise ValueError(
                f"x_test must have D_in = {D_in} columns like x, got {tuple(self.x_test.shape)}"
            )
        if self.u.shape[0] != P:
            raise ValueError(f"u must have P = {P} rows like x, got {tuple(self.u.shape)}")
        if self.n_eigs < 1:
            raise ValueError(f"n_eigs must be >= 1, got {self.n_eigs}")
        if not isinstance(self.coefficients, LossCoefficients):
            raise TypeError(f"coefficients must be LossCoefficients, got {self.coefficients!r}")


def observable_inputs(
    x: Tensor,
    y: Tensor,
    x_test: Tensor,
    coefficients: LossCoefficients,
    n_dirs: int = 3,
    n_eigs: int = 3,
    weight_penalty: Callable[[Net], Tensor] | None = None,
) -> ObservableInputs:
    """`ObservableInputs` with u the top `n_dirs` left singular vectors of x (thin SVD), the
    sample-space directions along which `observables` projects Phi."""
    if not isinstance(x, Tensor) or x.ndim != 2:
        raise ValueError(f"x must be a 2-d tensor (P, D_in), got {x!r:.80}")
    if not 1 <= n_dirs <= min(x.shape):
        raise ValueError(f"n_dirs must be in 1..min(P, D_in) = {min(x.shape)}, got {n_dirs}")
    u = torch.linalg.svd(x, full_matrices=False)[0][:, :n_dirs]
    return ObservableInputs(x, y, x_test, u, n_eigs, coefficients, weight_penalty)


def as_net(sample: Net | Mapping[str, Tensor], template: Net | None = None) -> Net:
    """`sample` as a net: a net is returned as it is; a state dict is loaded (strictly) into a
    deep copy of `template`, which supplies the sizes, activation and whitening and is left
    untouched."""
    if isinstance(sample, MLP | EnsembleMLP):
        return sample
    if not isinstance(sample, Mapping):
        raise TypeError(f"sample must be a net or its state dict, got {type(sample).__name__}")
    if template is None:
        raise ValueError("a state-dict sample needs a template net to load it into")
    net = copy.deepcopy(template)
    net.load_state_dict(sample, strict=True)
    return net


def observables(
    sample: Net | Mapping[str, Tensor], inputs: ObservableInputs, template: Net | None = None
) -> dict[str, Tensor]:
    """The permutation- and sign-invariant observables of one sample (a net or its state dict,
    loaded into `template`), each with a leading member axis for an `EnsembleMLP`:

    - "loss", "mse": the train loss and MSE (`fct.train.compute_loss` on inputs.x, inputs.y);
    - "f_test" (P_test D_out,): the outputs on inputs.x_test, flattened;
    - "phi_trace": tr(Phi) / P;
    - "phi_top_eigs" (n_eigs,): the largest eigenvalues of Phi, descending;
    - "phi_proj" (k,): u_k^T Phi u_k for the directions u_k = inputs.u[:, k].

    Phi = F F^T / N for the features F = phi(h) (P, N) on inputs.x, but it is never formed:
    tr(Phi) = |F|_F^2 / N, the nonzero eigenvalues of Phi are the squared singular values of
    F / sqrt(N), and u^T Phi u = |F^T u|^2 / N, so the cost is O(P N min(P, N)) and the memory
    O(P N), not O(P^2) per member."""
    net = as_net(sample, template)
    _check_net(net)
    if inputs.x.shape[1] != net.D_in:
        raise ValueError(f"inputs: x has D_in = {inputs.x.shape[1]} but the net takes {net.D_in}")
    P, N = inputs.x.shape[0], net.N
    if inputs.n_eigs > min(P, N):
        raise ValueError(f"inputs: n_eigs = {inputs.n_eigs} exceeds min(P, N) = {min(P, N)}")
    with torch.no_grad():
        _, parts = compute_loss(net, inputs.x, inputs.y, inputs.coefficients, inputs.weight_penalty)
        F = hidden_features(net, inputs.x)
        f_test = net(inputs.x_test)[1].flatten(start_dim=net.member_axes)
        eigs = torch.linalg.svdvals(F)[..., : inputs.n_eigs].square() / N
        proj = (inputs.u.T @ F).square().sum(-1) / N
    return {
        "loss": parts["loss"],
        "mse": parts["mse"],
        "f_test": f_test,
        "phi_trace": F.square().sum((-2, -1)) / (N * P),
        "phi_top_eigs": eigs,
        "phi_proj": proj,
    }


# --- Phi across settings --------------------------------------------------------------------


def phi_summary(phi) -> dict[str, np.ndarray]:
    """Summary statistics of each order parameter Phi (..., P, P), each of shape (...):

    - diag_mean, diag_std: mean and standard deviation (ddof 0) of the P diagonal entries;
    - offdiag_mean, offdiag_std: the same over the P (P - 1) off-diagonal entries;
    - trace_over_P = tr(Phi) / P (equal to diag_mean);
    - fro_over_P = ||Phi||_F / P (the root-mean-square entry);
    - lambda_max_over_P = lambda_max(Phi) / P.

    O(1) entries give O(1) values of all of them except lambda_max / P, which is O(1) only when
    Phi has an O(1) mean (rank-one) part."""
    arr = _as_float64(phi, "phi", tuple(range(2, 8)))
    P = arr.shape[-1]
    if arr.shape[-2] != P:
        raise ValueError(f"phi must be square in its last two axes, got shape {arr.shape}")
    if not np.allclose(arr, np.swapaxes(arr, -1, -2)):
        raise ValueError("phi must be symmetric")
    diag = np.diagonal(arr, axis1=-2, axis2=-1)
    off = arr[..., ~np.eye(P, dtype=bool)]
    return {
        "diag_mean": diag.mean(-1),
        "diag_std": diag.std(-1),
        "offdiag_mean": off.mean(-1),
        "offdiag_std": off.std(-1),
        "trace_over_P": diag.sum(-1) / P,
        "fro_over_P": np.linalg.norm(arr, axis=(-2, -1)) / P,
        "lambda_max_over_P": np.linalg.eigvalsh(arr)[..., -1] / P,
    }


def loglog_slope(x, y) -> tuple[float, float]:
    """The least-squares slope b of log y = a + b log x and its standard error

        se(b) = sqrt( sum_i r_i^2 / (n - 2) / sum_i (log x_i - mean log x)^2 ),

    r_i the residuals. b about 0 within its SE says y is O(1) in x. Needs n >= 3 positive
    points."""
    xs, ys = _as_float64(x, "x", (1,)), _as_float64(y, "y", (1,))
    if xs.shape != ys.shape:
        raise ValueError(f"x and y must have the same length, got {xs.size} and {ys.size}")
    if xs.size < 3:
        raise ValueError(f"the slope's standard error needs >= 3 points, got {xs.size}")
    for name, v in (("x", xs), ("y", ys)):
        if np.any(v <= 0):
            raise ValueError(f"{name} must be positive for a log-log fit, got {v.tolist()}")
    lx, ly = np.log(xs), np.log(ys)
    dx = lx - lx.mean()
    slope = float(dx @ (ly - ly.mean()) / (dx @ dx))
    resid = ly - ly.mean() - slope * dx
    return slope, float(math.sqrt(resid @ resid / (xs.size - 2) / (dx @ dx)))


@dataclass(frozen=True)
class PhiScaling:
    N: np.ndarray  # (n_settings,) widths
    values: dict[str, np.ndarray]  # `phi_summary` name -> (n_settings,), mean over samples
    slopes: dict[str, tuple[float, float]]  # name -> (slope, se) of log|value| against log N


def phi_across_settings(N: Sequence[float], phis: Sequence) -> PhiScaling:
    """The `phi_summary` statistics of Phi at several widths N (with nu = P/N and alpha = P/D
    fixed, so P differs between settings), each averaged over the leading sample axes of its
    Phi (..., P, P) (ensemble members, samples in time), and the log-log slope (`loglog_slope`)
    of each |value| against N: a slope of about 0 within its SE means O(1)."""
    widths = _as_float64(N, "N", (1,))
    if len(phis) != widths.size:
        raise ValueError(f"phis must hold one Phi per width: {len(phis)} for {widths.size} widths")
    summaries = [phi_summary(phi) for phi in phis]
    values = {name: np.array([s[name].mean() for s in summaries]) for name in summaries[0]}
    slopes = {name: loglog_slope(widths, np.abs(v)) for name, v in values.items()}
    return PhiScaling(N=widths, values=values, slopes=slopes)


# --- data spectra ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataSpectra:
    sv_x: np.ndarray  # (min(P, D_x),) singular values of X, descending
    sv_y: np.ndarray  # (min(P, D_y),) singular values of Y, descending
    commutator_eigs: np.ndarray  # (m,) |eigenvalues| of C on its m-dim support, descending
    commutator_size: float  # ||C||_F / (||XX^T||_F ||YY^T||_F)


def _column_space(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(U_r, s_r, s): the left singular vectors and values of A above the rank tolerance
    max(shape) eps s_max, and all thin singular values s."""
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > max(A.shape) * np.finfo(np.float64).eps * s[0]
    return U[:, keep], s[keep], s


def data_spectra(X, Y) -> DataSpectra:
    """The singular values of the data X (P, D_x) and targets Y (P, D_y), and the commutator

        C = [XX^T, YY^T] = XX^T YY^T - YY^T XX^T   (P x P),

    which vanishes exactly when the two sample-space Gram matrices share an eigenbasis. C is
    real antisymmetric, so its eigenvalues are +-i omega; `commutator_eigs` are the magnitudes
    omega (they come in pairs). Its normalised size is ||C||_F / (||XX^T||_F ||YY^T||_F).

    No P x P matrix is formed. With thin SVDs X = U_x S_x V_x^T, Y = U_y S_y V_y^T (only the
    singular values above the rank tolerance, rank K for a K-latent teacher), Q (P, m),
    m <= rank X + rank Y, an orthonormal basis of span(U_x, U_y) and M_x = Q^T U_x S_x,
    M_y = Q^T U_y S_y:

        XX^T = Q a Q^T,  a = M_x M_x^T;   YY^T = Q b Q^T,  b = M_y M_y^T;   C = Q (ab - ba) Q^T,

    so C's nonzero eigenvalues are those of the m x m matrix c = ab - ba, ||C||_F = ||c||_F,
    and ||XX^T||_F = sqrt(sum s_x^4). c is normal, so its eigenvalue magnitudes are its
    singular values. The cost is that of the thin SVDs, O(P D^2)."""
    Xa = _as_float64(X, "X", (2,))
    Ya = _as_float64(Y, "Y", (2,))
    if Ya.shape[0] != Xa.shape[0]:
        raise ValueError(f"Y must have P = {Xa.shape[0]} rows like X, got shape {Ya.shape}")
    for name, A in (("X", Xa), ("Y", Ya)):
        if not np.any(A):
            raise ValueError(f"{name} is zero, so the commutator's normalised size is undefined")
    U_x, s_x, sv_x = _column_space(Xa)
    U_y, s_y, sv_y = _column_space(Ya)
    Q, _, _ = _column_space(np.concatenate([U_x, U_y], axis=1))
    M_x, M_y = Q.T @ (U_x * s_x), Q.T @ (U_y * s_y)
    a, b = M_x @ M_x.T, M_y @ M_y.T
    c = a @ b - b @ a
    size = np.linalg.norm(c) / (math.sqrt(np.sum(s_x**4)) * math.sqrt(np.sum(s_y**4)))
    return DataSpectra(
        sv_x=sv_x,
        sv_y=sv_y,
        commutator_eigs=np.linalg.svd(c, compute_uv=False),
        commutator_size=float(size),
    )
