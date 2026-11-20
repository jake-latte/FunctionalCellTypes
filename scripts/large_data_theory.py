"""The exact finite-N theory of the `large_data` preset (phi = id, L = 1, readout c / N), as
predictions for the observables the large-data notebook measures. Pure functions only: nothing
here reads a run (scripts/large_data_compare.py does that).

The theory is that of latex/notes/large_data_saddle_point.tex, Section 5, with the readout gain
of Section 6.6 (c^2 = D for `sqrt_D_over_N`): integrating out the readout leaves an exact density
over the K x K overlap Q = u^T u / N of the effective first-layer weights u = U W_X / sqrt(D),

    p(Q) ~ det(Q)^{(N - K - 1)/2} exp{-N lam / 2 Tr[Omega_X^{-1} Q] + E_c(Q)},

E_c the exponent of `exponent_latent` (check_large_data_saddle_point.py) at c2 = c^2. Rather than
the saddle point alone, this module samples p(Q) by importance sampling from the Wishart law with
N degrees of freedom centred on the saddle point Q*: the Wishart determinant factor is the same
as the target's, so the weight is exp{-N lam / 2 Tr[Omega_X^{-1} Q] + N / 2 Tr[Q*^{-1} Q] + E_c(Q)}
and the expectations are exact at finite N up to Monte Carlo error (the saddle point misses
O(1/N) terms, about 3% at N = 64).

Given Q, Phi = Z Q Z^T exactly, and the readout is Gaussian, so every observable of a posterior
sample except the loss is an expectation over p(Q) of a closed form (`phi_statistics`,
`mse_terms`). The saddle-point note's `mse_formula` gives the single-sample variance as
tau / (lam N) Tr A; with a readout gain it is c^2 tau_eff / (lam N) Tr A, tau_eff = tau / c^2 the
effective ridge (`mse_terms` carries the c^2; its test shows the version without it is wrong).
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "latex" / "notes" / "scripts"))

import check_large_data_saddle_point as chk

from fct.large_data import phi_summary_from_features

PHI_CHUNK = 1000  # Q draws per batch of phi_statistics: memory is PHI_CHUNK x P x K floats
MIN_ESS_FRACTION = 0.05  # importance sampling below this ESS / n is not trusted


@dataclass(frozen=True)
class Moments:
    """The three K x K data matrices of the note's eq:moments: Sigma_z = Z^T Z / P,
    Omega_X = W_X^T W_X / D, Omega_Y = W_Y^T W_Y / D."""

    Sigma_z: np.ndarray
    Omega_X: np.ndarray
    Omega_Y: np.ndarray


def moments(Z: np.ndarray, W_X: np.ndarray, W_Y: np.ndarray) -> Moments:
    return Moments(*chk.latent_moments(Z, W_X, W_Y))


def effective_ridge(D: int, beta: float, lam: float, c2: float) -> float:
    """tau / c^2 = lam D / (beta c^2): the ridge of the shrinkage A under a readout gain c."""
    return lam * D / beta / c2


@dataclass(frozen=True)
class PosteriorQ:
    """Draws Q (n, K, K) of the exact density of the overlap, with self-normalised importance
    weights w (n,) summing to 1, their effective sample size and the saddle point Q_star."""

    Q: np.ndarray
    w: np.ndarray
    ess: float
    Q_star: np.ndarray


def saddle_point(m: Moments, N: int, D: int, beta: float, lam: float, c2: float) -> np.ndarray:
    """The stationary point of the note's action S^(c)(Q), started from the prior's Q."""
    return chk.solve_saddle(
        N, D, beta, lam, m.Sigma_z, m.Omega_X, m.Omega_Y, m.Omega_X / lam, c2=c2
    )


def posterior_q(
    m: Moments,
    N: int,
    D: int,
    beta: float,
    lam: float,
    c2: float,
    n_draws: int,
    rng: np.random.Generator,
) -> PosteriorQ:
    """`PosteriorQ` by importance sampling from Wishart(N, Q*/N) (module docstring).
    ValueError if the effective sample size is below `MIN_ESS_FRACTION` of the draws: the
    proposal is then too far from the target for the weights to be trusted."""
    K = m.Sigma_z.shape[0]
    Q_star = saddle_point(m, N, D, beta, lam, c2)
    draws = stats.wishart(df=N, scale=Q_star / N).rvs(size=n_draws, random_state=rng)
    Q = np.asarray(draws, dtype=float).reshape(n_draws, K, K)
    log_w = (
        -0.5 * N * lam * np.einsum("kl,slk->s", np.linalg.inv(m.Omega_X), Q)
        + 0.5 * N * np.einsum("kl,slk->s", np.linalg.inv(Q_star), Q)
        + chk.exponent_latent(Q, m.Sigma_z, m.Omega_Y, N, D, beta, lam, c2)
    )
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    ess = 1.0 / np.sum(w**2)
    if ess < MIN_ESS_FRACTION * n_draws:
        raise ValueError(
            f"importance sampling of p(Q) at N = {N}: ESS {ess:.0f} of {n_draws} draws is below "
            f"{MIN_ESS_FRACTION:.0%}; the Wishart proposal at the saddle point does not fit"
        )
    return PosteriorQ(Q, w, ess, Q_star)


def prior_q(m: Moments, N: int, lam: float, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """(n_draws, K, K) draws of Q under the weight prior alone: u_i iid N(0, Omega_X / lam), so
    Q = u^T u / N is Wishart(N, Omega_X / (lam N))."""
    K = m.Omega_X.shape[0]
    draws = stats.wishart(df=N, scale=m.Omega_X / (lam * N)).rvs(size=n_draws, random_state=rng)
    return np.asarray(draws, dtype=float).reshape(n_draws, K, K)


def weighted_mean(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The w-weighted mean over the first axis (w sums to 1)."""
    return np.tensordot(w, values, axes=(0, 0))


def weighted_se(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The delta-method standard error of the self-normalised importance-sampling mean."""
    centred = values - weighted_mean(values, w)
    return np.sqrt(np.tensordot(w**2, centred**2, axes=(0, 0)))


def shrinkage(Q: np.ndarray, Sigma_z: np.ndarray, tau_eff: float) -> np.ndarray:
    """A = Q (Q + tau_eff Sigma_z^{-1})^{-1} (eq:shrink), batched over leading axes of Q."""
    return Q @ np.linalg.inv(Q + tau_eff * np.linalg.inv(Sigma_z))


def mse_terms(
    Q: np.ndarray,
    m: Moments,
    Sigma_eval: np.ndarray,
    N: int,
    D: int,
    beta: float,
    lam: float,
    c2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(bias, variance) of the expected mse of one posterior sample at fixed Q, on inputs whose
    latent second moment is Sigma_eval (the training Sigma_z for the train mse, that of the
    held-out latents for the test mse), in the code's normalisation (mean over points and
    outputs):

        bias     = Tr[Omega_Y (I - A)^T Sigma_eval (I - A)],   the posterior mean's error;
        variance = (c^2 tau_eff / (lam N)) Tr[Q (tau_eff I + Sigma_z Q)^{-1} Sigma_eval],

    which is (c^2 tau_eff / (lam N)) Tr A on the training inputs (eq:mse with the readout gain).
    Batched over leading axes of Q."""
    K = Q.shape[-1]
    tau_eff = effective_ridge(D, beta, lam, c2)
    resid = np.eye(K) - shrinkage(Q, m.Sigma_z, tau_eff)
    bias = np.einsum("kl,...ml,mn,...nk->...", m.Omega_Y, resid, Sigma_eval, resid, optimize=True)
    kernel = Q @ np.linalg.inv(tau_eff * np.eye(K) + m.Sigma_z @ Q)
    variance = c2 * tau_eff / (lam * N) * np.einsum("...kl,lk->...", kernel, Sigma_eval)
    return bias, variance


def phi_statistics(Z: np.ndarray, Q: np.ndarray, u: np.ndarray, n_eigs: int) -> dict:
    """The Phi observables of the notebook for Phi = Z Q Z^T, each with the leading axes of Q:
    the six `fct.large_data.phi_summary` statistics, "phi_trace" (tr Phi / P), "phi_top_eigs"
    (the n_eigs largest eigenvalues of Phi) and "phi_proj" (u_k^T Phi u_k). Phi is not formed:
    the features Z chol(Q) sqrt(K) have Phi = F F^T / K, which `phi_summary_from_features`
    takes, and the nonzero eigenvalues of Phi are those of chol(Q)^T Z^T Z chol(Q)."""
    K = Q.shape[-1]
    if n_eigs > K:
        raise ValueError(f"Phi = Z Q Z^T has rank K = {K}; asked for {n_eigs} eigenvalues")
    lead = Q.shape[:-2]
    flat = Q.reshape(-1, K, K)
    L = np.linalg.cholesky(flat)
    chunks = [
        phi_summary_from_features(np.sqrt(K) * Z @ L[i : i + PHI_CHUNK])
        for i in range(0, len(L), PHI_CHUNK)
    ]
    out = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    gram = np.swapaxes(L, -1, -2) @ (Z.T @ Z) @ L
    out["phi_trace"] = out["diag_mean"]
    out["phi_top_eigs"] = np.linalg.eigvalsh(gram)[:, ::-1][:, :n_eigs]
    ZTu = Z.T @ u
    out["phi_proj"] = np.einsum("kj,skl,lj->sj", ZTu, flat, ZTu)
    return {k: v.reshape(lead + v.shape[1:]) for k, v in out.items()}


def posterior_mean_mse(chain_means: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(estimate, jackknife SE) of the mse of the posterior-mean predictor from B independent
    chains, chain_means (B, ...) each chain's average prediction and y (...) the targets.

    The average of the chain means fbar carries the chains' own noise, E|fbar - y|^2 =
    |E f - y|^2 + Var(fbar), so Var(fbar) = s^2 / B (s^2 the between-chain variance, ddof 1)
    is subtracted: the estimate is unbiased for the error of the exact posterior mean whatever
    the chains' length, as long as they are independent and unbiased. The SE is the
    leave-one-chain-out jackknife."""
    B = chain_means.shape[0]
    if B < 3:
        # each leave-one-out replicate needs 2 chains for its between-chain variance
        raise ValueError(f"the jackknifed posterior-mean mse needs at least 3 chains, got {B}")

    def estimate(means: np.ndarray) -> float:
        n = means.shape[0]
        fbar = means.mean(axis=0)
        return float(np.mean((fbar - y) ** 2) - np.mean(means.var(axis=0, ddof=1)) / n)

    full = estimate(chain_means)
    loo = np.array([estimate(np.delete(chain_means, b, axis=0)) for b in range(B)])
    se = np.sqrt((B - 1) / B * np.sum((loo - loo.mean()) ** 2))
    return full, float(se)


def euler_variance_factor(curvature: np.ndarray, step: float) -> np.ndarray:
    """The stationary variance of the Euler-Maruyama (SGLD) chain
    x <- x - step H x + sqrt(2 step / beta) xi on a quadratic of curvature H, relative to the
    exact 1 / (beta H): 1 / (1 - step H / 2). ValueError where the chain diverges (step H >= 2)."""
    hH = step * np.asarray(curvature, dtype=float)
    if np.any(hH >= 2):
        raise ValueError(f"step x curvature {hH.max():.3g} >= 2: the Euler chain diverges")
    return 1.0 / (1.0 - hH / 2.0)


def readout_euler_excess(
    a: np.ndarray, variance_term: float, step: float, beta: float, lam: float
) -> float:
    """The excess of the single-sample variance term caused by the SGLD step in the readout
    alone, at fixed first layer: the readout mode along shrinkage eigenvalue a_k has loss
    curvature lam / (beta (1 - a_k)) and carries a share a_k / sum(a) of `variance_term`
    (c^2 tau_eff / (lam N) Tr A). The first layer's own modes, some stiffer, are left out, so
    this is a partial estimate of the Euler bias of the mse, not all of it."""
    a = np.asarray(a, dtype=float)
    factor = euler_variance_factor(lam / (beta * (1.0 - a)), step)
    return float(variance_term * np.sum(a * (factor - 1.0)) / np.sum(a))


def delta_method_se(fun, X: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """The importance-sampling standard error of fun(E_w[X]), a smooth function of a weighted
    mean, by the delta method: the influence of draw s is the directional derivative of `fun`
    at the mean along X_s - mean, taken by a forward difference of relative size `eps`."""
    mean = weighted_mean(X, w)
    f0 = np.asarray(fun(mean), dtype=float)
    infl = np.stack([(np.asarray(fun(mean + eps * (x - mean))) - f0) / eps for x in X])
    return np.sqrt(np.tensordot(w**2, infl**2, axes=(0, 0)))


def posterior_mean_bias(A_mean: np.ndarray, m: Moments, Sigma_eval: np.ndarray) -> float:
    """The mse of the posterior-mean predictor W_Y E[A]^T z on inputs of latent second moment
    Sigma_eval: Tr[Omega_Y (I - E[A])^T Sigma_eval (I - E[A])]."""
    resid = np.eye(A_mean.shape[-1]) - A_mean
    return float(np.trace(m.Omega_Y @ resid.T @ Sigma_eval @ resid))


@dataclass(frozen=True)
class LimitTeacher:
    """The preset's teacher as P, D -> infinity (the note's Section 6.2): its moments, the
    latent covariance Cov z (for the training-mean baseline) and weight_lambda."""

    moments: Moments
    C_z: np.ndarray
    lam: float


def limit_teacher() -> LimitTeacher:
    p = chk.preset()
    return LimitTeacher(Moments(p.Sigma_z, p.Omega_X, p.Omega_Y), p.C_z, p.lam)


def limit_mse(t: LimitTeacher, beta: float, D: int = 4096) -> tuple[float, float]:
    """(one sample, posterior mean) mse on the teacher's distribution in the limit, gamma = 1
    and readout gain c^2 = D, where the saddle point does not depend on N (eq:S-c) and the
    fluctuations of Q vanish."""
    Q = saddle_point(t.moments, D, D, beta, t.lam, float(D))
    bias, var = mse_terms(Q, t.moments, t.moments.Sigma_z, D, D, beta, t.lam, float(D))
    return float(bias + var), float(bias)


def beta_crossing(fun, level: float, lo: float, hi: float) -> float:
    """The beta in [lo, hi] at which the decreasing fun(beta) falls to `level`, by Brent's
    method on log beta. ValueError unless fun(lo) > level > fun(hi): a crossing outside the
    bracket is not silently reported as the bracket's end."""
    f_lo, f_hi = fun(lo) - level, fun(hi) - level
    if not (f_lo > 0 > f_hi):
        raise ValueError(
            f"no crossing of {level:g} in beta in [{lo:g}, {hi:g}]: f - level is {f_lo:+.3g} at "
            f"lo and {f_hi:+.3g} at hi"
        )
    root = optimize.brentq(lambda t: fun(np.exp(t)) - level, np.log(lo), np.log(hi), xtol=1e-6)
    return float(np.exp(root))
