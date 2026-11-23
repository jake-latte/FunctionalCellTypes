"""Checks for latex/notes/large_data_saddle_point.tex (iid prior, L = 1, linear teacher).

Model: h = U x / sqrt(D), f = V^T phi(h) / N, posterior
    p(U, V) ~ exp{ -beta N / (2 P D) |F - Y|^2 - lam / 2 (|U|^2 + |V|^2) },
data X = Z W_X^T, Y = Z W_Y^T with Z (P, K). kappa = beta / (P D), tau = lam D / beta.
Every check asserts; the prints are a record of the numbers the note quotes.

1. Readout integral (the lemma of Section 2.1): the Gaussian integral over V done in weight
   space equals  -D/2 log det(I + kappa Phi / lam) - N/2 Tr Y^T (Phi / lam + 1 / kappa)^{-1} Y
   (plus the prior's normalisation), with P > N so that Phi is singular.
2. Latent reduction (Section 5): for phi = id that P x P expression equals the K x K one, and
   the action S(Q) is the site term minus that exponent over N.
3. Density of Q (K = 1 and K = 2): <Q> over the weight posterior, by reweighting prior draws
   of the full U, against quadrature of the exact density of Q (Wishart Jacobian included).
4. eq:mse: the training error of readouts V sampled from their exact conditional posterior.
5. Regimes (K = 1, D / N = 0.5, 1, 2): <q> from the exact density against the saddle-point
   predictions at beta = O(1), beta = b sqrt(D) (below and above b_c) and beta = bt D.
6. Matrix saddle point (K = 3, the preset's teacher in the limit Omega = I / K): the
   stationarity equation, the regime formulae, partial condensation, the readout scale
   sqrt(D), and the table of the code's scaling.

Needs numpy and scipy only. Run from the git root:
    <venv>/bin/python latex/notes/scripts/check_large_data_saddle_point.py
with <venv> the repo's environment (.venv of the main checkout; a worktree has none).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import optimize

SEED = 3
LAM = 1.3  # weight_lambda in checks 1-5 (not 1, so that its powers are tested)
PRESET_BETA, PRESET_LAM = 10.0, 1.0
PRESET_WIDTHS = (1.0, 0.7, 0.4)  # latent k is uniform on [0, a_k]
PRESET_NS = (64, 128, 256, 512, 1024)
PRESET_NU, PRESET_ALPHA = 2.0, 2.0
N_SE = 4.0  # Monte Carlo agreement is asserted within N_SE standard errors


# --- 1. readout integral ---------------------------------------------------------------------
def readout_logint_weight_space(F, Y, kappa, lam):
    """log of int dV exp(-lam/2 |V|^2 - N kappa / 2 |F V / N - Y|^2), V (N, D), done directly."""
    N, D = F.shape[1], Y.shape[1]
    prec = lam * np.eye(N) + kappa / N * F.T @ F  # precision of each column of V
    lin = kappa * F.T @ Y  # (N, D) linear terms
    quad = 0.5 * np.sum(lin * np.linalg.solve(prec, lin)) - 0.5 * N * kappa * np.sum(Y**2)
    return D * (0.5 * N * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(prec)[1]) + quad


def readout_logint_kernel(F, Y, kappa, lam):
    P, N = F.shape
    D = Y.shape[1]
    Phi = F @ F.T / N
    logdet = np.linalg.slogdet(np.eye(P) + kappa * Phi / lam)[1]
    data = np.sum(Y * np.linalg.solve(Phi / lam + np.eye(P) / kappa, Y))
    return 0.5 * N * D * np.log(2 * np.pi / lam) - 0.5 * D * logdet - 0.5 * N * data


def check_readout_integral(rng):
    P, N, D, kappa = 9, 5, 4, 0.37
    F, Y = rng.normal(size=(P, N)), rng.normal(size=(P, D))
    a = readout_logint_weight_space(F, Y, kappa, LAM)
    b = readout_logint_kernel(F, Y, kappa, LAM)
    print(
        f"1. readout integral, P={P} > N={N}: weight space {a:.12f}, kernel form {b:.12f}, "
        f"|diff| {abs(a - b):.1e}"
    )
    assert abs(a - b) < 1e-9


# --- 2. latent reduction ---------------------------------------------------------------------
def teacher(rng, P, D, widths):
    K = len(widths)
    Z = rng.uniform(size=(P, K)) * np.asarray(widths)
    W_X, W_Y = rng.normal(size=(D, K)) / np.sqrt(K), rng.normal(size=(D, K)) / np.sqrt(K)
    return Z, W_X, W_Y


def latent_moments(Z, W_X, W_Y):
    """Sigma_z, Omega_X, Omega_Y of the note."""
    D = W_X.shape[0]
    return Z.T @ Z / Z.shape[0], W_X.T @ W_X / D, W_Y.T @ W_Y / D


def exponent_kernel(U, Z, W_X, W_Y, beta, lam):
    """-D/2 log det(I + kappa Phi/lam) - N/2 Tr Y^T (Phi/lam + 1/kappa)^{-1} Y, phi = id.
    U (..., N, D): batched over leading axes."""
    P, D = Z.shape[0], W_X.shape[0]
    N = U.shape[-2]
    kappa = beta / (P * D)
    X, Y = Z @ W_X.T, Z @ W_Y.T
    H = np.einsum("...id,pd->...pi", U, X) / np.sqrt(D)
    Phi = H @ np.swapaxes(H, -1, -2) / N
    logdet = np.linalg.slogdet(np.eye(P) + kappa * Phi / lam)[1]
    Lam = np.linalg.inv(Phi / lam + np.eye(P) / kappa)
    return -0.5 * D * logdet - 0.5 * N * np.einsum("pa,...pq,qa->...", Y, Lam, Y)


def exponent_latent(Q, Sigma_z, Omega_Y, N, D, beta, lam, c2=1.0):
    """The same exponent from the K x K matrix Q (..., K, K). `c2` is the square of a readout
    scale, f = sqrt(c2) V^T phi / N (1 in the code; D in Section 6.6)."""
    K = Sigma_z.shape[0]
    tau = lam * D / beta / c2
    logdet = np.linalg.slogdet(np.eye(K) + Q @ Sigma_z / tau)[1]
    R = np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
    return -0.5 * D * logdet - 0.5 * lam * N * D / c2 * np.einsum("kl,...lk->...", Omega_Y, R)


def site_term(Q, lam, Omega_X):
    """lam/2 Tr(Omega_X^{-1} Q) - 1/2 log det Q: S_site of the note up to a constant."""
    return (
        0.5 * lam * np.einsum("kl,...lk->...", np.linalg.inv(Omega_X), Q)
        - 0.5 * np.linalg.slogdet(Q)[1]
    )


def action(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2=1.0):
    """S(Q) of eq:S-Q, without the constant -K/2 - log det(lam Omega_X^{-1}) / 2."""
    return (
        site_term(Q, lam, Omega_X) - exponent_latent(Q, Sigma_z, Omega_Y, N, D, beta, lam, c2) / N
    )


def action_written_out(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y):
    """eq:S-Q term by term, as printed in the note (an independent transcription)."""
    K = Q.shape[0]
    tau = lam * D / beta
    return (
        0.5 * lam * np.trace(np.linalg.solve(Omega_X, Q))
        - 0.5 * np.log(np.linalg.det(Q))
        + 0.5 * (D / N) * np.log(np.linalg.det(np.eye(K) + Q @ Sigma_z / tau))
        + 0.5 * lam * D * np.trace(Omega_Y @ np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z)))
    )


def check_latent_reduction(rng):
    P, N, D, beta = 11, 6, 7, 4.0
    Z, W_X, W_Y = teacher(rng, P, D, PRESET_WIDTHS)
    Sigma_z, Omega_X, Omega_Y = latent_moments(Z, W_X, W_Y)
    U = rng.normal(size=(N, D))
    u = U @ W_X / np.sqrt(D)
    Q = u.T @ u / N
    a = exponent_kernel(U, Z, W_X, W_Y, beta, LAM)
    b = exponent_latent(Q, Sigma_z, Omega_Y, N, D, beta, LAM)
    print(
        f"2. latent reduction, K=3, P={P}, N={N}, D={D}: P x P form {a:.12f}, K x K form "
        f"{b:.12f}, |diff| {abs(a - b):.1e}"
    )
    assert abs(a - b) < 1e-9
    args = (N, D, beta, LAM, Sigma_z, Omega_X, Omega_Y)
    assert abs(action(Q, *args) - action_written_out(Q, *args)) < 1e-10
    assert abs(action(Q, *args) - (site_term(Q, LAM, Omega_X) - a / N)) < 1e-10


# --- 3. the exact density of Q against the weight posterior ------------------------------------
def log_density_q(q, N, D, beta, lam, s, om_x, om_y):
    """log p(q) + const for K = 1: Wishart (Gamma) density of q = sum u_i^2 / N under the prior
    u_i ~ N(0, om_x / lam), times the exponent of `exponent_latent`."""
    tau = lam * D / beta
    return (
        0.5 * (N - 2) * np.log(q)
        - 0.5 * N * lam * q / om_x
        - 0.5 * D * np.log1p(q * s / tau)
        - 0.5 * lam * N * D * om_y / (q + tau / s)
    )


def exact_mean_q(N, D, beta, lam, s, om_x, om_y, n_grid=40001, n_sd=30.0):
    """<q> under `log_density_q`, by quadrature in t = log q about the mode."""
    args = (N, D, beta, lam, s, om_x, om_y)

    def neg(t):
        return -(log_density_q(np.exp(t), *args) + t)  # dq = q dt

    t0 = optimize.minimize_scalar(
        neg, bounds=(-20.0, 20.0), method="bounded", options={"xatol": 1e-12}
    ).x
    eps = 1e-4
    width = n_sd / np.sqrt((neg(t0 + eps) - 2 * neg(t0) + neg(t0 - eps)) / eps**2)
    t = np.linspace(t0 - width, t0 + width, n_grid)
    w = np.exp(-(neg(t) - neg(t0)))
    return np.sum(w * np.exp(t)) / np.sum(w)


def exact_mean_Q_2x2(N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, n_t=90, n_rho=70):
    """<Q> for K = 2 under p(Q) ~ det(Q)^{(N-3)/2} exp(-N lam/2 Tr Omega_X^{-1} Q + exponent),
    by Gauss-Legendre quadrature over Q = [[a, c], [c, b]] with a = e^{t_a}, b = e^{t_b},
    c = rho sqrt(a b), for which dQ = a b sqrt(a b) dt_a dt_b d rho."""
    scale = np.trace(Omega_X) / (2 * lam)
    x_t, w_t = np.polynomial.legendre.leggauss(n_t)
    x_r, w_r = np.polynomial.legendre.leggauss(n_rho)
    lo, hi = np.log(scale * 1e-4), np.log(scale * 30.0)
    t = 0.5 * (hi - lo) * x_t + 0.5 * (hi + lo)
    a, b, rho = np.meshgrid(np.exp(t), np.exp(t), x_r, indexing="ij")
    c = rho * np.sqrt(a * b)
    Q = np.stack([np.stack([a, c], -1), np.stack([c, b], -1)], -2)
    logp = (
        0.5 * (N - 3) * np.linalg.slogdet(Q)[1]
        - 0.5 * N * lam * np.einsum("kl,...lk->...", np.linalg.inv(Omega_X), Q)
        + exponent_latent(Q, Sigma_z, Omega_Y, N, D, beta, lam)
        + 1.5 * np.log(a * b)
    )
    w = np.exp(logp - logp.max()) * w_t[:, None, None] * w_t[None, :, None] * w_r[None, None, :]
    return np.einsum("abr,abrkl->kl", w, Q) / w.sum()


def reweighted_mean_Q(rng, Z, W_X, W_Y, N, beta, lam, n_draws=200_000, n_batches=20):
    """<Q> and its standard error over the weight posterior: prior draws of the full U (N, D),
    weighted by the P x P exponent that the readout integral leaves."""
    D = W_X.shape[0]
    Qs, logws = [], []
    for _ in range(n_batches):
        U = rng.normal(size=(n_draws // n_batches, N, D)) / np.sqrt(lam)
        u = U @ W_X / np.sqrt(D)
        Qs.append(np.swapaxes(u, -1, -2) @ u / N)
        logws.append(exponent_kernel(U, Z, W_X, W_Y, beta, lam))
    Q, logw = np.concatenate(Qs), np.concatenate(logws)
    w = np.exp(logw - logw.max())
    mean = np.einsum("s,skl->kl", w, Q) / w.sum()
    se = np.sqrt(np.einsum("s,skl->kl", w**2, (Q - mean) ** 2)) / w.sum()
    return mean, se


def check_q_density(rng):
    P, N, D, beta = 9, 6, 5, 12.0
    Z, W_X, W_Y = teacher(rng, P, D, (1.0,))
    Sigma_z, Omega_X, Omega_Y = latent_moments(Z, W_X, W_Y)
    mean, se = (m[0, 0] for m in reweighted_mean_Q(rng, Z, W_X, W_Y, N, beta, LAM))
    exact = exact_mean_q(N, D, beta, LAM, Sigma_z[0, 0], Omega_X[0, 0], Omega_Y[0, 0])
    prior = Omega_X[0, 0] / LAM
    print(
        f"3. density of q, K=1, P={P}, N={N}, D={D}, beta={beta:g}: weight-space <q> "
        f"{mean:.5f} +- {se:.5f}, quadrature {exact:.5f} (prior mean {prior:.5f}), "
        f"|diff|/SE {abs(mean - exact) / se:.2f}"
    )
    assert abs(mean - exact) < N_SE * se
    assert abs(exact - prior) > 20 * se  # the check is not vacuous


def check_Q_density_2x2(rng):
    P, N, D, beta = 9, 6, 5, 12.0
    Z, W_X, W_Y = teacher(rng, P, D, (1.0, 0.7))
    Sigma_z, Omega_X, Omega_Y = latent_moments(Z, W_X, W_Y)
    args = (Sigma_z, Omega_X, Omega_Y)
    prior = exact_mean_Q_2x2(N, D, 1e-9, LAM, *args)  # the quadrature on a known answer
    assert np.abs(prior - Omega_X / LAM).max() < 1e-6
    exact = exact_mean_Q_2x2(N, D, beta, LAM, *args)
    mean, se = reweighted_mean_Q(rng, Z, W_X, W_Y, N, beta, LAM)
    z = np.abs(mean - exact) / se
    shift = np.abs(exact - Omega_X / LAM) / se
    iu = np.triu_indices(2)
    print(
        f"   density of Q, K=2, same sizes: weight-space <Q> {np.round(mean[iu], 5)} +- "
        f"{np.round(se[iu], 5)}, quadrature {np.round(exact[iu], 5)} (prior mean "
        f"{np.round((Omega_X / LAM)[iu], 5)}), max |diff|/SE {z.max():.2f}"
    )
    assert z.max() < N_SE
    assert shift.max() > 20  # the check is not vacuous


# --- 4. eq:mse ---------------------------------------------------------------------------------
def shrinkage(Q, tau, Sigma_z):
    """A = Q (Q + tau Sigma_z^{-1})^{-1} of eq:shrink."""
    return Q @ np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))


def mse_formula(Q, tau, lam, N, Sigma_z, Omega_Y):
    """eq:mse: (mse of the posterior mean, expected mse of a posterior sample)."""
    A = shrinkage(Q, tau, Sigma_z)
    resid = np.eye(Q.shape[0]) - A
    mean = np.trace(Omega_Y @ resid.T @ Sigma_z @ resid)
    return mean, mean + tau / (lam * N) * np.trace(A)


def sampled_readout_mse(rng, F, Y, kappa, lam, n_samples):
    """Train mse of readouts V drawn from p(V | U) ~ exp(-lam/2 |V|^2 - N kappa/2 |F V/N - Y|^2):
    its mean over the draws and the standard error."""
    N = F.shape[1]
    prec = lam * np.eye(N) + kappa / N * F.T @ F
    mean = np.linalg.solve(prec, kappa * F.T @ Y)  # (N, D)
    chol = np.linalg.cholesky(np.linalg.inv(prec))
    V = mean + np.einsum("ij,sjd->sid", chol, rng.normal(size=(n_samples, N, Y.shape[1])))
    mse = np.mean((np.einsum("pi,sid->spd", F, V) / N - Y) ** 2, axis=(1, 2))
    return mse.mean(), mse.std(ddof=1) / np.sqrt(n_samples)


def check_mse_formula(rng):
    P, N, D, beta = 11, 6, 7, 60.0
    Z, W_X, W_Y = teacher(rng, P, D, PRESET_WIDTHS)
    Sigma_z, _, Omega_Y = latent_moments(Z, W_X, W_Y)
    u = rng.normal(size=(N, D)) / np.sqrt(LAM) @ W_X / np.sqrt(D)
    mc, se = sampled_readout_mse(rng, Z @ u.T, Z @ W_Y.T, beta / (P * D), LAM, 100_000)
    of_mean, of_sample = mse_formula(u.T @ u / N, LAM * D / beta, LAM, N, Sigma_z, Omega_Y)
    print(
        f"4. eq:mse, K=3, P={P}, N={N}, D={D}, beta={beta:g}: sampled readouts {mc:.5f} +- "
        f"{se:.5f}, formula {of_sample:.5f} (posterior mean alone {of_mean:.5f}), "
        f"|diff|/SE {abs(mc - of_sample) / se:.2f}"
    )
    assert abs(mc - of_sample) < N_SE * se
    assert of_sample - of_mean > 20 * se  # the variance term is tested


# --- 5. regimes, K = 1 -------------------------------------------------------------------------
def saddle_q(N, D, beta, lam, s, om_x, om_y):
    """The stationary point of S(q) (the action without the O(1/N) Jacobian correction)."""
    tau = lam * D / beta

    def S(t):
        q = np.exp(t)
        return (
            0.5 * lam * q / om_x
            - 0.5 * t
            + 0.5 * D / N * np.log1p(q * s / tau)
            + 0.5 * lam * D * om_y / (q + tau / s)
        )

    def dS(q):
        return (
            0.5 * lam / om_x
            - 0.5 / q
            + 0.5 * D / N / (q + tau / s)
            - 0.5 * lam * D * om_y / (q + tau / s) ** 2
        )

    q = np.exp(optimize.minimize_scalar(S, bounds=(-20.0, 20.0), method="bounded").x)
    return optimize.brentq(dS, 0.9 * q, 1.1 * q, xtol=1e-15, rtol=1e-15)


@dataclass(frozen=True)
class Scalars:
    """The K = 1 problem: lam, s = Sigma_z, the two Omegas and gamma = D / N."""

    lam: float
    s: float
    om_x: float
    om_y: float
    gamma: float

    @property
    def b_c(self):
        return self.lam / (self.s * np.sqrt(self.om_x * self.om_y))

    @property
    def om_bar(self):
        """omega_x # omega_y, the note's bar-Omega."""
        return np.sqrt(self.om_x * self.om_y)

    def sizes(self, N):
        return N, int(self.gamma * N)

    def problem(self, N, beta):
        N, D = self.sizes(N)
        return N, D, beta, self.lam, self.s, self.om_x, self.om_y


@dataclass(frozen=True)
class Regime:
    """One scaling of beta with D, a statistic of (q, N, D, beta) and its predicted limit."""

    label: str
    beta: Callable[[int], float]
    statistic: Callable[[float, int, int, float, Scalars], float]
    limit: Callable[[Scalars], float]
    abs_tol: float  # on |statistic - limit| at the largest N, for <q> and saddle


def regimes(p: Scalars) -> list[Regime]:
    beta0, b_lo, b_hi, bt = 3.0, 0.6 * p.b_c, 2.5 * p.b_c, 2.0

    def tau_over_s(D, beta):
        return p.lam * D / beta / p.s

    return [
        Regime(
            "(i) beta = 3: N (q - omega_x/lam), eq:code-Q",
            lambda D: beta0,
            lambda q, N, D, beta, p: N * (q - p.om_x / p.lam),
            lambda p: p.om_x**2 / p.lam**3 * (beta0**2 * p.s**2 * p.om_y / p.gamma - beta0 * p.s),
            1e-3,
        ),
        Regime(
            "(ii) beta = 0.6 b_c sqrt(D): q, eq:marginal-Q",
            lambda D: b_lo * np.sqrt(D),
            lambda q, N, D, beta, p: q,
            lambda p: 1 / (p.lam / p.om_x - b_lo**2 * p.s**2 * p.om_y / p.lam),
            3e-3,
        ),
        Regime(
            "(ii) the same: output shrinkage A -> 0",
            lambda D: b_lo * np.sqrt(D),
            lambda q, N, D, beta, p: q / (q + tau_over_s(D, beta)),
            lambda p: 0.0,
            2e-3,
        ),
        Regime(
            "(iii) beta = 2.5 b_c sqrt(D): q / sqrt(D), eq:thresholds",
            lambda D: b_hi * np.sqrt(D),
            lambda q, N, D, beta, p: q / np.sqrt(D),
            lambda p: p.om_bar - p.lam / (b_hi * p.s),
            1e-3,
        ),
        Regime(
            "(iii) the same: output shrinkage A",
            lambda D: b_hi * np.sqrt(D),
            lambda q, N, D, beta, p: q / (q + tau_over_s(D, beta)),
            lambda p: 1 - p.b_c / b_hi,
            1e-3,
        ),
        Regime(
            "(iv) beta = 2 D: q - sqrt(D) (omega_x # omega_y) + tau/s, the O(1) term of eq:interp",
            lambda D: bt * D,
            lambda q, N, D, beta, p: q - np.sqrt(D) * p.om_bar + tau_over_s(D, beta),
            lambda p: -(p.gamma - 1) * p.om_x / (2 * p.lam),
            3e-3,
        ),
        Regime(
            "(iv) the same: 1 - A",
            lambda D: bt * D,
            lambda q, N, D, beta, p: 1 - q / (q + tau_over_s(D, beta)),
            lambda p: 0.0,
            3e-3,
        ),
    ]


def regime_values(regime: Regime, p: Scalars, N: int) -> tuple[float, float]:
    """The regime's statistic at width N from the exact <q> and from the saddle point."""
    _, D = p.sizes(N)
    beta = regime.beta(D)
    args = p.problem(N, beta)
    return tuple(regime.statistic(q, N, D, beta, p) for q in (exact_mean_q(*args), saddle_q(*args)))


def check_regimes(Ns=(10**2, 10**4, 10**6)):
    print(
        "5. regimes, K=1, lam=1.3, s=0.6, omega_x=0.5, omega_y=0.8: statistic from the exact "
        "<q> (and from the saddle point) at N = " + ", ".join(f"{N:g}" for N in Ns)
    )
    for gamma in (0.5, 1.0, 2.0):
        p = Scalars(LAM, 0.6, 0.5, 0.8, gamma)
        print(f"   D/N = {gamma:g}: b_c = {p.b_c:.4f}, omega_x # omega_y = {p.om_bar:.4f}")
        for regime in regimes(p):
            values = [regime_values(regime, p, N) for N in Ns]
            limit = regime.limit(p)
            cells = "  ".join(f"{e:.5f} ({s:.5f})" for e, s in values)
            print(f"     {regime.label}: {cells}  -> {limit:.5f}")
            for value in values[-1]:
                assert abs(value - limit) < regime.abs_tol, (regime.label, gamma, value, limit)
            errors = [abs(e - limit) for e, _ in values]
            assert errors[-1] <= errors[0], (regime.label, gamma, errors)  # it converges


# --- 6. matrix saddle point, K = 3 -------------------------------------------------------------
def sym_fun(A, fun):
    w, V = np.linalg.eigh(A)
    return (V * fun(w)) @ V.T


def geometric_mean(A, B):
    """A # B = A^{1/2} (A^{-1/2} B A^{-1/2})^{1/2} A^{1/2}: the solution X of X A^{-1} X = B."""
    Ah = sym_fun(A, np.sqrt)
    Ahi = np.linalg.inv(Ah)
    return Ah @ sym_fun(Ahi @ B @ Ahi, np.sqrt) @ Ah


def stationarity_residual(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2=1.0):
    """Q^{-1} - [lam Omega_X^{-1} - (lam D / c2) R Omega_Y R + (D/N) R], relative to
    lam Omega_X^{-1}, with R = (Q + (tau / c2) Sigma_z^{-1})^{-1} (eq:saddle-Q)."""
    tau = lam * D / beta / c2
    R = np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
    rhs = lam * np.linalg.inv(Omega_X) - lam * D / c2 * R @ Omega_Y @ R + D / N * R
    return np.abs(np.linalg.inv(Q) - rhs).max() / np.abs(lam * np.linalg.inv(Omega_X)).max()


def solve_saddle(N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, Q0, c2=1.0):
    """Minimise S over Q = exp(B), B symmetric (so Q stays positive definite at any scale),
    and assert that the minimiser satisfies eq:saddle-Q."""
    K = Sigma_z.shape[0]
    iu = np.triu_indices(K)

    def to_Q(theta):
        B = np.zeros((K, K))
        B[iu] = theta
        return sym_fun(B + B.T - np.diag(np.diag(B)), np.exp)

    def S(theta):
        return action(to_Q(theta), N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2)

    res = optimize.minimize(
        S,
        sym_fun(Q0, np.log)[iu],
        method="Nelder-Mead",
        options={
            "xatol": 1e-11,
            "fatol": 1e-15,
            "maxiter": 40000,
            "maxfev": 40000,
            "adaptive": True,
        },
    )
    Q = to_Q(res.x)
    residual = stationarity_residual(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2)
    assert residual < 1e-6, residual
    return Q


@dataclass(frozen=True)
class Preset:
    """The preset's teacher in the limit P, D -> infinity: Sigma_z = E z z^T, Omega = I / K."""

    lam: float
    beta: float
    Sigma_z: np.ndarray
    C_z: np.ndarray  # Cov z
    Omega_X: np.ndarray
    Omega_Y: np.ndarray

    @property
    def K(self):
        return self.Sigma_z.shape[0]

    @property
    def s(self):
        return np.linalg.eigvalsh(self.Sigma_z)[::-1]

    @property
    def b_k(self):
        return self.lam * self.K / self.s

    @property
    def data(self):
        return self.lam, self.Sigma_z, self.Omega_X, self.Omega_Y

    @property
    def Q_prior(self):
        return self.Omega_X / self.lam


def preset() -> Preset:
    a = np.asarray(PRESET_WIDTHS)
    K = len(a)
    return Preset(
        PRESET_LAM,
        PRESET_BETA,
        np.outer(a, a) / 4 + np.diag(a**2) / 12,
        np.diag(a**2) / 12,
        np.eye(K) / K,
        np.eye(K) / K,
    )


def top(A):
    return np.linalg.eigvalsh(A)[-1]


def top_general(A):
    """Largest eigenvalue of a matrix similar to a symmetric positive one (the shrinkage)."""
    return np.linalg.eigvals(A).real.max()


def check_preset_constants(p: Preset):
    mse_zero, mse_const = np.trace(p.Omega_Y @ p.Sigma_z), np.trace(p.Omega_Y @ p.C_z)
    print(
        "6. matrix saddle point, the preset's teacher with Omega_X = Omega_Y = I/K, "
        "Sigma_z = E z z^T"
    )
    print(
        f"   eigenvalues of Sigma_z {np.round(p.s, 4)}; thresholds b_k = lam K / s_k "
        f"{np.round(p.b_k, 3)}; prior Tr(Phi)/P {np.trace(p.Q_prior @ p.Sigma_z):.4f}, "
        f"lambda_max(Phi)/P {top_general(p.Q_prior @ p.Sigma_z):.4f}"
    )
    print(
        f"   train mse of the zero predictor {mse_zero:.4f}, of the per-output training mean "
        f"{mse_const:.4f}"
    )
    assert np.allclose(p.s, [0.4779, 0.0548, 0.0173], atol=5e-5)
    assert np.allclose([mse_zero, mse_const], [0.18333, 0.04583], atol=1e-5)


def code_scaling_row(p: Preset, N: int) -> dict:
    """The saddle point of eq:saddle-Q at the preset's beta and width N."""
    D = round(round(PRESET_NU * N) / PRESET_ALPHA)
    Q = solve_saddle(N, D, p.beta, *p.data, p.Q_prior)
    dQ = (
        p.Omega_X
        @ (p.beta**2 / D * p.Sigma_z @ p.Omega_Y @ p.Sigma_z - p.beta / N * p.Sigma_z)
        @ p.Omega_X
        / p.lam**3
    )  # eq:code-Q
    tau = p.lam * D / p.beta
    return {
        "N": N,
        "beta_c": p.b_k[0] * np.sqrt(D),
        "shift": top(Q) / top(p.Q_prior) - 1,
        "shift_leading": top(p.Q_prior + dQ) / top(p.Q_prior) - 1,
        "shrinkage": top_general(shrinkage(Q, tau, p.Sigma_z)),
        "mse": mse_formula(Q, tau, p.lam, N, p.Sigma_z, p.Omega_Y)[1],
    }


def check_code_scaling(p: Preset):
    print(
        "   the code's scaling (beta = 10, lam = 1): N, beta_c, lambda_max(Q)/lambda_max(Q_prior)"
        " - 1 (saddle; eq:code-Q), largest shrinkage, mse of a posterior sample"
    )
    rows = [code_scaling_row(p, N) for N in PRESET_NS]
    for r in rows:
        print(
            f"     N={r['N']:>5}: beta_c {r['beta_c']:6.1f}   shift {r['shift']:+.5f}; "
            f"{r['shift_leading']:+.5f}   shrinkage {r['shrinkage']:.4f}   mse {r['mse']:.4f}"
        )
        # eq:code-Q is first order in 1/N: the neglected term is O(1/N) of the shift itself
        # (measured: 4.9 / N at every width).
        assert abs(r["shift"] / r["shift_leading"] - 1) < 8.0 / r["N"]
        assert r["beta_c"] > p.beta and r["shrinkage"] < 0.03
    assert rows[-1]["shift"] < rows[0]["shift"] / 10  # the shift decays as 1/N


def check_marginal(p: Preset, N=10**6):
    """beta = b sqrt(D), b = 0.6 b_1: eq:marginal-Q."""
    b = 0.6 * p.b_k[0]
    pred = np.linalg.inv(
        p.lam * np.linalg.inv(p.Omega_X) - b**2 / p.lam * p.Sigma_z @ p.Omega_Y @ p.Sigma_z
    )
    Q = solve_saddle(N, N, b * np.sqrt(N), *p.data, pred)
    err = np.abs(Q - pred).max() / np.abs(pred).max()
    print(f"   beta = 0.6 b_1 sqrt(D), N = D = {N:g}: max |Q - eq:marginal-Q| / max = {err:.1e}")
    assert err < 5e-3


def check_condensed(p: Preset, N=10**6):
    """beta = b sqrt(D) above every threshold: eq:condensed."""
    b = 1.5 * p.b_k[-1]
    pred = geometric_mean(p.Omega_X, p.Omega_Y) - p.lam / b * np.linalg.inv(p.Sigma_z)
    Q = solve_saddle(N, N, b * np.sqrt(N), *p.data, np.sqrt(N) * pred)
    err = np.abs(Q / np.sqrt(N) - pred).max() / np.abs(pred).max()
    print(
        f"   beta = 1.5 b_3 sqrt(D), N = D = {N:g}: max |Q/sqrt(D) - eq:condensed| / max = "
        f"{err:.1e}"
    )
    assert err < 5e-3


def check_partial_condensation(p: Preset, N=10**6, b=20.0):
    """b_1 < b < b_2: only the top direction of Sigma_z condenses (eq:thresholds)."""
    assert p.b_k[0] < b < p.b_k[1]
    pred_q, pred_A = 1 / p.K - p.lam / (b * p.s[0]), 1 - p.b_k[0] / b
    V = np.linalg.eigh(p.Sigma_z)[1]
    start = p.Q_prior + np.sqrt(N) * pred_q * np.outer(V[:, -1], V[:, -1])
    Q = solve_saddle(N, N, b * np.sqrt(N), *p.data, start)
    eig_q = np.linalg.eigvalsh(Q)[::-1]
    top_A = top_general(shrinkage(Q, p.lam * np.sqrt(N) / b, p.Sigma_z))
    print(
        f"   beta = {b:g} sqrt(D) (b_1 < b < b_2), N = D = {N:g}: top eigenvalue of Q/sqrt(D) "
        f"{eig_q[0] / np.sqrt(N):.4f} (eq:thresholds {pred_q:.4f}), top shrinkage {top_A:.4f} "
        f"({pred_A:.4f}), other eigenvalues of Q {np.round(eig_q[1:], 3)}"
    )
    assert abs(pred_q - 0.2287) < 1e-4 and abs(pred_A - 0.6861) < 1e-4
    assert abs(eig_q[0] / np.sqrt(N) - pred_q) < 2e-3 and abs(top_A - pred_A) < 2e-3
    assert eig_q[1] < 10 * top(p.Q_prior)  # the others stay O(1)


def check_interpolation(p: Preset, N=10**6, bt=2.0):
    """beta = bt D: eq:interp with its O(1) terms, at D / N = 1 and 2."""
    Om_bar = geometric_mean(p.Omega_X, p.Omega_Y)
    for gamma in (1.0, 2.0):
        D = int(gamma * N)
        Q = solve_saddle(N, D, bt * D, *p.data, np.sqrt(D) * Om_bar)
        order_one = -p.lam / bt * np.linalg.inv(p.Sigma_z) - (gamma - 1) * p.Omega_X / (2 * p.lam)
        err_leading = np.abs(Q / np.sqrt(D) - Om_bar).max() / np.abs(Om_bar).max()
        err = np.abs(Q - np.sqrt(D) * Om_bar - order_one).max()
        print(
            f"   beta = {bt:g} D, N = {N:g}, D/N = {gamma:g}: max |Q/sqrt(D) - Om_bar| / max |Om_bar| = "
            f"{err_leading:.1e}; max |Q - (sqrt(D) Om_bar - tau Sigma_z^-1 - (gamma-1) Omega_X / "
            f"(2 lam))| = {err:.1e} (the O(1) terms are up to {np.abs(order_one).max():.1f})"
        )
        assert err < 0.05  # below the (gamma - 1) Omega_X / (2 lam) = 1/6 term at D/N = 2


def check_readout_scale(p: Preset, N=1024):
    """Section 6.6: readout scale sqrt(D) at the code's loss and beta; N drops out."""
    tau_c = p.lam / p.beta
    Qs = [solve_saddle(n, n, p.beta, *p.data, p.Q_prior, c2=float(n)) for n in (N, 16 * N)]
    assert np.abs(Qs[0] - Qs[1]).max() < 1e-6  # nothing depends on N
    A = shrinkage(Qs[0], tau_c, p.Sigma_z)
    print(
        f"   readout scale sqrt(D), beta = {p.beta:g}, lam = {p.lam:g}, D = N: eigenvalues of "
        f"Q / Q_prior {np.round(np.linalg.eigvalsh(Qs[0]) * p.lam * p.K, 3)}, of the shrinkage "
        f"{np.round(np.sort(np.linalg.eigvals(A).real), 3)}, train mse of the posterior mean "
        f"{mse_formula(Qs[0], tau_c, p.lam, N, p.Sigma_z, p.Omega_Y)[0]:.4f}"
    )
    assert 0.5 < top_general(A) < 0.6


def main():
    rng = np.random.default_rng(SEED)
    check_readout_integral(rng)
    check_latent_reduction(rng)
    check_q_density(rng)
    check_Q_density_2x2(rng)
    check_mse_formula(rng)
    check_regimes()
    p = preset()
    check_preset_constants(p)
    check_code_scaling(p)
    check_marginal(p)
    check_condensed(p)
    check_partial_condensation(p)
    check_interpolation(p)
    check_readout_scale(p)
    print("all checks passed")


if __name__ == "__main__":
    main()
