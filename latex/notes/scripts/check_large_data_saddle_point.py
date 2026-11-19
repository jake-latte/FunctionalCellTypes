"""Checks for latex/notes/large_data_saddle_point.tex (iid prior, L = 1, linear teacher).

Model: h = U x / sqrt(D), f = V^T phi(h) / N, posterior
    p(U, V) ~ exp{ -beta N / (2 P D) |F - Y|^2 - lam / 2 (|U|^2 + |V|^2) },
data X = Z W_X^T, Y = Z W_Y^T with Z (P, K). kappa = beta / (P D), tau = lam D / beta.

1. Readout integral (the lemma of Section 2.1): the Gaussian integral over V done in weight
   space equals  -D/2 log det(I + kappa Phi / lam) - N/2 Tr Y^T (Phi / lam + 1 / kappa)^{-1} Y
   (plus the prior's normalisation), with P > N so that Phi is singular.
2. Latent reduction (Section 5): for phi = id that P x P expression equals the K x K one,
       -D/2 log det(I + Q Sigma_z / tau) - lam N D / 2 Tr[Omega_Y (Q + tau Sigma_z^{-1})^{-1}],
   Q = u^T u / N, u = U W_X / sqrt(D).
3. Density of Q (K = 1): <q> over the full weight posterior, by reweighting prior draws of U,
   against quadrature of the exact one-dimensional density of q.
4. Regimes (K = 1): <q> from the exact density against the saddle-point predictions at
   beta = O(1), beta = b sqrt(D) (below and above b_c) and beta = bt D, as N grows.
5. Matrix saddle point (K = 3, the preset's teacher in the limit Omega = I / K): the minimiser
   of S(Q) satisfies the stationarity equation, and the regime formulae; prints the numbers
   the note quotes for the preset.

Run from the git root:  uv run python latex/notes/scripts/check_large_data_saddle_point.py
"""
import numpy as np
from scipy import optimize

SEED = 3
LAM = 1.3            # weight_lambda in checks 1-4 (not 1, so that its powers are tested)
PRESET_BETA, PRESET_LAM = 10.0, 1.0
PRESET_WIDTHS = (1.0, 0.7, 0.4)     # latent k is uniform on [0, a_k]
PRESET_NS = (64, 128, 256, 512, 1024)
PRESET_NU, PRESET_ALPHA = 2.0, 2.0


# --- 1. readout integral ---------------------------------------------------------------------
def readout_logint_weight_space(F, Y, kappa, lam):
    """log of int dV exp(-lam/2 |V|^2 - N kappa / 2 |F V / N - Y|^2), V (N, D), done directly."""
    P, N = F.shape
    A = lam * np.eye(N) + kappa / N * F.T @ F          # precision of each column of V
    B = kappa * F.T @ Y                                # (N, D) linear terms
    quad = 0.5 * np.sum(B * np.linalg.solve(A, B)) - 0.5 * N * kappa * np.sum(Y**2)
    D = Y.shape[1]
    return D * (0.5 * N * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(A)[1]) + quad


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
    print(f"1. readout integral, P={P} > N={N}: weight space {a:.12f}, kernel form {b:.12f}, "
          f"|diff| {abs(a - b):.1e}")
    assert abs(a - b) < 1e-9


# --- 2. latent reduction ---------------------------------------------------------------------
def teacher(rng, P, D, widths):
    K = len(widths)
    Z = rng.uniform(size=(P, K)) * np.asarray(widths)
    W_X, W_Y = rng.normal(size=(D, K)) / np.sqrt(K), rng.normal(size=(D, K)) / np.sqrt(K)
    return Z, W_X, W_Y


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
    M = np.linalg.inv(Phi / lam + np.eye(P) / kappa)
    return -0.5 * D * logdet - 0.5 * N * np.einsum("pa,...pq,qa->...", Y, M, Y)


def exponent_latent(Q, Sigma_z, Omega_Y, N, D, beta, lam):
    """The same exponent from the K x K matrix Q (..., K, K)."""
    K = Sigma_z.shape[0]
    tau = lam * D / beta
    logdet = np.linalg.slogdet(np.eye(K) + Q @ Sigma_z / tau)[1]
    R = np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
    return -0.5 * D * logdet - 0.5 * lam * N * D * np.einsum("kl,...lk->...", Omega_Y, R)


def latent_moments(Z, W_X, W_Y):
    D = W_X.shape[0]
    return Z.T @ Z / Z.shape[0], W_X.T @ W_X / D, W_Y.T @ W_Y / D


def check_latent_reduction(rng):
    P, N, D, beta = 11, 6, 7, 4.0
    Z, W_X, W_Y = teacher(rng, P, D, PRESET_WIDTHS)
    Sigma_z, _, Omega_Y = latent_moments(Z, W_X, W_Y)
    U = rng.normal(size=(N, D))
    u = U @ W_X / np.sqrt(D)
    a = exponent_kernel(U, Z, W_X, W_Y, beta, LAM)
    b = exponent_latent(u.T @ u / N, Sigma_z, Omega_Y, N, D, beta, LAM)
    print(f"2. latent reduction, K=3, P={P}, N={N}, D={D}: P x P form {a:.12f}, K x K form "
          f"{b:.12f}, |diff| {abs(a - b):.1e}")
    assert abs(a - b) < 1e-9


# --- 3, 4. the exact density of q for K = 1 ---------------------------------------------------
def log_density_q(q, N, D, beta, lam, s, om_x, om_y):
    """log p(q) + const for K = 1: Wishart (Gamma) density of q = sum u_i^2 / N under the prior
    u_i ~ N(0, om_x / lam), times the exponent of `exponent_latent`."""
    tau = lam * D / beta
    return (0.5 * (N - 2) * np.log(q) - 0.5 * N * lam * q / om_x
            - 0.5 * D * np.log1p(q * s / tau) - 0.5 * lam * N * D * om_y / (q + tau / s))


def exact_mean_q(N, D, beta, lam, s, om_x, om_y, n_grid=40001, n_sd=30.0):
    """<q> under `log_density_q`, by quadrature in t = log q about the mode."""
    args = (N, D, beta, lam, s, om_x, om_y)
    neg = lambda t: -(log_density_q(np.exp(t), *args) + t)       # dq = q dt
    t0 = optimize.minimize_scalar(neg, bounds=(-20.0, 20.0), method="bounded",
                                  options={"xatol": 1e-12}).x
    eps = 1e-4
    width = n_sd / np.sqrt((neg(t0 + eps) - 2 * neg(t0) + neg(t0 - eps)) / eps**2)
    t = np.linspace(t0 - width, t0 + width, n_grid)
    w = np.exp(-(neg(t) - neg(t0)))
    return np.sum(w * np.exp(t)) / np.sum(w)


def saddle_q(N, D, beta, lam, s, om_x, om_y):
    """The minimiser of S(q) (the action without the O(1/N) Jacobian correction)."""
    tau = lam * D / beta

    def S(t):
        q = np.exp(t)
        return (0.5 * lam * q / om_x - 0.5 * t + 0.5 * D / N * np.log1p(q * s / tau)
                + 0.5 * lam * D * om_y / (q + tau / s))

    def dS(q):
        return (0.5 * lam / om_x - 0.5 / q + 0.5 * D / N / (q + tau / s)
                - 0.5 * lam * D * om_y / (q + tau / s)**2)
    q = np.exp(optimize.minimize_scalar(S, bounds=(-20.0, 20.0), method="bounded").x)
    return optimize.brentq(dS, 0.9 * q, 1.1 * q, xtol=1e-15, rtol=1e-15)


def check_q_density(rng):
    P, N, D, beta, n_draws = 9, 6, 5, 12.0, 200_000
    Z, W_X, W_Y = teacher(rng, P, D, (1.0,))
    Sigma_z, Omega_X, Omega_Y = latent_moments(Z, W_X, W_Y)
    s, om_x, om_y = Sigma_z[0, 0], Omega_X[0, 0], Omega_Y[0, 0]
    mc_q, mc_logw = [], []
    for _ in range(20):                                    # prior draws of the full U
        U = rng.normal(size=(n_draws // 20, N, D)) / np.sqrt(LAM)
        u = U @ W_X[:, 0] / np.sqrt(D)
        mc_q.append(np.mean(u**2, axis=-1))
        mc_logw.append(exponent_kernel(U, Z, W_X, W_Y, beta, LAM))
    q, logw = np.concatenate(mc_q), np.concatenate(mc_logw)
    w = np.exp(logw - logw.max())
    mean = np.sum(w * q) / np.sum(w)
    se = np.sqrt(np.sum((w * (q - mean))**2)) / np.sum(w)
    exact = exact_mean_q(N, D, beta, LAM, s, om_x, om_y)
    prior = om_x / LAM
    print(f"3. density of q, K=1, P={P}, N={N}, D={D}, beta={beta:g}: weight-space <q> "
          f"{mean:.5f} +- {se:.5f}, quadrature {exact:.5f} (prior mean {prior:.5f}), "
          f"|diff|/SE {abs(mean - exact) / se:.2f}")
    assert abs(mean - exact) < 4 * se
    assert abs(exact - prior) > 20 * se                    # the check is not vacuous


def check_regimes():
    lam, s, om_x, om_y, gamma = LAM, 0.6, 0.5, 0.8, 1.0     # gamma = D / N
    b_c = lam / (s * np.sqrt(om_x * om_y))
    G = np.sqrt(om_x * om_y)
    Ns = (10**2, 10**3, 10**4, 10**5, 10**6)
    print(f"4. regimes, K=1, lam={lam}, s={s}, omega_x={om_x}, omega_y={om_y}, D=N: "
          f"b_c = {b_c:.4f}, G = {G:.4f}")
    beta = 3.0
    pred = om_x**2 / lam**3 * (beta**2 * s**2 * om_y / gamma - beta * s)
    print(f"   (i) beta = {beta:g}: N (<q> - omega_x/lam) -> {pred:.5f}")
    last = {}
    for N in Ns:
        D = int(gamma * N)
        args = (N, D, beta, lam, s, om_x, om_y)
        last["i"] = N * (exact_mean_q(*args) - om_x / lam)
        print(f"       N={N:>7}: exact {last['i']:.5f}   saddle {N * (saddle_q(*args) - om_x / lam):.5f}")
    assert abs(last["i"] - pred) < 0.01 * abs(pred)

    b = 0.6 * b_c
    pred = 1 / (lam / om_x - b**2 * s**2 * om_y / lam)
    print(f"   (ii) beta = b sqrt(D), b = 0.6 b_c: <q> -> {pred:.5f}  (prior {om_x / lam:.5f})")
    for N in Ns:
        D = int(gamma * N)
        args = (N, D, b * np.sqrt(D), lam, s, om_x, om_y)
        last["ii"] = exact_mean_q(*args)
        shrink = 1 - (lam * np.sqrt(D) / b / s) / (last["ii"] + lam * np.sqrt(D) / b / s)
        print(f"       N={N:>7}: exact {last['ii']:.5f}   saddle {saddle_q(*args):.5f}   "
              f"output shrinkage q/(q+tau/s) {shrink:.4f}")
    assert abs(last["ii"] - pred) < 0.01 * pred

    b = 2.5 * b_c
    pred = G - lam / (b * s)
    print(f"   (iii) beta = b sqrt(D), b = 2.5 b_c: <q>/sqrt(D) -> {pred:.5f}, "
          f"shrinkage -> {1 - b_c / b:.4f}")
    for N in Ns:
        D = int(gamma * N)
        args = (N, D, b * np.sqrt(D), lam, s, om_x, om_y)
        q = exact_mean_q(*args)
        last["iii"] = q / np.sqrt(D)
        tau_s = lam * np.sqrt(D) / b / s
        print(f"       N={N:>7}: exact {last['iii']:.5f}   saddle {saddle_q(*args) / np.sqrt(D):.5f}   "
              f"output shrinkage {q / (q + tau_s):.4f}")
    assert abs(last["iii"] - pred) < 0.01 * pred

    bt = 2.0
    print(f"   (iv) beta = bt D, bt = {bt:g}: <q>/sqrt(D) -> {G:.5f}, shrinkage -> 1")
    for N in Ns:
        D = int(gamma * N)
        args = (N, D, bt * D, lam, s, om_x, om_y)
        q = exact_mean_q(*args)
        last["iv"] = q / np.sqrt(D)
        print(f"       N={N:>7}: exact {last['iv']:.5f}   saddle {saddle_q(*args) / np.sqrt(D):.5f}   "
              f"output shrinkage {q / (q + lam / bt / s):.4f}")
    assert abs(last["iv"] - G) < 0.01 * G


# --- 5. matrix saddle point ------------------------------------------------------------------
def sym_sqrt(A):
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(w)) @ V.T


def geometric_mean(A, B):
    """A # B = A^{1/2} (A^{-1/2} B A^{-1/2})^{1/2} A^{1/2}: the solution G of G A^{-1} G = B."""
    Ah = sym_sqrt(A)
    Ahi = np.linalg.inv(Ah)
    return Ah @ sym_sqrt(Ahi @ B @ Ahi) @ Ah


def action(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2=1.0):
    """S(Q) of the note, without the constant -K/2 - log det(lam Omega_X^{-1}) / 2. `c2` is the
    square of a readout scale c, f = c V^T phi / N (1 in the code; D in Section 6.6)."""
    K = Q.shape[0]
    tau = lam * D / beta / c2
    R = np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
    return (0.5 * lam * np.trace(np.linalg.solve(Omega_X, Q)) - 0.5 * np.linalg.slogdet(Q)[1]
            + 0.5 * D / N * np.linalg.slogdet(np.eye(K) + Q @ Sigma_z / tau)[1]
            + 0.5 * lam * D / c2 * np.trace(Omega_Y @ R))


def stationarity_residual(Q, N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2=1.0):
    """Q^{-1} - [lam Omega_X^{-1} - (lam D / c2) R Omega_Y R + (D/N) R], relative to
    lam Omega_X^{-1}, with R = (Q + (tau / c2) Sigma_z^{-1})^{-1}."""
    tau = lam * D / beta / c2
    R = np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
    rhs = lam * np.linalg.inv(Omega_X) - lam * D / c2 * R @ Omega_Y @ R + D / N * R
    return np.abs(np.linalg.inv(Q) - rhs).max() / np.abs(lam * np.linalg.inv(Omega_X)).max()


def solve_saddle(N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, Q0, c2=1.0):
    """Minimise S over Q = exp(A), A symmetric (so Q stays positive definite at any scale)."""
    K = Sigma_z.shape[0]
    iu = np.triu_indices(K)

    def to_Q(theta):
        A = np.zeros((K, K))
        A[iu] = theta
        A = A + A.T - np.diag(np.diag(A))
        w, V = np.linalg.eigh(A)
        return (V * np.exp(w)) @ V.T

    w, V = np.linalg.eigh(Q0)
    theta0 = ((V * np.log(w)) @ V.T)[iu]
    f = lambda th: action(to_Q(th), N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, c2)
    res = optimize.minimize(f, theta0, method="Nelder-Mead",
                            options={"xatol": 1e-11, "fatol": 1e-15, "maxiter": 40000,
                                     "maxfev": 40000, "adaptive": True})
    return to_Q(res.x)


def preset_moments():
    a = np.asarray(PRESET_WIDTHS)
    K = len(a)
    Sigma_z = np.outer(a, a) / 4 + np.diag(a**2) / 12        # E z z^T, z_k uniform on [0, a_k]
    C_z = np.diag(a**2) / 12                                 # Cov z
    return Sigma_z, C_z, np.eye(K) / K, np.eye(K) / K


def check_matrix_saddle():
    Sigma_z, C_z, Omega_X, Omega_Y = preset_moments()
    lam, beta, K = PRESET_LAM, PRESET_BETA, Sigma_z.shape[0]
    s = np.linalg.eigvalsh(Sigma_z)[::-1]
    b_k = lam * K / s
    G = geometric_mean(Omega_X, Omega_Y)
    Q_prior = Omega_X / lam
    mse_zero, mse_const = np.trace(Omega_Y @ Sigma_z), np.trace(Omega_Y @ C_z)
    print("5. matrix saddle point, the preset's teacher with Omega_X = Omega_Y = I/K, Sigma_z = E z z^T")
    print(f"   eigenvalues of Sigma_z: {np.array2string(s, precision=4)};  thresholds "
          f"b_k = lam K / s_k: {np.array2string(b_k, precision=3)}")
    print(f"   train mse of the zero predictor Tr(Omega_Y Sigma_z) = {mse_zero:.4f}, of the "
          f"per-output training mean Tr(Omega_Y Cov z) = {mse_const:.4f}")
    print("   the code's scaling (beta = 10, lam = 1): N, beta_c = b_1 sqrt(D), max residual of "
          "the stationarity equation, lambda_max(Q)/lambda_max(Q_prior) - 1 (saddle; "
          "leading-order formula), largest output shrinkage, mse of a posterior sample")
    for N in PRESET_NS:
        P = round(PRESET_NU * N)
        D = round(P / PRESET_ALPHA)
        args = (N, D, beta, lam, Sigma_z, Omega_X, Omega_Y)
        Q = solve_saddle(*args, Q_prior)
        res = stationarity_residual(Q, *args)
        dQ = Omega_X @ (beta**2 / D * Sigma_z @ Omega_Y @ Sigma_z - beta / N * Sigma_z) @ Omega_X / lam**3
        top = lambda A: np.linalg.eigvalsh(A)[-1]
        tau = lam * D / beta
        shrink = Q @ np.linalg.inv(Q + tau * np.linalg.inv(Sigma_z))
        resid = np.eye(K) - shrink
        mse_mean = np.trace(Omega_Y @ resid.T @ Sigma_z @ resid)
        mse_sample = mse_mean + tau / (lam * N) * np.trace(shrink)
        print(f"     N={N:>5}: beta_c {b_k[0] * np.sqrt(D):7.1f}   residual {res:.1e}   "
              f"shift {top(Q) / top(Q_prior) - 1:+.4f}; {top(Q_prior + dQ) / top(Q_prior) - 1:+.4f}   "
              f"shrinkage {np.abs(np.linalg.eigvals(shrink)).max():.4f}   mse {mse_sample:.4f}")
        assert res < 1e-6

    N = D = 10**6
    for label, b in (("0.6 b_1", 0.6 * b_k[0]), ("1.5 b_3", 1.5 * b_k[2])):
        args = (N, D, b * np.sqrt(D), lam, Sigma_z, Omega_X, Omega_Y)
        if b < b_k[0]:
            pred = np.linalg.inv(lam * np.linalg.inv(Omega_X) - b**2 / lam * Sigma_z @ Omega_Y @ Sigma_z)
            Q = solve_saddle(*args, pred)
            err = np.abs(Q - pred).max() / np.abs(pred).max()
            print(f"   beta = b sqrt(D), b = {label}, N = D = 1e6: residual "
                  f"{stationarity_residual(Q, *args):.1e}, max |Q - Q_(ii)| / max |Q_(ii)| = {err:.1e}")
        else:
            pred = G - lam / b * np.linalg.inv(Sigma_z)
            Q = solve_saddle(*args, np.sqrt(D) * pred)
            err = np.abs(Q / np.sqrt(D) - pred).max() / np.abs(pred).max()
            print(f"   beta = b sqrt(D), b = {label}, N = D = 1e6: residual "
                  f"{stationarity_residual(Q, *args):.1e}, max |Q/sqrt(D) - (G - tau~ Sigma_z^-1)| "
                  f"/ max = {err:.1e}")
        assert stationarity_residual(Q, *args) < 1e-6 and err < 0.02
    args = (N, D, 2.0 * D, lam, Sigma_z, Omega_X, Omega_Y)
    Q = solve_saddle(*args, np.sqrt(D) * G)
    err0 = np.abs(Q / np.sqrt(D) - G).max() / np.abs(G).max()
    pred = G - lam / 2.0 * np.linalg.inv(Sigma_z) / np.sqrt(D)       # tau = lam / 2
    err1 = np.abs(Q / np.sqrt(D) - pred).max() / np.abs(G).max()
    print(f"   beta = 2 D, N = D = 1e6: residual {stationarity_residual(Q, *args):.1e}, "
          f"max |Q/sqrt(D) - G| / max |G| = {err0:.1e}; with the O(1) term, "
          f"|Q - (sqrt(D) G - tau Sigma_z^-1)| / (sqrt(D) max |G|) = {err1:.1e}")
    assert stationarity_residual(Q, *args) < 1e-6 and err1 < 0.01

    # Section 6.6: readout scale c = sqrt(D) at the code's loss and beta; N drops out (gamma = 1).
    N = D = 1024
    args = (N, D, beta, lam, Sigma_z, Omega_X, Omega_Y, Q_prior, float(D))
    Q = solve_saddle(*args)
    res = stationarity_residual(Q, *args[:-2], c2=float(D))
    shrink = Q @ np.linalg.inv(Q + lam / beta * np.linalg.inv(Sigma_z))
    resid = np.eye(K) - shrink
    print(f"   readout scale sqrt(D), beta = {beta:g}, lam = {lam:g}, D = N: residual {res:.1e}, "
          f"eigenvalues of Q / Q_prior {np.array2string(np.linalg.eigvalsh(Q) * lam * K, precision=3)}, "
          f"of the shrinkage {np.array2string(np.sort(np.linalg.eigvals(shrink).real), precision=3)}, "
          f"train mse of the posterior mean {np.trace(Omega_Y @ resid.T @ Sigma_z @ resid):.4f}")
    assert res < 1e-6


def main():
    rng = np.random.default_rng(SEED)
    check_readout_integral(rng)
    check_latent_reduction(rng)
    check_q_density(rng)
    check_regimes()
    check_matrix_saddle()
    print("all checks passed")


if __name__ == "__main__":
    main()
