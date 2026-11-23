"""Numerical checks quoted in latex/notes/linear_meanfield_iteration.tex.

Each `check_*` function evaluates displayed equations of the note on a random problem and compares
them with the functions of fct/linear_meanfield.py, or with an independent reference (quadrature,
autograd, scipy root-finding, a numpy re-implementation of the iteration written from the note's
text alone). It returns rows (name, error, tolerance); `main` prints them and exits non-zero if
any error exceeds its tolerance.

Run from the git root:  uv run python latex/notes/scripts/check_linear_meanfield_iteration.py
"""

import sys
import warnings

import numpy as np
import scipy.integrate
import scipy.optimize
import torch

import fct.meanfield
from fct import linear_meanfield as lin

F64 = torch.float64
Row = tuple[str, float, float]
SETTINGS = lin.IterationSettings(tol=1e-13, eta=1.0, eta_min=1e-6, max_sweeps=20000)
ESTIMATE_BAND = np.log(3.0)  # the error estimate is within a factor 3 of the error


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return (torch.linalg.matrix_norm(a - b) / torch.linalg.matrix_norm(b)).item()


def solve_quietly(prob, settings=SETTINGS, reference=None, on_sweep=None):
    """solve_linear without PriorToWorkingPrecisionWarning (several checks run at tiny learned
    parts); every other warning still shows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        return lin.solve_linear(prob, settings, on_sweep, reference)


def make_problem(
    P=7, D_in=4, D_out=3, L=3, s0=1.5, g=1.3, alpha=0.4, c=0.5, lam=0.2, ysc=0.3, seed=1
) -> lin.LinearProblem:
    gen = torch.Generator().manual_seed(seed)
    X = torch.randn(P, D_in, generator=gen, dtype=F64)
    Y = ysc * torch.randn(P, D_out, generator=gen, dtype=F64)
    return lin.LinearProblem(X @ X.T / D_in, Y, L, s0, g, alpha, lam, c, gamma=0.0)


def action(prob: lin.LinearProblem, Phi: torch.Tensor, Phi_hat: torch.Tensor) -> torch.Tensor:
    """The Gaussian action: -1/2 sum Tr Phi Phi_hat + c Tr Y^T (alpha + Phi_L)^-1 Y
    + 1/2 sum ln det(I + T Sigma) (eq. action-gauss)."""
    eye = prob.eye
    out = prob.learning_prefactor * torch.trace(
        prob.Y.T @ torch.linalg.solve(prob.alpha * eye + Phi[-1], prob.Y)
    )
    for l in range(prob.L):
        Sigma = prob.prior_scale * prob.Phi0 if l == 0 else prob.s * Phi[l - 1]
        T = Phi_hat[l] + prob.rate_tilt * eye
        out = out - 0.5 * torch.trace(Phi[l] @ Phi_hat[l]) + 0.5 * torch.logdet(eye + T @ Sigma)
    return out


# ----------------------------------------------------------------------------- single site
def check_single_site() -> list[Row]:
    """Lemma 1: Z and <hh^T> against 2D quadrature (indefinite T), the singular-Sigma closed
    form, and the margin of a non-normalisable site."""
    Sigma = torch.tensor([[1.0, 0.4], [0.4, 0.8]], dtype=F64)
    T = torch.tensor([[0.5, -0.9], [-0.9, 0.3]], dtype=F64)
    eye = torch.eye(2, dtype=F64)
    S = lin._psd_sqrt(Sigma)
    assert torch.linalg.eigvalsh(eye + S @ T @ S).min() > 0
    Sg, Tn, Si = np.linalg.inv(Sigma.numpy()), T.numpy(), Sigma.numpy()
    norm = 1 / np.sqrt((2 * np.pi) ** 2 * np.linalg.det(Si))

    def density(x, y):
        h = np.array([x, y])
        return norm * np.exp(-0.5 * h @ Sg @ h - 0.5 * h @ Tn @ h)

    lim = 14

    def integral(weight):
        return scipy.integrate.dblquad(
            lambda y, x: weight(x, y) * density(x, y), -lim, lim, -lim, lim, epsabs=1e-12
        )[0]

    Z = integral(lambda x, y: 1.0)
    Z_exact = np.linalg.det(np.eye(2) + Tn @ Si) ** -0.5
    cov = np.array(
        [
            [integral(lambda x, y, i=i, j=j: (x, y)[i] * (x, y)[j]) / Z for j in range(2)]
            for i in range(2)
        ]
    )
    kernel = lin.site_kernel(Sigma, T)
    rows = [
        ("Z = det(I+T Sigma)^-1/2 against 2D quadrature", abs(Z - Z_exact) / Z_exact, 1e-8),
        ("<hh^T> = S(I+STS)^-1 S against quadrature", rel(torch.tensor(cov), kernel), 1e-7),
        (
            "S(I+STS)^-1 S = Sigma(I+T Sigma)^-1",
            rel(kernel, Sigma @ torch.linalg.inv(eye + T @ Sigma)),
            1e-13,
        ),
    ]
    v = torch.tensor([0.6, 0.8], dtype=F64)
    closed = 2.0 / (1 + 2.0 * (v @ T @ v).item()) * torch.outer(v, v)
    rows.append(
        (
            "singular Sigma = 2 v v^T: <hh^T> = w/(1+w v^T T v) v v^T",
            rel(lin.site_kernel(2.0 * torch.outer(v, v), T), closed),
            1e-13,
        )
    )
    Tbad = torch.tensor([[-3.0, 0], [0, 0.1]], dtype=F64)
    try:
        lin.site_kernel(Sigma, Tbad)
        rows.append(("non-normalisable T raises", 1.0, 0.0))
    except lin.NotNormalisable as err:
        margin = torch.linalg.eigvalsh(eye + S @ Tbad @ S)[0].item()
        rows.append(
            (
                "margin = lambda_min(I+STS) of a non-normalisable site",
                abs(err.margin - margin),
                1e-13,
            )
        )
    return rows


# ----------------------------------------------------------------------------- (a), (b), (c)
def check_abc() -> list[Row]:
    """(a), (b), (c) against explicit-inverse forms, and the gradients of the action."""
    prob = make_problem(D_in=7, L=3)  # full-rank Phi0: Sigma^-1 exists
    gen = torch.Generator().manual_seed(3)
    Phi_hat = 0.1 * torch.randn(3, 7, 7, generator=gen, dtype=F64)
    Phi_hat = 0.5 * (Phi_hat + Phi_hat.mT)
    Phi = lin.kernels(prob, Phi_hat)
    eye = prob.eye
    a_err = max(
        rel(
            Phi[l],
            torch.linalg.inv(
                torch.linalg.inv(lin.prior_cov(prob, l, Phi)) + Phi_hat[l] + prob.rate_tilt * eye
            ),
        )
        for l in range(3)
    )
    G = lin.tilts(prob, Phi)
    A = torch.linalg.inv(prob.alpha * eye + Phi[-1])
    b_err = 0.0
    for l in range(2):
        T = G[l + 1] + prob.rate_tilt * eye
        Sig = prob.s * Phi[l]
        Phi_a = Sig @ torch.linalg.inv(eye + T @ Sig)  # (a) at the tilt T
        direct = prob.s * (
            torch.linalg.inv(Sig) - torch.linalg.inv(Sig) @ Phi_a @ torch.linalg.inv(Sig)
        )
        woodbury = prob.s * T @ torch.linalg.inv(eye + Sig @ T)
        b_err = max(b_err, rel(G[l], woodbury), rel(G[l], direct))
    Phi_g, Ph_g = Phi.clone().requires_grad_(), Phi_hat.clone().requires_grad_()
    gP = torch.autograd.grad(action(prob, Phi_g, Ph_g), Phi_g)[0]
    gP = 0.5 * (gP + gP.mT)
    sym = lambda M: 0.5 * (M + M.mT)
    inner_err = 0.0
    for l in range(2):  # layers 1 and 2 of L = 3: the middle layer too
        T_next = Phi_hat[l + 1] + prob.rate_tilt * eye
        inner = -0.5 * Phi_hat[l] + 0.5 * prob.s * torch.linalg.solve(
            eye + T_next @ (prob.s * Phi[l]), T_next
        )
        inner_err = max(inner_err, rel(gP[l], sym(inner)))
    last = -0.5 * Phi_hat[-1] - prob.learning_prefactor * A @ prob.Y @ prob.Y.T @ A
    return [
        ("(a) = (Sigma^-1 + T)^-1", a_err, 1e-10),
        (
            "(c) = -2c A Y Y^T A",
            rel(G[-1], -2 * prob.learning_prefactor * A @ prob.Y @ prob.Y.T @ A),
            1e-12,
        ),
        ("(b) = s T(I+Sigma T)^-1 = s(Sigma^-1 - Sigma^-1 Phi^a Sigma^-1)", b_err, 1e-9),
        (
            "dS/dPhi_l = -1/2 Phi_hat_l + 1/2 s (I+T Sigma)^-1 T (autograd, l = 1, 2 of 3)",
            inner_err,
            1e-10,
        ),
        ("dS/dPhi_L = -1/2 Phi_hat_L - c A Y Y^T A (autograd)", rel(gP[-1], sym(last)), 1e-10),
    ]


def check_stationarity(L: int, prob: lin.LinearProblem, pt: lin.Point) -> list[Row]:
    """The solver's point is stationary for the Gaussian action (autograd)."""
    Phi, Ph = pt.Phi.clone().requires_grad_(), pt.Phi_hat_new.clone().requires_grad_()
    gP, gH = torch.autograd.grad(action(prob, Phi, Ph), [Phi, Ph])
    sym = lambda M: 0.5 * (M + M.mT)
    nrm = lambda M: torch.linalg.matrix_norm(M).max().item()
    return [
        (f"dS/dPhi_hat = 0 at the returned point, L={L}", nrm(sym(gH)) / nrm(pt.Phi), 1e-10),
        (f"dS/dPhi = 0 at the returned point, L={L}", nrm(sym(gP)) / nrm(pt.Phi_hat_new), 1e-10),
    ]


def check_blocks(L: int, prob: lin.LinearProblem, pt: lin.Point) -> list[Row]:
    """Kernels live on range(Phi0), and the lifted tilts are the block forms (c_blocks),
    (b_blocks)."""
    nrm = lambda M: torch.linalg.matrix_norm(M).max().item()
    rows = []
    _, basis = lin.range_basis(prob.Phi0, prob.Y)
    r = basis.V_r.shape[1]
    V = torch.cat([basis.V_r, basis.V_n], 1)
    off_range = max(
        torch.linalg.matrix_norm(basis.V_n.T @ M @ V).item() for M in [prob.Phi0, *pt.Phi]
    )
    rows.append((f"kernels live on range(Phi0) (r={r}), L={L}", off_range / nrm(pt.Phi), 1e-12))
    G_full = lin.tilts(prob, pt.Phi)
    rows.append(
        (
            f"lift_tilts = full-space (c),(b), L={L}",
            max(rel(G_full[l], pt.Phi_hat_new[l]) for l in range(L)),
            1e-8,
        )
    )
    s, lam, eye = prob.s, prob.rate_tilt, prob.eye
    c = prob.learning_prefactor
    blocks = []
    for l in range(L - 1):
        Tb = V.T @ (pt.Phi_hat_new[l + 1] + lam * eye) @ V
        Trr, Trn, Tnn = Tb[:r, :r], Tb[:r, r:], Tb[r:, r:]
        Sr = s * basis.V_r.T @ pt.Phi[l] @ basis.V_r
        B = torch.linalg.inv(torch.eye(r, dtype=F64) + Trr @ Sr)
        Gb = V.T @ pt.Phi_hat_new[l] @ V
        for got, want in [
            (Gb[:r, :r], s * B @ Trr),
            (Gb[:r, r:], s * B @ Trn),
            (Gb[r:, r:], s * (Tnn - Trn.T @ Sr @ B @ Trn)),
        ]:
            blocks.append(
                torch.linalg.matrix_norm(got - want).item() / torch.linalg.matrix_norm(got).item()
            )
    if blocks:
        rows.append((f"block form (b_blocks): rr, rn, nn, L={L}", max(blocks), 1e-8))
    AY = V.T @ torch.linalg.inv(prob.alpha * eye + pt.Phi[-1]) @ prob.Y
    a_r, a_n = AY[:r], AY[r:]
    Gb = V.T @ pt.Phi_hat_new[-1] @ V
    c_err = max(
        torch.linalg.matrix_norm(Gb[sl_i, sl_j] + 2 * c * x @ y.T).item()
        / torch.linalg.matrix_norm(Gb[sl_i, sl_j]).item()
        for sl_i, sl_j, x, y in [
            (slice(0, r), slice(0, r), a_r, a_r),
            (slice(0, r), slice(r, None), a_r, a_n),
            (slice(r, None), slice(r, None), a_n, a_n),
        ]
    )
    rows.append((f"block form (c_blocks), L={L}", c_err, 1e-8))
    rows.append(
        (
            f"a_n = V_n^T Y / alpha, L={L}",
            torch.linalg.matrix_norm(a_n - basis.Y_n / prob.alpha).item()
            / torch.linalg.matrix_norm(a_n).item(),
            1e-12,
        )
    )
    return rows


# ----------------------------------------------------------------------------- the iteration
def np_site(Sig, T):
    """(a) in numpy; None where the density does not exist."""
    w, V = np.linalg.eigh(Sig)
    S = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    M = np.eye(len(Sig)) + S @ T @ S
    if np.linalg.eigvalsh(0.5 * (M + M.T)).min() <= 0:
        return None
    return S @ np.linalg.solve(M, S)


def np_evaluate(p, Ph):
    """Kernels (a) forward, tilts (c), (b) backward, residual (eq. resid); None if the kernels
    of the iterate do not exist."""
    I = np.eye(p["Phi0"].shape[0])
    Phi = []
    for l in range(p["L"]):
        Sig = p["s0"] * p["Phi0"] if l == 0 else p["s"] * Phi[-1]
        K = np_site(Sig, Ph[l] + p["lam"] * I)
        if K is None:
            return None
        Phi.append(K)
    A = np.linalg.inv(p["alpha"] * I + Phi[-1])
    G = [None] * p["L"]
    G[-1] = -2 * p["c"] * A @ p["Y"] @ p["Y"].T @ A
    for l in reversed(range(p["L"] - 1)):
        T = G[l + 1] + p["lam"] * I
        G[l] = p["s"] * np.linalg.solve(I + T @ (p["s"] * Phi[l]), T)
    resid = []
    for l in range(p["L"]):
        Sig = p["s0"] * p["Phi0"] if l == 0 else p["s"] * Phi[l - 1]
        Ka = np_site(Sig, G[l] + p["lam"] * I)
        resid.append(np.inf if Ka is None else np.linalg.norm(Ka - Phi[l]) / np.linalg.norm(Phi[l]))
    return Phi, G, np.array(resid)


def np_iterate(p, tol, eta0, eta_min, max_sweeps):
    """The damped iteration exactly as the note states it (section 5), in plain numpy.
    Returns the history [(residual, eta, n_halved)] of the accepted sweeps."""
    n, L = p["Phi0"].shape[0], p["L"]
    Ph = [np.zeros((n, n)) for _ in range(L)]
    pt = np_evaluate(p, Ph)
    window, inf_flags, eta, hist = [], [], eta0, []
    for _ in range(max_sweeps):
        halved = 0
        while True:
            if eta < eta_min:
                raise RuntimeError("damping floor")
            new = [(1 - eta) * Ph[l] + eta * pt[1][l] for l in range(L)]
            there = np_evaluate(p, new)
            if there is not None:
                r = there[2].max()
                bound = max(window) if window else np.inf
                if (r <= max(bound, tol)) if np.isfinite(r) else (bound == np.inf):
                    break
            eta, halved = eta / 2, halved + 1
        Ph, pt = new, there
        window = (window + [r])[-lin.RESID_WINDOW :]
        inf_flags = (inf_flags + [not np.isfinite(r)])[-lin.INF_WINDOW :]
        hist.append((r, eta, halved))
        if sum(inf_flags) >= lin.MAX_INF_IN_WINDOW:
            raise RuntimeError("infinite-residual guard")
        if r < tol:
            return hist
    raise RuntimeError("sweep cap")


def code_history(reduced, settings) -> list[tuple[float, float, int]]:
    """[(residual, eta, n_halved)] of the accepted sweeps of the code's _iterate."""
    history = []
    lin._iterate(
        reduced,
        settings,
        lambda _k, sw: history.append((sw.point.resid.max(), sw.eta, sw.n_halved)),
    )
    return history


def check_iteration() -> list[Row]:
    """The note's iteration, re-implemented from its text, against _iterate: the sequence of
    (eta, halvings) must be identical and the residuals equal to round-off at tol."""
    rows = []
    for seed, ysc, L in [(1, 1.0, 1), (2, 0.6, 2), (3, 0.3, 3), (4, 0.4, 2), (5, 0.5, 3)]:
        prob = make_problem(P=6, D_in=6, L=L, ysc=ysc, alpha=0.3, seed=seed, s0=2.0, lam=0.1)
        reduced, _ = lin.reduce(prob)
        p = {
            "Phi0": reduced.Phi0.numpy(),
            "Y": reduced.Y.numpy(),
            "L": L,
            "s0": prob.prior_scale,
            "s": prob.s,
            "alpha": prob.alpha,
            "lam": prob.rate_tilt,
            "c": prob.learning_prefactor,
        }
        code = code_history(reduced, lin.IterationSettings(1e-9, 1.0, 1e-6, 5000, accel="none"))
        mine = np_iterate(p, 1e-9, 1.0, 1e-6, 5000)
        same = len(code) == len(mine) and all(a[1:] == b[1:] for a, b in zip(code, mine))
        rows.append(
            (
                f"(eta, halvings) sequence of {len(code)} sweeps identical, L={L}, seed {seed}",
                0.0 if same else 1.0,
                0.0,
            )
        )
        if same:
            resid = max(
                0.0 if a[0] == b[0] else abs(a[0] - b[0]) / b[0] for a, b in zip(code, mine)
            )
            rows.append((f"residuals equal (round-off at tol), L={L}, seed {seed}", resid, 1e-5))
    return rows


# ----------------------------------------------------------------------------- per-mode equations
def per_mode_problem(L, y_eig, x_eig, P=8, lam=0.2, s0=1.5, g=1.3, alpha=0.4, c=0.5):
    """An orthonormal teacher: Phi0 = U diag(x_eig, 0) U^T, Y Y^T = U diag(y_eig, 0) U^T."""
    gen = torch.Generator().manual_seed(5)
    U, _ = torch.linalg.qr(torch.randn(P, P, generator=gen, dtype=F64))
    D_in = len(x_eig)
    X = U[:, :D_in] * (torch.tensor(x_eig, dtype=F64) * D_in).sqrt()
    Y = U[:, : len(y_eig)] * torch.tensor(y_eig, dtype=F64).sqrt()
    return lin.LinearProblem(X @ X.T / D_in, Y, L, s0, g, alpha, lam, c, gamma=0.0), U


def check_per_mode(
    L, y_eig, x_eig
) -> tuple[list[Row], lin.LinearProblem, torch.Tensor, torch.Tensor]:
    """(a_k), (b_k), (c_k) evaluated at the solver's per-mode values."""
    prob, U = per_mode_problem(L, y_eig, x_eig)
    pt = solve_quietly(prob)
    s, s0, lam, c, alpha = (
        prob.s,
        prob.prior_scale,
        prob.rate_tilt,
        prob.learning_prefactor,
        prob.alpha,
    )
    err = 0.0
    for k in range(U.shape[0]):
        x = x_eig[k] if k < len(x_eig) else 0.0
        y = y_eig[k] if k < len(y_eig) else 0.0
        phi = np.array([(U[:, k] @ pt.Phi[l] @ U[:, k]).item() for l in range(L)])
        h = np.array([(U[:, k] @ pt.Phi_hat_new[l] @ U[:, k]).item() for l in range(L)])
        sig = np.r_[s0 * x, s * phi[:-1]]
        t = h + lam
        ra = phi - sig / (1 + t * sig)
        rb = np.array([h[l] - s * t[l + 1] / (1 + sig[l + 1] * t[l + 1]) for l in range(L - 1)])
        rc = h[-1] + 2 * c * y / (alpha + phi[-1]) ** 2
        # sigma = 0 modes have phi = round-off: compare their phi absolutely
        err = max(
            err,
            np.abs(ra).max() / max(np.abs(phi).max(), 1e-3),
            np.abs(rb).max() / np.abs(h).max() if L > 1 else 0.0,
            abs(rc) / abs(h[-1]) if y else 0.0,
        )
    return [(f"2L per-mode equations hold at the solver's point, L={L}", err, 1e-8)], prob, pt, U


def scalar_root(sig, y, alpha, c, lam) -> float:
    """The root of phi D(phi) = sig on the normalisable branch D > 0 (eq. L1), D(phi) =
    1 + (lam - 2 c y / (alpha + phi)^2) sig; D vanishes at `edge`."""

    def D(phi):
        return 1 + (lam - 2 * c * y / (alpha + phi) ** 2) * sig

    edge = max(0.0, np.sqrt(2 * c * y * sig / (1 + lam * sig)) - alpha)
    return scipy.optimize.brentq(
        lambda phi: phi * D(phi) - sig, edge + 1e-14, 1e3, xtol=1e-15, rtol=1e-15
    )


def check_L1() -> list[Row]:
    """L = 1: the scalar root (bisection on the branch D > 0), the form of
    linear_solution_limits.tex (white kernel) and the K x K equation of
    large_data_saddle_point.tex at gamma = 0."""
    x_eig, y_eig = [0.4, 0.7, 1.0, 1.6], [0.5, 1.0, 2.0, 0.3]
    rows, prob, pt, U = check_per_mode(1, y_eig, x_eig)
    alpha, c, lam, s0 = prob.alpha, prob.learning_prefactor, prob.rate_tilt, prob.prior_scale
    e_root = e_lsl = 0.0
    for k, (x, y) in enumerate(zip(x_eig, y_eig)):
        sig = s0 * x
        root = scalar_root(sig, y, alpha, c, lam)
        phi = (U[:, k] @ pt.Phi[0] @ U[:, k]).item()
        e_root = max(e_root, abs(phi - root) / root)
        # linear_solution_limits eq:linear-soln, white kernel: 1 - delta/c = c h/(c^2 - sY h)
        h, cc = sig / (1 + lam * sig), alpha + phi
        e_lsl = max(e_lsl, abs((1 - alpha / cc) - cc * h / (cc**2 - 2 * c * y * h)))
    rows += [
        ("L=1 per-mode root against Brent on D > 0", e_root, 1e-9),
        ("L=1 against linear_solution_limits eq:linear-soln (white kernel)", e_lsl, 1e-9),
    ]
    return rows + check_large_data_L1()


def check_large_data_L1() -> list[Row]:
    K, P, D, lam, beta = 3, 9, 6, 1.3, 2.0
    gen = torch.Generator().manual_seed(11)
    Z = torch.rand(P, K, generator=gen, dtype=F64)
    WX = torch.randn(D, K, generator=gen, dtype=F64) / K**0.5
    WY = torch.randn(D, K, generator=gen, dtype=F64) / K**0.5
    X, Y = Z @ WX.T, Z @ WY.T
    OmX, OmY = WX.T @ WX / D, WY.T @ WY / D
    consts = fct.meanfield.network_constants(beta, lam, 0.0, P, D)
    alpha = consts["alpha"]
    assert abs(alpha - lam * P * D / beta) < 1e-12
    prob = lin.LinearProblem(
        X @ X.T / D,
        Y,
        1,
        consts["prior_scale"],
        1.0,
        alpha,
        0.0,
        consts["learning_prefactor"],
        gamma=0.0,
    )
    pt = solve_quietly(prob)
    eye_P = torch.eye(P, dtype=F64)

    def equation(q):
        Q = torch.tensor(q.reshape(K, K), dtype=F64)
        R = Z.T @ torch.linalg.solve(Z @ Q @ Z.T + alpha * eye_P, Z)  # Z^T Lambda Z / lambda
        return (
            (torch.linalg.inv(Q) - (lam * torch.linalg.inv(OmX) - lam * D * R @ OmY @ R))
            .numpy()
            .ravel()
        )

    q = scipy.optimize.fsolve(equation, (OmX / lam).numpy().ravel(), xtol=1e-14)
    Q = torch.tensor(q.reshape(K, K), dtype=F64)
    Lam = lam * torch.linalg.inv(alpha * eye_P + pt.Phi[0])
    return [
        (
            "L=1: large_data eq:saddle-Q (gamma=0) residual at the fsolve root",
            np.abs(equation(q)).max(),
            1e-9,
        ),
        ("L=1: Phi = Z Q Z^T equals the solver's Phi", rel(Z @ Q @ Z.T, pt.Phi[0]), 1e-8),
        (
            "L=1: Phi_hat here = -(1/lambda) Lambda Y Y^T Lambda, Lambda = lambda A",
            rel(pt.Phi_hat_new[0], -(1 / lam) * Lam @ Y @ Y.T @ Lam),
            1e-8,
        ),
    ]


# ----------------------------------------------------------------------------- error and learned part
def check_error_estimate_and_learned(ysc: float, abs_tol: float) -> list[Row]:
    """A slow problem (L=3, s0=50, rate tilt): the estimate of eq. est against the actual error
    (a 1e-14 solve), and the learned part against the same tight solve. The learned part cancels
    the solve error only if the data and Y = 0 solves stop together (eq. cancel): at Y x 1e-3
    they do (same sweep), at full data they do not; `abs_tol` is the absolute error the row
    asserts."""
    P = 6
    gen = torch.Generator().manual_seed(7)
    U, _ = torch.linalg.qr(torch.randn(P, P, generator=gen, dtype=F64))
    x_eig = [0.4, 0.7, 1.0, 1.3, 1.6, 2.0]
    y_eig = [ysc * v for v in [0.5, 1.0, 2.0, 0.0, 0.3, 1.5]]
    X = U * (torch.tensor(x_eig, dtype=F64) * P).sqrt()
    Y = U * torch.tensor(y_eig, dtype=F64).sqrt()
    prob = lin.LinearProblem(X @ X.T / P, Y, 3, 50.0, 1.0, 0.4, 0.2, 0.5, gamma=0.0)
    # The note's iteration and its error estimate are the damped Picard iteration's (accel
    # "none"); the accelerated one is described in the note's section on it.
    loose = lin.IterationSettings(1e-8, 1.0, 1e-6, 20000, accel="none")
    tight = lin.IterationSettings(1e-14, 1.0, 1e-6, 200000, accel="none")
    ref_t, ref_l = lin.reference_saddle(prob, tight), lin.reference_saddle(prob, loose)
    sweeps = []
    pt_l = solve_quietly(prob, loose, ref_l, lambda k, sw: sweeps.append(sw))
    pt_t = solve_quietly(prob, tight, ref_t)
    ref_t = ref_t.Phi
    layer_norm = torch.linalg.matrix_norm
    err = max(
        (layer_norm(pt_l.Phi[l] - pt_t.Phi[l]) / layer_norm(pt_t.Phi[l])).item() for l in range(3)
    )
    last = sweeps[-1]
    estimate = last.error_estimate
    learned_t = (layer_norm(pt_t.Phi - ref_t) / layer_norm(pt_t.Phi)).numpy()
    abs_err = np.abs(last.learned - learned_t)
    tag = f"Y x {ysc:g}; data solve {len(sweeps)} sweeps, Y = 0 solve {ref_l.n_sweeps}"
    return [
        (f"kernel error ({tag}; residual {last.point.resid.max():.2e})", err, 2e-7),
        (f"learned part: absolute error ({tag}; kernel error {err:.2e})", abs_err.max(), abs_tol),
        (
            f"error estimate within a factor 3 of the kernel error (Y x {ysc:g})",
            abs(np.log(estimate / err)),
            ESTIMATE_BAND,
        ),
        (f"kernel error is at least 3 x linear_tol (Y x {ysc:g})", 0.0 if err > 3e-8 else 1.0, 0.0),
        (
            f"learned part accurate to 1e-5 relative (Y x {ysc:g})",
            (abs_err / learned_t).max(),
            1e-5,
        ),
    ]


# ----------------------------------------------------------------------------- Anderson
def anderson_reference(xs, fs, beta: float) -> np.ndarray:
    """eq. anderson written from the note: x+ = x + beta f - (dX + beta dF) theta with
    theta = argmin ||f - dF theta||, by numpy least squares (not the truncated SVD of the code)."""
    X, F = np.stack(xs, axis=1), np.stack(fs, axis=1)
    dX, dF = np.diff(X, axis=1), np.diff(F, axis=1)
    theta = np.linalg.lstsq(dF, F[:, -1], rcond=None)[0]
    return X[:, -1] + beta * F[:, -1] - (dX + beta * dF) @ theta


def check_anderson() -> list[Row]:
    """eq. anderson against its numpy reference on a random memory of m + 1 = 6 symmetric steps
    (m = 5, the default depth), the constants the note quotes (ANDERSON_RCOND 1e-10, depth 5),
    and the accelerated solve of the weak-data problem (learned part 1e-7, L = 3, s0 = 50)
    against the tight damped solve: its learned part's relative error is below 1e-5 (the note
    quotes 8.4e-7 for the test problem; the value depends on the BLAS thread count and on how the
    problem is assembled: this check builds lin.LinearProblem directly, not through
    meanfield.solve, and the Anderson solve's real error is 3.6e-6 at 1 and 8 threads and 2.2e-7
    at 2; the tight damped reference agrees with the oracle to 3.2e-9; 1e-5 is the guarantee) and its kernel
    error is far below the damped one's, 1e-9."""
    gen = torch.Generator().manual_seed(11)
    n, m = 4, 5

    def symmetric() -> torch.Tensor:
        A = torch.randn(2, n, n, generator=gen, dtype=F64)
        return 0.5 * (A + A.mT)

    steps = [(symmetric(), 0.1 * symmetric()) for _ in range(m + 1)]
    rows = []
    for beta in (1.0, 0.3):
        got = lin.anderson_extrapolate(steps, beta).reshape(-1).numpy()
        want = anderson_reference(
            [x.reshape(-1).numpy() for x, _ in steps],
            [f.reshape(-1).numpy() for _, f in steps],
            beta,
        )
        rows.append((f"eq. anderson: x+ against numpy least squares (beta {beta:g}, m {m})",
                     np.abs(got - want).max() / np.abs(want).max(), 1e-9))  # fmt: skip
    default = lin.IterationSettings(1e-10, 1.0, 1e-6, 10_000)
    rows.append(("ANDERSON_RCOND = 1e-10 and default depth 5 (the note's numbers)",
                 abs(lin.ANDERSON_RCOND / 1e-10 - 1) + abs(default.depth - 5), 0.0))  # fmt: skip

    P, D_in = 10, 6  # the weak-data problem of tests/test_linear_anderson.py
    gen = torch.Generator().manual_seed(3)
    U, _ = torch.linalg.qr(torch.randn(P, P, generator=gen, dtype=F64))
    x_eig = torch.tensor([0.4, 0.7, 1.0, 1.3, 1.6, 2.0], dtype=F64)
    y_eig = 1e-6 * torch.tensor([0.5, 1.0, 2.0, 0.0, 0.3, 1.5, 1.0, 0.7, 0.0, 2.0], dtype=F64)
    X = U[:, :D_in] * (x_eig * D_in).sqrt()
    Y = U * y_eig.sqrt()
    prob = lin.LinearProblem(X @ X.T / D_in, Y, 3, 50.0, 1.0, 0.4, 0.2, 0.5, gamma=0.0)
    tight = lin.IterationSettings(1e-14, 1.0, 1e-6, 200000, accel="none")
    fast = lin.IterationSettings(1e-10, 1.0, 1e-6, 20000)
    norm = torch.linalg.matrix_norm
    ref_tight = lin.reference_saddle(prob, tight)
    exact = solve_quietly(prob, tight, ref_tight).Phi
    sweeps = []
    got = solve_quietly(prob, fast, None, lambda k, sw: sweeps.append(sw))
    learned_exact = (norm(exact - ref_tight.Phi) / norm(exact)).numpy()
    learned_err = np.abs(sweeps[-1].learned / learned_exact - 1).max()
    kernel_err = (norm(got.Phi - exact) / norm(exact)).max().item()
    rows += [
        ("Anderson, weak data (learned part 1e-7): learned part relative error", learned_err, 1e-5),
        ("Anderson, weak data: kernel error below 1e-9", kernel_err, 1e-9),
    ]
    return rows


def run_all() -> list[Row]:
    rows = check_single_site() + check_abc()
    for L in (1, 2, 3):
        prob = make_problem(L=L)
        pt = solve_quietly(prob)
        rows += check_stationarity(L, prob, pt) + check_blocks(L, prob, pt)
    rows += check_iteration()
    for L in (1, 2, 3):
        rows += check_per_mode(L, [0.5, 1.0, 2.0, 0.0, 0.3], [0.4, 0.7, 1.0, 1.3, 1.6])[0]
    rows += check_L1()
    rows += check_error_estimate_and_learned(1.0, 1e-7)
    rows += check_error_estimate_and_learned(1e-3, 1e-9)
    rows += check_anderson()
    return rows


def main() -> int:
    rows = run_all()
    bad = 0
    for name, err, tol in rows:
        ok = err <= tol
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {err:.2e} (tol {tol:.0e})")
    print(f"\n{len(rows) - bad}/{len(rows)} checks agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
