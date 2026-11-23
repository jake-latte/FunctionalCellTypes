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
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import scipy.integrate
import scipy.optimize
import torch

import fct.meanfield
from fct import linear_meanfield as lin
from fct import linear_theory as lt
from fct.config import Config, DataConfig, NetConfig, TrainConfig
from fct.data import make_dataset, task_dims
from fct.spatial import KernelSpec, PopulationSpec, SpatialConfig, build_spaces, penalty_matrix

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
    at 2; the tight damped reference agrees with the oracle to 3.2e-9; 1e-5 is the guarantee)
    and its kernel error is far below the damped one's, 1e-9."""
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


# ----------------------------------------------------------------------------- the spatial network
# Section sec:spatial. Everything in this reference section is a numpy reference written from the
# note's text alone (no fct.linear_meanfield function is called except in the lambda = 1 row, where
# the existing isotropic solver is the thing compared against). The rows that call the spatial
# solver are in the section "the code's spatial solve" further down.
RANK_RTOL_K = 1e-12  # eigenvalues of C0 at or below this times the largest span its null space


@dataclass(frozen=True)
class SpatialProblem:
    """The constants of the spatial action (eq. action-K), numpy float64: C0 = X K_in X^T / D_in,
    the targets rotated into K_out's eigenbasis (Yt[:, o] = Y e_o), K_out's spectrum mu, the hidden
    spectra lams[l] (N,) of K_1 .. K_L, and the scalars of the isotropic action."""

    C0: np.ndarray
    Yt: np.ndarray
    mu: np.ndarray
    lams: tuple[np.ndarray, ...]
    s0: float
    s: float
    alpha: float
    lam_r: float
    c: float
    gamma: float
    # the raw inputs the code takes (Y, K_out, and X, K_in when C0 is built from them); the
    # reference itself uses only the fields above
    Y: np.ndarray | None = None
    K_out: np.ndarray | None = None
    X: np.ndarray | None = None
    K_in: np.ndarray | None = None

    @property
    def L(self) -> int:
        return len(self.lams)


def psd_eigh(K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (round-off negatives set to 0) and eigenvectors of a symmetric PSD matrix."""
    w, E = np.linalg.eigh(0.5 * (K + K.T))
    if w.min() < -1e-10 * max(abs(w).max(), 1e-300):
        raise ValueError(f"not PSD: min eigenvalue {w.min():.3g}")
    return np.maximum(w, 0.0), E


def psd_sqrt(A: np.ndarray) -> np.ndarray:
    w, E = psd_eigh(A)
    return (E * np.sqrt(w)) @ E.T


def input_kernel(X: np.ndarray, K_in: np.ndarray) -> np.ndarray:
    """C0 = X K_in X^T / D_in (eq. C0-K)."""
    return X @ K_in @ X.T / X.shape[1]


def spatial_problem(X, Y, K_in, K_hidden, K_out, s0, g, alpha, lam_r, c, gamma) -> SpatialProblem:
    mu, E_out = psd_eigh(K_out)
    return SpatialProblem(
        C0=input_kernel(X, K_in),
        Yt=Y @ E_out,
        mu=mu,
        lams=tuple(psd_eigh(K)[0] for K in K_hidden),
        s0=s0,
        s=s0 * g**2,
        alpha=alpha,
        lam_r=lam_r,
        c=c,
        gamma=gamma,
        Y=Y,
        K_out=K_out,
        X=X,
        K_in=K_in,
    )


def random_psd(gen: np.random.Generator, n: int, rank: int | None = None, top=1.5) -> np.ndarray:
    """A random symmetric PSD n x n matrix of the given rank, no translation invariance, scaled to
    top eigenvalue `top`."""
    B = gen.standard_normal((n, n if rank is None else rank))
    K = B @ B.T
    return top * K / np.linalg.eigvalsh(K)[-1]


def mode_sites(Sigma: np.ndarray, lam: np.ndarray, Chat: np.ndarray, lam_r: float):
    """Per spatial mode q (eq. mode-site): Phi_q = S_q (I + S_q T_q S_q)^-1 S_q with
    S_q = sqrt(lam_q) Sigma^1/2, T_q = lam_q Chat + lam_r I. Returns (Phi (N, n, n), margin), the
    margin min_q lambda_min(I + S_q T_q S_q) over the modes with lam_q > 0 (eq. normalisable-K)."""
    n = Sigma.shape[0]
    eye = np.eye(n)
    Sq = np.sqrt(lam)[:, None, None] * psd_sqrt(Sigma)
    T = lam[:, None, None] * Chat + lam_r * eye
    M = eye + Sq @ T @ Sq
    live = lam > 0
    margin = np.linalg.eigvalsh(0.5 * (M + M.mT))[live].min() if live.any() else np.inf
    if margin <= 0:
        return None, margin
    return Sq @ np.linalg.solve(M, Sq), margin


def weighted(lam: np.ndarray, Phi_q: np.ndarray) -> np.ndarray:
    """C = (1/N) sum_q lam_q Phi_q (eq. aK)."""
    return np.einsum("q,qij->ij", lam, Phi_q) / lam.size


def sp_prior(p: SpatialProblem, l: int, C) -> np.ndarray:
    """Sigma_1 = s0 C0, Sigma_l = s C_{l-1} (0-based l)."""
    return p.s0 * p.C0 if l == 0 else p.s * C[l - 1]


def sp_kernels(p: SpatialProblem, Chat) -> list[np.ndarray] | None:
    """(a_K) forward through the layers; None if some layer is not normalisable."""
    C = []
    for l in range(p.L):
        Phi_q, _ = mode_sites(sp_prior(p, l, C), p.lams[l], Chat[l], p.lam_r)
        if Phi_q is None:
            return None
        C.append(weighted(p.lams[l], Phi_q))
    return C


def sp_last_tilt(p: SpatialProblem, CL: np.ndarray) -> np.ndarray:
    """(c_K): sum_o mu_o [-2c A_o y_o y_o^T A_o + (gamma / D_out) A_o], A_o = (alpha + mu_o CL)^-1."""
    eye, D_out = np.eye(CL.shape[0]), p.mu.size
    G = np.zeros_like(CL)
    for mu, y in zip(p.mu, p.Yt.T):
        A = np.linalg.inv(p.alpha * eye + mu * CL)
        a = A @ y
        G += mu * (-2 * p.c * np.outer(a, a) + p.gamma / D_out * A)
    return 0.5 * (G + G.T)


def sp_inner_tilt(p: SpatialProblem, l: int, C_l: np.ndarray, Chat_next: np.ndarray) -> np.ndarray:
    """(b_K): (s/N) sum_q lam_q (I + T_q Sigma_q)^-1 T_q, lam_q, T_q, Sigma_q = lam_q s C_l of the
    next layer (0-based l)."""
    lam = p.lams[l + 1]
    eye = np.eye(C_l.shape[0])
    T = lam[:, None, None] * Chat_next + p.lam_r * eye
    Sig = lam[:, None, None] * (p.s * C_l)
    G = p.s * np.einsum("q,qij->ij", lam, np.linalg.solve(eye + T @ Sig, T)) / lam.size
    return 0.5 * (G + G.T)


def sp_tilts(p: SpatialProblem, C) -> list[np.ndarray]:
    """(c_K) at C_L, then (b_K) backward from the tilt just computed."""
    G = [None] * p.L
    G[-1] = sp_last_tilt(p, C[-1])
    for l in reversed(range(p.L - 1)):
        G[l] = sp_inner_tilt(p, l, C[l], G[l + 1])
    return G


def sp_residual(p: SpatialProblem, C, G) -> float:
    """max_l ||C_l^a - C_l|| / ||C_l||, C_l^a from (a_K) at G_l and the given C_{l-1}."""
    worst = 0.0
    for l in range(p.L):
        Phi_q, _ = mode_sites(sp_prior(p, l, C), p.lams[l], G[l], p.lam_r)
        if Phi_q is None:
            return np.inf
        Ca = weighted(p.lams[l], Phi_q)
        worst = max(worst, np.linalg.norm(Ca - C[l]) / np.linalg.norm(C[l]))
    return worst


def sp_iterate(p: SpatialProblem, tol=1e-13, eta=1.0, max_sweeps=20000):
    """Damped Picard on the tilts, Chat <- (1 - eta) Chat + eta G(C(Chat)), eta halved while the
    candidate's kernels are not normalisable. Returns (C, G) at convergence."""
    Chat = [np.zeros_like(p.C0) for _ in range(p.L)]
    C = sp_kernels(p, Chat)
    if C is None:
        raise RuntimeError("the prior (Chat = 0) is not normalisable")
    G = sp_tilts(p, C)
    for _ in range(max_sweeps):
        if sp_residual(p, C, G) < tol:
            return C, G
        while True:
            new = [(1 - eta) * a + eta * b for a, b in zip(Chat, G)]
            C_new = sp_kernels(p, new)
            if C_new is not None:
                break
            eta /= 2
            if eta < 1e-8:
                raise RuntimeError("damping floor")
        Chat, C, G = new, C_new, sp_tilts(p, C_new)
    raise RuntimeError(f"no convergence: residual {sp_residual(p, C, G):.3g}")


def sp_reduce(p: SpatialProblem):
    """The problem on the range block of C0 (eq. range-K): C0 -> diag(w), Yt -> V_r^T Yt."""
    w, V = np.linalg.eigh(p.C0)
    keep = w > RANK_RTOL_K * w.max()
    V_r, V_n = V[:, keep], V[:, ~keep]
    return replace(p, C0=np.diag(w[keep]), Yt=V_r.T @ p.Yt), V_r, V_n


def sp_lift_tilts(p: SpatialProblem, V_r, V_n, C_r) -> list[np.ndarray]:
    """The full tilts of the kernels C_r (range blocks), with the null blocks of eq. cK-blocks and
    eq. bK-blocks, going backward from layer L. The blocks are written out again mode by mode in a
    loop, rather than through `sp_inner_tilt`, on purpose: the lift row compares them with the
    full-space (b_K), (c_K), so the two must not share code."""
    r, D_out = V_r.shape[1], p.mu.size
    V = np.hstack([V_r, V_n])
    eye_r, eye_n = np.eye(r), np.eye(V_n.shape[1])
    blocks = [None] * p.L
    rr = rn = 0.0
    nn = 0.0
    for mu, y in zip(p.mu, p.Yt.T):
        A_r = np.linalg.inv(p.alpha * eye_r + mu * C_r[-1])
        a_r, a_n = A_r @ (V_r.T @ y), V_n.T @ y / p.alpha
        rr = rr + mu * (-2 * p.c * np.outer(a_r, a_r) + p.gamma / D_out * A_r)
        rn = rn + mu * (-2 * p.c * np.outer(a_r, a_n))
        nn = nn + mu * (-2 * p.c * np.outer(a_n, a_n) + p.gamma / (D_out * p.alpha) * eye_n)
    blocks[-1] = (rr, rn, nn)
    for l in reversed(range(p.L - 1)):
        Grr, Grn, Gnn = blocks[l + 1]
        rr = rn = nn = 0.0
        for lam in p.lams[l + 1]:
            Trr, Trn, Tnn = lam * Grr + p.lam_r * eye_r, lam * Grn, lam * Gnn + p.lam_r * eye_n
            Sr = lam * p.s * C_r[l]
            B = np.linalg.inv(eye_r + Trr @ Sr)
            rr = rr + lam * B @ Trr
            rn = rn + lam * B @ Trn
            nn = nn + lam * (Tnn - Trn.T @ Sr @ B @ Trn)
        N = p.lams[l + 1].size
        blocks[l] = (p.s * rr / N, p.s * rn / N, p.s * nn / N)
    return [V @ np.block([[b_rr, b_rn], [b_rn.T, b_nn]]) @ V.T for b_rr, b_rn, b_nn in blocks]


def sp_solve(p: SpatialProblem, tol=1e-13):
    """Reduce, iterate, lift: (C, G) on the full P x P space."""
    p_r, V_r, V_n = sp_reduce(p)
    C_r, _ = sp_iterate(p_r, tol)
    C = [V_r @ M @ V_r.T for M in C_r]
    return C, sp_lift_tilts(p, V_r, V_n, C_r)


def spatial_action(p: SpatialProblem, C: torch.Tensor, Chat: torch.Tensor) -> torch.Tensor:
    """eq. action-K with ln Z_l from eq. lnZ-K, in torch (for autograd)."""
    n = C.shape[-1]
    eye = torch.eye(n, dtype=F64)

    def t(a):
        return torch.as_tensor(a, dtype=F64)

    D_out = p.mu.size
    out = torch.zeros((), dtype=F64)
    for mu, y in zip(t(p.mu), t(p.Yt).T):
        M = p.alpha * eye + mu * C[-1]
        out = out + p.c * y @ torch.linalg.solve(M, y) + p.gamma / (2 * D_out) * torch.logdet(M)
    for l in range(p.L):
        Sigma = p.s0 * t(p.C0) if l == 0 else p.s * C[l - 1]
        lam = t(p.lams[l])[:, None, None]
        T = lam * Chat[l] + p.lam_r * eye
        logdets = torch.logdet(eye + T @ (lam * Sigma))
        out = out - 0.5 * torch.trace(C[l] @ Chat[l]) + 0.5 * logdets.sum() / lam.shape[0]
    return out


def make_spatial_problem(L, P=6, D_in=4, D_out=3, N=7, gamma=0.3, lam_r=0.2, ysc=0.5, seed=0):
    """Random non-translation-invariant K_in, K_1..K_L (one per hidden population, different), and
    K_out; singular C0 for P > D_in; gamma > 0."""
    gen = np.random.default_rng(seed)
    X = gen.standard_normal((P, D_in))
    Y = ysc * gen.standard_normal((P, D_out))
    K_hidden = [random_psd(gen, N) for _ in range(L)]
    return spatial_problem(
        X, Y, random_psd(gen, D_in, top=1.2), K_hidden, random_psd(gen, D_out, top=0.8),
        s0=1.0, g=1.1, alpha=0.5, lam_r=lam_r, c=0.5, gamma=gamma,
    )  # fmt: skip


def check_spatial_priors() -> list[Row]:
    """The action's ingredients from the network itself: the prior of h^1 is s0 K_1 (x) C0 and of
    h^{l+1} is s K_{l+1} (x) C_l (eq. prior-K); the readout's covariance is (c_r^2 s0 / N)
    K_out (x) C_L and integrating it out gives the two readout terms of eq. action-K."""
    gen = np.random.default_rng(1)
    N, D_in, P, D_out, lam_w, g, cr, beta = 4, 3, 3, 2, 1.7, 1.3, 0.8, 2.5
    s0 = 1 / lam_w
    K1, K2, K_in, K_out = (random_psd(gen, n) for n in (N, N, D_in, D_out))
    X, Y = gen.standard_normal((P, D_in)), gen.standard_normal((P, D_out))
    # h^1_{i mu} = sum_a U_ia x_{mu a} / sqrt(D_in), Cov(vec U) = K_1 (x) K_in / lam_w (row-major)
    lin_map = np.kron(np.eye(N), X) / np.sqrt(D_in)
    cov_h = lin_map @ np.kron(K1, K_in) @ lin_map.T / lam_w
    e1 = np.abs(cov_h - np.kron(K1, s0 * input_kernel(X, K_in))).max() / np.abs(cov_h).max()
    phi = gen.standard_normal((P, N))  # phi[mu, i] of layer 1
    lin_map = g * np.kron(np.eye(N), phi) / np.sqrt(N)
    cov_h2 = lin_map @ np.kron(K2, K1) @ lin_map.T / lam_w
    C1 = phi @ K1 @ phi.T / N
    e2 = np.abs(cov_h2 - np.kron(K2, s0 * g**2 * C1)).max() / np.abs(cov_h2).max()
    # f_{o mu} = c_r sum_i V_io phi_{mu i} / N, Cov(vec V) = K_L (x) K_out / lam_w, V (N, D_out)
    # vec V row-major (i, o) -> (o, i): row o N + i of the permutation picks entry i D_out + o
    perm = np.eye(N * D_out)[np.arange(N * D_out).reshape(N, D_out).T.reshape(-1)]
    lin_map = cr * np.kron(np.eye(D_out), phi) / N
    cov_f = lin_map @ perm @ np.kron(K1, K_out) @ perm.T @ lin_map.T / lam_w
    e3 = np.abs(cov_f - cr**2 * s0 / N * np.kron(K_out, C1)).max() / np.abs(cov_f).max()
    # -(1/N) ln int N(f; 0, cov_f) exp(-kappa N |f - y|^2 / 2) df, exactly
    kappa = beta / (P * D_out)
    a = kappa * N
    yv = Y.T.reshape(-1)  # (o, mu)
    M = np.eye(P * D_out) + a * cov_f
    exact = -(-0.5 * np.linalg.slogdet(M)[1] - 0.5 * a * yv @ np.linalg.solve(M, yv)) / N
    alpha, c = lam_w / (kappa * cr**2), lam_w / (2 * cr**2)
    mu, E = psd_eigh(K_out)
    Yt = Y @ E
    eye = np.eye(P)
    terms = sum(
        c * y @ np.linalg.solve(alpha * eye + m * C1, y)
        + np.linalg.slogdet(eye + m * C1 / alpha)[1] / (2 * N)
        for m, y in zip(mu, Yt.T)
    )
    return [
        ("spatial: prior of h^1 = s0 K_1 (x) X K_in X^T / D_in (dense weight prior)", e1, 1e-14),
        ("spatial: prior of h^(l+1) = s K_(l+1) (x) C_l, C_l = phi K_l phi^T / N", e2, 1e-14),
        ("spatial: readout covariance = (c_r^2 s0 / N) K_out (x) C_L", e3, 1e-14),
        (
            "spatial: readout integral = c sum_o y_o^T A_o y_o + (gamma/2D_out) sum_o ln det",
            abs(exact - terms) / abs(exact),
            1e-13,
        ),
    ]


def check_mode_reduction() -> list[Row]:
    """Lemma lem:modes against the dense NP x NP Gaussian (prior K (x) Sigma, tilt K (x) Chat +
    lam_r I) for a random non-circulant K, N = 6, P = 4: ln Z, the per-unit second moments, the
    K-weighted and plain kernels, and the normalisability margin."""
    gen = np.random.default_rng(2)
    N, P, lam_r = 6, 4, 0.2
    rows = []
    for tag, K in (("full rank K", random_psd(gen, N)), ("rank-5 K", random_psd(gen, N, rank=5))):
        lam, E = psd_eigh(K)
        Sigma = random_psd(gen, P, top=1.0)
        H = gen.standard_normal((P, P))
        Chat = -0.4 * (H + H.T) / 2
        Sf, Tf = np.kron(K, Sigma), np.kron(K, Chat) + lam_r * np.eye(N * P)
        Sq = psd_sqrt(Sf)
        Mf = np.eye(N * P) + Sq @ Tf @ Sq
        cov = Sq @ np.linalg.solve(Mf, Sq)
        lnZ_dense = -0.5 * np.linalg.slogdet(Mf)[1]
        Phi_q, margin = mode_sites(Sigma, lam, Chat, lam_r)
        S = psd_sqrt(Sigma)
        lnZ_modes = sum(
            -0.5 * np.linalg.slogdet(np.eye(P) + lq * S @ (lq * Chat + lam_r * np.eye(P)) @ S)[1]
            for lq in lam
        )
        blocks = cov.reshape(N, P, N, P).transpose(0, 2, 1, 3)  # [i, j] = <h_i h_j^T>
        per_unit = np.einsum("iq,jq,qab->ijab", E, E, Phi_q)
        C_dense = np.einsum("ij,ijab->ab", K, blocks) / N
        plain_dense = np.einsum("iiab->ab", blocks) / N
        rows += [
            (f"modes: ln Z = sum_q ln Z_q against dense NP x NP ({tag})",
             abs(lnZ_modes - lnZ_dense) / abs(lnZ_dense), 1e-13),
            (f"modes: <h_i h_j^T> = sum_q E_iq E_jq Phi_q against dense ({tag})",
             np.abs(per_unit - blocks).max() / np.abs(blocks).max(), 1e-12),
            (f"modes: C = (1/N) sum_q lam_q Phi_q = (1/N) <H K H^T> ({tag})",
             np.abs(weighted(lam, Phi_q) - C_dense).max() / np.abs(C_dense).max(), 1e-12),
            (f"modes: plain kernel (1/N) sum_q Phi_q = (1/N) <H H^T> ({tag})",
             np.abs(Phi_q.mean(0) - plain_dense).max() / np.abs(plain_dense).max(), 1e-12),
            (f"modes: margin min_q lambda_min(I + S_q T_q S_q) = dense lambda_min ({tag})",
             abs(min(margin, 1.0) - np.linalg.eigvalsh(Mf).min()), 1e-12),
        ]  # fmt: skip
    # a tilt that is not normalisable (on the last, rank-5 K): the dense and per-mode margins are
    # the same negative number
    Chat_bad = -3.0 * np.eye(P)
    _, margin = mode_sites(Sigma, lam, Chat_bad, lam_r)
    Mf = np.eye(N * P) + Sq @ (np.kron(K, Chat_bad) + lam_r * np.eye(N * P)) @ Sq
    dense_min = np.linalg.eigvalsh(Mf).min()
    rows.append(
        (
            f"modes: non-normalisable tilt, margin {margin:.3f} = dense lambda_min",
            abs(margin - dense_min) + (0.0 if dense_min < 0 else 1.0),
            1e-12,
        )
    )
    return rows


def check_spatial_stationarity(L: int) -> list[Row]:
    """The solution of (a_K)-(c_K) (reduced, iterated, lifted) is stationary for eq. action-K
    (autograd), with gamma > 0, general K_in, K_l, K_out and singular C0; and the lifted tilts are
    the full-space (b_K), (c_K) at the lifted kernels."""
    p = make_spatial_problem(L, seed=10 + L)
    C, G = sp_solve(p)
    Ct = torch.tensor(np.array(C)).requires_grad_()
    Gt = torch.tensor(np.array(G)).requires_grad_()
    gC, gG = torch.autograd.grad(spatial_action(p, Ct, Gt), [Ct, Gt])

    def sym(M):
        return 0.5 * (M + M.mT)

    def nrm(M):
        return torch.linalg.matrix_norm(M).max().item()

    G_full = sp_tilts(p, C)
    V_n = sp_reduce(p)[2]
    lift_err = max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(G, G_full))
    off_range = max(np.linalg.norm(V_n.T @ M) for M in C) / max(np.linalg.norm(M) for M in C)
    return [
        (f"spatial: dS/dChat = 0 at the solution of (a_K)-(c_K), L={L}, gamma>0, general K_out",
         nrm(sym(gG)) / nrm(Ct.detach()), 1e-12),
        (f"spatial: dS/dC = 0 at the solution (lifted tilts), L={L}",
         nrm(sym(gC)) / nrm(Gt.detach()), 1e-11),
        (f"spatial: lifted null blocks (cK-blocks, bK-blocks) = full-space (b_K),(c_K), L={L}",
         lift_err, 1e-10),
        (f"spatial: every C_l lives on range(C0), L={L}", off_range, 1e-13),
    ]  # fmt: skip


def check_isotropic_limit() -> list[Row]:
    """lambda = 1 (K_l = I), K_in = a I, K_out = mu I: (a_K)-(c_K) are (a)-(c) with Phi0 = a X X^T /
    D_in, alpha -> alpha / mu, c -> c / mu, gamma unchanged; against lin.solve_linear."""
    gen = np.random.default_rng(4)
    rows = []
    for L in (1, 2, 3):
        P, D_in, D_out, N, a, mu = 6, 4, 3, 5, 1.3, 0.7
        X, Y = gen.standard_normal((P, D_in)), 0.5 * gen.standard_normal((P, D_out))
        p = spatial_problem(X, Y, a * np.eye(D_in), [np.eye(N)] * L, mu * np.eye(D_out),
                            s0=1.0, g=1.1, alpha=0.5, lam_r=0.2, c=0.5, gamma=0.3)  # fmt: skip
        C, G = sp_solve(p)
        prob = lin.LinearProblem(
            torch.tensor(input_kernel(X, a * np.eye(D_in))), torch.tensor(Y), L, 1.0, 1.1,
            0.5 / mu, 0.2, 0.5 / mu, gamma=0.3,
        )  # fmt: skip
        pt = solve_quietly(prob)
        err_C = max(rel(torch.tensor(C[l]), pt.Phi[l]) for l in range(L))
        err_G = max(rel(torch.tensor(G[l]), pt.Phi_hat_new[l]) for l in range(L))
        rows.append((f"spatial: lambda = 1, scalar K_in, K_out = solve_linear (C, Chat), L={L}",
                     max(err_C, err_G), 1e-10))  # fmt: skip
    return rows


# The ring of the eq:master rows. A smooth hidden kernel (ell = 3 sites) with a coarse floor
# (min_rel_eig = 0.05) floors 11 of the 16 eigenvalues and moves C by about 3.5e-3, so the two
# spectra of eq. spectrum-source give answers far apart and a swapped rule fails its row.
RING = {"N": 16, "P": 8, "D_in": 4, "beta": 3.0, "r": 0.3, "lam_w": 1.5, "a_in": 1.2, "a_out": 0.8}
RING_ELL, RING_MIN_REL_EIG = 3.0, 0.05
RING_TOL = 1e-12
SWAP_MIN_ERROR = 1e-6  # the swapped rule must miss by at least this (it misses by ~1e-3)


def ring_config(parametrisation: str) -> Config:
    """A one-hidden-layer linear_teacher net on a d = 1 grid ring (`RING`), Gaussian teacher (the
    ansatz-free kernel holds for any teacher); a_in, a_out are the input and output kernel
    amplitudes (the theory's k0 = a_in / lam_w, k1 = a_out / lam_w)."""
    return Config(
        data=DataConfig(
            task="linear_teacher", P=RING["P"], D_in=RING["D_in"], n_latents=2, teacher="gaussian"
        ),
        net=NetConfig(N=RING["N"], L=1, phi="id", init="prior"),
        train=TrainConfig(
            optimizer="sgld", beta=RING["beta"], rate_lambda=RING["r"], weight_lambda=RING["lam_w"]
        ),
        spatial=SpatialConfig(
            d=1,
            box=float(RING["N"]),
            input=PopulationSpec(kernel=KernelSpec(length_scale=0.0, amplitude=RING["a_in"])),
            hidden=PopulationSpec(kernel=KernelSpec(length_scale=RING_ELL, amplitude=1.0)),
            output=PopulationSpec(kernel=KernelSpec(length_scale=0.0, amplitude=RING["a_out"])),
            min_rel_eig=RING_MIN_REL_EIG,
            parametrisation=parametrisation,
        ),
        device="cpu",
        dtype="float64",
    )


def sampled_kernel(pop, parametrisation: str) -> np.ndarray:
    """The kernel the run samples from (eq. spectrum-source): S_floored^2 under the penalty (the
    floored M^{-1}), S^2 = K whitened."""
    S = pop.S_floored if parametrisation == "penalty" else pop.S
    return (S @ S).numpy()


class RingProblem(NamedTuple):
    p: "SpatialProblem"
    cfg: Config
    ds: object  # the dataset of fct.data.make_dataset
    consts: dict
    floored: int  # hidden eigenvalues the rule floors


def ring_problem(parametrisation: str, rule: str) -> RingProblem:
    """The ring run `parametrisation` as a SpatialProblem built with the spectra of `rule`
    (eq. spectrum-source: the right rule is rule = parametrisation), with its config, dataset,
    constants and the number of hidden eigenvalues the rule floors."""
    cfg = ring_config(parametrisation)
    ds = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    D_in, D_out = task_dims(cfg.data)
    spaces = build_spaces(cfg.spatial, m=D_in, N=RING["N"], L=1, n_out=D_out)
    consts = fct.meanfield.network_constants(
        RING["beta"], RING["lam_w"], RING["r"], RING["P"], D_out
    )
    kernels = [sampled_kernel(pop, rule) for pop in (spaces[0].pre, spaces[0].post, spaces[1].post)]
    p = spatial_problem(
        ds.x.numpy(), ds.y.numpy(), kernels[0], [kernels[1]], kernels[2],
        s0=consts["prior_scale"], g=1.0, alpha=consts["alpha"], lam_r=consts["rate_tilt"],
        c=consts["learning_prefactor"], gamma=0.0,
    )  # fmt: skip
    floored = int(spaces[0].post.report.n_floored) if rule == "penalty" else 0
    return RingProblem(p, cfg, ds, consts, floored)


def ring_master_error(parametrisation: str, rule: str) -> tuple[float, int]:
    """max |C + delta I - ansatz_free_kernel| / max |.| for a run with `parametrisation`, the
    spatial solve using the spectrum of `rule`; also the number of hidden eigenvalues the rule
    floors."""
    p, cfg, ds, consts, floored = ring_problem(parametrisation, rule)
    C, _ = sp_solve(p)
    Ct = lt.ansatz_free_kernel(cfg, ds)
    delta = consts["alpha"] / RING["a_out"]
    return np.abs(C[0] + delta * np.eye(RING["P"]) - Ct).max() / np.abs(Ct).max(), floored


def check_ring_master() -> list[Row]:
    """L = 1, gamma = 0, ring (N = 16, P = 8): C + (alpha / a_out) I against
    linear_theory.ansatz_free_kernel (eq:master), with the spectrum each parametrisation samples;
    the swapped rule must fail; and the penalty's law is N(0, M^-1) with M from
    fct.spatial.penalty_matrix, i.e. M S_floored^2 = I."""
    rows = []
    N = RING["N"]
    for param in ("penalty", "whitened"):
        err, floored = ring_master_error(param, param)
        name = (
            f"spatial: L=1, gamma=0 ring = ansatz_free_kernel (eq:master), {param} "
            f"({floored} of {N} hidden eigenvalues floored)"
        )
        rows.append((name, err, RING_TOL))
    for param, swapped in (("penalty", "whitened"), ("whitened", "penalty")):
        err, _ = ring_master_error(param, swapped)
        name = (
            f"spatial: a {param} run solved with the {swapped} spectrum misses "
            f"ansatz_free_kernel by {err:.1e} (must exceed {SWAP_MIN_ERROR:g})"
        )
        rows.append((name, 0.0 if err > SWAP_MIN_ERROR else 1.0, 0.0))
    cfg = ring_config("penalty")
    D_in, D_out = task_dims(cfg.data)
    hidden = build_spaces(cfg.spatial, m=D_in, N=N, L=1, n_out=D_out)[0].post
    M, report = penalty_matrix(hidden.K, RING_MIN_REL_EIG)
    S2 = hidden.S_floored @ hidden.S_floored
    eye = torch.eye(N, dtype=F64)
    rows.append(("spatial: penalty law N(0, M^-1): penalty_matrix(K) S_floored^2 = I",
                 torch.linalg.matrix_norm(M @ S2 - eye).item(), 1e-10))  # fmt: skip
    rows.append(("spatial: Population.M is penalty_matrix(K) (the law the run trains with)",
                 (torch.linalg.matrix_norm(hidden.M - M) / torch.linalg.matrix_norm(M)).item(),
                 1e-14))  # fmt: skip
    rule = np.maximum(np.linalg.eigvalsh(hidden.K.numpy()), report.floor)
    rows.append(("spatial: penalty samples eig(S_floored^2) = max(eig K, floor)",
                 np.abs(np.linalg.eigvalsh(S2.numpy()) - rule).max() / rule.max(), 1e-13))  # fmt: skip
    return rows


def scalar_oracle(p: SpatialProblem, x: np.ndarray, y: np.ndarray, steps: int = 20):
    """eq. scalar-K per data mode k: unknowns (c_{l,k}, h_{l,k}); y[o, k] = (u_k^T y_o)^2. Solved
    with scipy root by continuation from the prior (y, gamma, lam_r scaled by tau = 0 .. 1).
    Returns c (L, P), h (L, P) and phi (L, N, P), the per-(spatial, data)-mode variances."""
    L, D_out = p.L, p.mu.size

    def unpack(v, k, tau):
        cs, hs = v[:L], v[L:]
        lam_r, gam, yk = tau * p.lam_r, tau * p.gamma, tau * y[:, k]
        sig = [p.s0 * x[k]] + [p.s * cl for cl in cs[:-1]]
        return cs, hs, lam_r, gam, yk, sig

    def phi_of(lam, h, sig, lam_r):
        return lam * sig / (1 + (lam * h + lam_r) * lam * sig)

    def residual(v, k, tau):
        cs, hs, lam_r, gam, yk, sig = unpack(v, k, tau)
        ra = [
            cs[l] - np.mean(p.lams[l] * phi_of(p.lams[l], hs[l], sig[l], lam_r)) for l in range(L)
        ]
        rb = []
        for l in range(L - 1):
            lam = p.lams[l + 1]
            t = lam * hs[l + 1] + lam_r
            rb.append(hs[l] - p.s * np.mean(lam * t / (1 + t * lam * sig[l + 1])))
        den = p.alpha + p.mu * cs[-1]
        rc = hs[-1] - np.sum(p.mu * (-2 * p.c * yk / den**2 + gam / D_out / den))
        return np.array(ra + rb + [rc])

    P = x.size
    c_out, h_out, phi_out = np.zeros((L, P)), np.zeros((L, P)), np.zeros((L, p.lams[0].size, P))
    for k in range(P):
        # tau = 0 (y = gamma = lam_r = 0) is solved exactly by the prior: h = 0,
        # c_1 = <lam_1^2> s0 x_k, c_l = <lam_l^2> s c_(l-1)
        v = np.zeros(2 * L)
        v[0] = np.mean(p.lams[0] ** 2) * p.s0 * x[k]
        for l in range(1, L):
            v[l] = np.mean(p.lams[l] ** 2) * p.s * v[l - 1]
        for tau in np.linspace(0, 1, steps + 1)[1:]:
            sol = scipy.optimize.root(residual, v, args=(k, tau), method="hybr", tol=1e-15)
            v = sol.x
        if np.abs(residual(v, k, 1.0)).max() > 1e-12 * max(1.0, np.abs(v).max()):
            raise RuntimeError(f"scalar oracle did not converge for mode {k}")
        cs, hs, lam_r, _, _, sig = unpack(v, k, 1.0)
        c_out[:, k], h_out[:, k] = cs, hs
        if x[k] > 0:
            phi_out[:, :, k] = [phi_of(p.lams[l], hs[l], sig[l], lam_r) for l in range(L)]
    return c_out, h_out, phi_out


def shared_basis_problem(L, gamma, lam_r, y_scale=1.0, seed=5, N=7):
    """C0 = U diag(x) U^T (one x = 0 mode) and targets whose K_out-rotated columns y_o each lie
    along one u_k: the case where everything is diagonal in U (eq. scalar-K)."""
    gen = np.random.default_rng(seed)
    P, D_out = 5, 3
    U, _ = np.linalg.qr(gen.standard_normal((P, P)))
    x = np.array([0.4, 0.9, 1.3, 0.7, 0.0])
    K_out = random_psd(gen, D_out, top=0.8)
    mu, _ = psd_eigh(K_out)
    modes, amps = [1, 2, 4], y_scale * np.array([0.8, 1.1, 0.6])
    Yt = U[:, modes] * amps
    p = SpatialProblem(
        C0=U @ np.diag(x) @ U.T, Yt=Yt, mu=mu, lams=tuple(psd_eigh(random_psd(gen, N))[0]
                                                         for _ in range(L)),
        s0=1.0, s=1.0 * 1.1**2, alpha=0.5, lam_r=lam_r, c=0.5, gamma=gamma,
        Y=Yt, K_out=np.diag(mu),
    )  # fmt: skip
    y = np.zeros((D_out, P))
    y[np.arange(D_out), modes] = amps**2
    return p, U, x, y


def null_mode_tilts(p: SpatialProblem, y_dead: np.ndarray) -> np.ndarray:
    """h_(l,k) of the x_k = 0 modes (eq. scalar-K): h_L = sum_o mu_o (-2c y_ok / alpha^2 +
    gamma / (D_out alpha)), h_l = s <lam_(l+1) (lam_(l+1) h_(l+1) + lam_r)>; (L, n_dead)."""
    h = np.zeros((p.L, y_dead.shape[1]))
    h[-1] = p.mu @ (-2 * p.c * y_dead / p.alpha**2 + p.gamma / (p.mu.size * p.alpha))
    for l in reversed(range(p.L - 1)):
        lam = p.lams[l + 1][:, None]
        h[l] = p.s * np.mean(lam * (lam * h[l + 1] + p.lam_r), axis=0)
    return h


def check_scalar_oracle() -> list[Row]:
    """The matrix solve of (a_K)-(c_K) against the per-mode scalar equations (eq. scalar-K),
    L = 1, 2, 3, gamma > 0, general K_out, different K_l per layer; and at L = 1, gamma = 0 with
    scalar K_in, K_out, the scalar equations against linear_theory.solve_mode (eq:linear-soln,
    the core of predicted_spectra)."""
    rows = []
    for L in (1, 2, 3):
        p, U, x, y = shared_basis_problem(L, gamma=0.3, lam_r=0.2)
        C, G = sp_solve(p)
        c_or, h_or, _ = scalar_oracle(p, x, y)
        Cd = np.array([U.T @ M @ U for M in C])
        Gd = np.array([U.T @ M @ U for M in G])
        off = max(np.abs(M - np.diag(np.diag(M))).max() for M in Cd) / np.abs(Cd).max()
        e_c = np.abs(np.diagonal(Cd, axis1=1, axis2=2) - c_or).max() / np.abs(c_or).max()
        live = x > 0  # the x = 0 mode has c = 0 and the null-block tilt
        e_h = np.abs(np.diagonal(Gd, axis1=1, axis2=2)[:, live] - h_or[:, live]).max()
        dead = ~live
        h_null = null_mode_tilts(p, y[:, dead])  # the closed-form recursion of eq. scalar-K
        h_mat = np.diagonal(Gd, axis1=1, axis2=2)[:, dead]
        e_null = max(np.abs(h_null - h_mat).max(), np.abs(h_or[:, dead] - h_mat).max())
        rows += [
            (f"spatial: C, Chat diagonal in the shared basis, L={L}", off, 1e-12),
            (f"spatial: x_k = 0 null-mode tilts (closed form, oracle) = lifted matrix solve, L={L}",
             e_null / np.abs(h_mat).max(), 1e-12),
            (f"spatial: scalar oracle (scipy root) = matrix solve: c_(l,k), L={L}", e_c, 1e-10),
            (f"spatial: scalar oracle = matrix solve: h_(l,k), L={L}",
             e_h / np.abs(h_or[:, live]).max(), 1e-9),
        ]  # fmt: skip
    # L = 1, gamma = 0, K_out = mu I, K_in scalar: solve_mode with sx2 = s0 x, sY2 = 2c y / mu,
    # delta = alpha / mu, r = lam_r; c_theory = delta + c_k and d_q = phi_q
    p, _, x, y = shared_basis_problem(1, gamma=0.0, lam_r=0.2)
    mu = 0.8
    p = replace(p, mu=np.full(p.mu.size, mu))
    c_or, _, phi_or = scalar_oracle(p, x, y)
    err = 0.0
    for k in np.flatnonzero(x > 0):
        mode = lt.solve_mode(p.lams[0], p.s0 * x[k], 2 * p.c * y[:, k].sum() / mu, 0.0,
                             p.lam_r, p.alpha / mu)  # fmt: skip
        err = max(err, abs(mode.c - (p.alpha / mu + c_or[0, k])) / mode.c,
                  np.abs(mode.d - phi_or[0, :, k]).max() / mode.d.max())  # fmt: skip
    rows.append(("spatial: L=1, gamma=0 scalar oracle = linear_theory.solve_mode (c, d_q)",
                 err, 1e-10))  # fmt: skip
    return rows


def check_reference_K() -> list[Row]:
    """The Y = 0 reference: at lam_r = gamma = 0 every tilt vanishes and C_l = s0 s^(l-1)
    prod_k <lam^2>_k C0, the plain kernel <lam>_l Sigma_l (eq. reference-K); at lam_r, gamma > 0
    it is diagonal in C0's eigenbasis and equals the scalar oracle at y = 0."""
    L = 3
    p = shared_basis_problem(L, gamma=0.0, lam_r=0.0)[0]
    gen = np.random.default_rng(8)
    X = gen.standard_normal((6, 4))
    p = replace(p, C0=input_kernel(X, random_psd(gen, 4)), Yt=np.zeros((6, p.mu.size)))
    C, G = sp_solve(p)
    closed, factor = [], p.s0
    for l in range(L):
        factor *= np.mean(p.lams[l] ** 2) * (p.s if l else 1.0)
        closed.append(factor * p.C0)
    e_C = max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(C, closed))
    e_G = max(np.abs(M).max() for M in G)
    Phi_q, _ = mode_sites(p.s * C[1], p.lams[2], G[2], 0.0)
    plain = Phi_q.mean(0)
    e_plain = np.linalg.norm(plain - np.mean(p.lams[2]) * p.s * C[1]) / np.linalg.norm(plain)
    p2, U2, x2, y2 = shared_basis_problem(L, gamma=0.4, lam_r=0.3)
    p2 = replace(p2, Yt=np.zeros_like(p2.Yt))
    C2, _ = sp_solve(p2)
    c_or, _, _ = scalar_oracle(p2, x2, np.zeros_like(y2))
    e_or = np.abs(np.array([np.diag(U2.T @ M @ U2) for M in C2]) - c_or).max() / np.abs(c_or).max()
    e_comm = max(np.linalg.norm(M @ p2.C0 - p2.C0 @ M) for M in C2) / np.linalg.norm(C2[-1])
    return [
        ("spatial: Y=0, lam_r=gamma=0: C_l = s0 s^(l-1) prod <lam^2> C0 (closed form), L=3",
         e_C, 1e-13),
        ("spatial: Y=0, lam_r=gamma=0: every tilt is 0", e_G, 1e-14),
        ("spatial: Y=0, lam_r=gamma=0: plain kernel = <lam>_l Sigma_l", e_plain, 1e-13),
        ("spatial: Y=0, lam_r, gamma > 0: [C_l, C0] = 0", e_comm, 1e-12),
        ("spatial: Y=0, lam_r, gamma > 0: = scalar oracle at y = 0", e_or, 1e-10),
    ]  # fmt: skip


# ----------------------------------------------------------------------------- the code's spatial solve
# The same problems solved by fct.linear_meanfield (LinearProblem(spatial=SpatialKernels(...)),
# Spectrum.of, OutputKernel.of, input_kernel, spatial_solution), compared with the numpy
# reference above. The constants map as in the note's dictionary: s0 = prior_scale, g = sqrt(s/s0),
# alpha, lam_r = rate_tilt, c = learning_prefactor, gamma, K_l -> Spectrum.of(lams[l]),
# K_out -> OutputKernel.of, K_in -> input_kernel.
CODE_TOL = 1e-10
# At L = 3 on these problems eta = 1 and 0.5 are refused (LinearIterationError) while 0.7 and 0.3
# converge; L = 1, 2 converge at eta = 1. The order is not monotonic in eta, which suggests fragility
# in the acceptance rule (depth is possibly the driver; the spectrum's width is not: lambda_max /
# lambda_min is 3e4 at L = 1, which converges, and 1e2-1e3 per layer at L = 3). The L = 3 rows use
# eta = 0.3; the stationarity rows at L = 1, 2 are also run with the default settings.
CODE_SETTINGS = replace(SETTINGS, eta=0.3)
DEFAULT_SETTINGS = SETTINGS  # eta = 1


def as_f64(a: np.ndarray) -> torch.Tensor:
    """A numpy array as a float64 torch tensor (the dtype the solver requires)."""
    return torch.as_tensor(a, dtype=F64)


def code_problem(p: SpatialProblem) -> lin.LinearProblem:
    """The code's LinearProblem for the reference problem `p` (which keeps the raw Y, K_out and,
    where C0 is built from them, X and K_in). The shared-basis problems carry the pre-rotated Y and
    K_out = diag(mu), so the output rotation is exercised only by the stationarity problems."""
    if p.Y is None or p.K_out is None:
        raise ValueError("code_problem needs the raw Y and K_out of the SpatialProblem")
    if (p.X is None) != (p.K_in is None):
        raise ValueError("code_problem needs X and K_in together, or neither (then C0 is Phi0)")
    Phi0 = as_f64(p.C0) if p.X is None else lin.input_kernel(as_f64(p.X), as_f64(p.K_in))
    kernels = lin.SpatialKernels(
        tuple(lin.Spectrum.of(as_f64(lam)) for lam in p.lams), lin.OutputKernel.of(as_f64(p.K_out))
    )
    return lin.LinearProblem(
        Phi0, as_f64(p.Y), p.L, p.s0, float(np.sqrt(p.s / p.s0)), p.alpha, p.lam_r, p.c, p.gamma,
        spatial=kernels,
    )  # fmt: skip


def code_solve(
    p: SpatialProblem, settings: lin.IterationSettings = CODE_SETTINGS
) -> tuple[lin.Point, lin.SpatialSolution]:
    prob = code_problem(p)
    pt = solve_quietly(prob, settings)
    return pt, lin.spatial_solution(prob, pt)


def plain_kernels(p: SpatialProblem, C, G) -> list[np.ndarray]:
    """The plain kernel Phi_l = (1/N) sum_q Phi_{l,q} (eq. moments-K) at the solution (C, G)."""
    return [mode_sites(sp_prior(p, l, C), p.lams[l], G[l], p.lam_r)[0].mean(0) for l in range(p.L)]


def worst_rel(a, b) -> float:
    return max(np.linalg.norm(x - y) / np.linalg.norm(y) for x, y in zip(a, b))


def check_code_stationarity_problem(L: int) -> list[Row]:
    """The code on check_spatial_stationarity's problem (general K_in, K_l, K_out, singular C0,
    gamma > 0): C = Point.Phi = spatial_solution.C, Chat = Point.Phi_hat_new and the plain Phi
    against the reference."""
    p = make_spatial_problem(L, seed=10 + L)
    C, G = sp_solve(p)
    pt, sol = code_solve(p)
    return [
        (f"code: spatial_solution C = reference C, stationarity problem, L={L}",
         worst_rel(sol.C.numpy(), C), CODE_TOL),
        (f"code: solve_linear Phi (the C order parameter) = reference C, L={L}",
         worst_rel(pt.Phi.numpy(), C), CODE_TOL),
        (f"code: Phi_hat_new = reference Chat, stationarity problem, L={L}",
         worst_rel(pt.Phi_hat_new.numpy(), G), CODE_TOL),
        (f"code: spatial_solution plain Phi = reference (1/N) sum_q Phi_q, L={L}",
         worst_rel(sol.Phi.numpy(), plain_kernels(p, C, G)), CODE_TOL),
    ]  # fmt: skip


def check_code_default_settings(L: int) -> list[Row]:
    """The stationarity problem at L = 1, 2 solved with the default settings (eta = 1): the
    default path reaches the reference's C and Chat."""
    p = make_spatial_problem(L, seed=10 + L)
    C, G = sp_solve(p)
    pt, sol = code_solve(p, DEFAULT_SETTINGS)
    return [
        (f"code: default settings (eta=1) C = reference C, stationarity problem, L={L}",
         worst_rel(sol.C.numpy(), C), CODE_TOL),
        (f"code: default settings (eta=1) Phi_hat_new = reference Chat, L={L}",
         worst_rel(pt.Phi_hat_new.numpy(), G), CODE_TOL),
    ]  # fmt: skip


def check_code_scalar_oracle() -> list[Row]:
    """The code on check_scalar_oracle's shared-basis problems (gamma > 0, one x_k = 0 mode)
    against the scipy-root scalar oracle: c_(l,k), h_(l,k) of the live modes, and the plain
    kernel's diagonal, the mean over q of the oracle's per-mode variances; also the off-diagonal
    part in the U basis (zero) and the plain kernel of the x_k = 0 mode (zero), all normalised by
    the oracle's own scale."""
    rows = []
    for L in (1, 2, 3):
        p, U, x, y = shared_basis_problem(L, gamma=0.3, lam_r=0.2)
        c_or, h_or, phi_or = scalar_oracle(p, x, y)
        pt, sol = code_solve(p)
        live = x > 0
        Cd = np.array([np.diag(U.T @ M @ U) for M in sol.C.numpy()])
        Gd = np.array([np.diag(U.T @ M @ U) for M in pt.Phi_hat_new.numpy()])
        Pd = np.array([np.diag(U.T @ M @ U) for M in sol.Phi.numpy()])
        phi_mean = phi_or.mean(1)
        dead = ~live

        def off_diagonal(Ms):
            return max(np.abs(M - np.diag(np.diag(M))).max() for M in Ms)

        rot = [[U.T @ M @ U for M in A.numpy()] for A in (sol.C, pt.Phi_hat_new, sol.Phi)]
        rows += [
            (f"code: scalar oracle off-diagonal of C, Chat, plain Phi in the U basis = 0, L={L}",
             max(off_diagonal(rot[0]) / np.abs(c_or).max(),
                 off_diagonal(rot[1]) / np.abs(h_or[:, live]).max(),
                 off_diagonal(rot[2]) / np.abs(phi_mean).max()), CODE_TOL),
            (f"code: scalar oracle plain Phi of the x_k = 0 mode is 0, L={L}",
             np.abs(Pd[:, dead]).max() / np.abs(phi_mean).max(), CODE_TOL),
            (f"code: scalar oracle c_(l,k) = spatial_solution C, L={L}",
             np.abs(Cd - c_or).max() / np.abs(c_or).max(), CODE_TOL),
            (f"code: scalar oracle h_(l,k) = Phi_hat_new, live modes, L={L}",
             np.abs(Gd[:, live] - h_or[:, live]).max() / np.abs(h_or[:, live]).max(), CODE_TOL),
            (f"code: scalar oracle mean_q phi_(l,q,k) = spatial_solution plain Phi, L={L}",
             np.abs(Pd[:, live] - phi_mean[:, live]).max() / np.abs(phi_mean[:, live]).max(),
             CODE_TOL),
        ]  # fmt: skip
    return rows


def check_code_ring_master() -> list[Row]:
    """The code on the ring (L = 1, gamma = 0, N = 16, P = 8): C + (alpha / a_out) I against
    linear_theory.ansatz_free_kernel (eq:master), each run solved with its own spectrum."""
    rows = []
    for param in ("penalty", "whitened"):
        p, cfg, ds, consts, floored = ring_problem(param, param)
        _, sol = code_solve(p)
        Ct = lt.ansatz_free_kernel(cfg, ds)
        delta = consts["alpha"] / RING["a_out"]
        err = np.abs(sol.C[0].numpy() + delta * np.eye(RING["P"]) - Ct).max() / np.abs(Ct).max()
        name = (
            f"code: L=1, gamma=0 ring spatial_solution = ansatz_free_kernel (eq:master), "
            f"{param} ({floored} of {RING['N']} hidden eigenvalues floored)"
        )
        rows.append((name, err, RING_TOL))
    return rows


def run_code_spatial() -> list[Row]:
    rows = []
    for L in (1, 2, 3):
        rows += check_code_stationarity_problem(L)
    for L in (1, 2):
        rows += check_code_default_settings(L)
    return rows + check_code_scalar_oracle() + check_code_ring_master()


def run_spatial() -> list[Row]:
    rows = check_spatial_priors() + check_mode_reduction()
    for L in (1, 2, 3):
        rows += check_spatial_stationarity(L)
    rows += check_isotropic_limit() + check_ring_master() + check_scalar_oracle()
    return rows + check_reference_K() + run_code_spatial()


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
    rows += run_spatial()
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
