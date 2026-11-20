"""The exact mean-field saddle point of a linear network (phi = id): pure computation, no I/O.

With φ = id the single-site density of layer l is N(0, Σ_l) · exp(-½ hᵀT_l h), T_l = Φ̂_l + λ_r I,
a Gaussian, so ln Z_l = -½ ln det(I + T_l Σ_l) exactly and the action of `fct.meanfield`,

    S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] - Σ_l ln Z_l,

with Σ_1 = s0 Φ0 (s0 = prior_scale) and Σ_l = s Φ_{l-1} (s = prior_scale · g²), is stationary at

    (a) Φ_l = Σ_l(I + T_l Σ_l)⁻¹ = S(I + S T_l S)⁻¹S,  S = Σ_l^½              (∂S/∂Φ̂_l = 0)
    (b) Φ̂_l = s T_{l+1}(I + Σ_{l+1} T_{l+1})⁻¹ = s (I + T_{l+1} Σ_{l+1})⁻¹ T_{l+1},  l < L
    (c) Φ̂_L = -2c A Y Yᵀ A,  A = (αI + Φ_L)⁻¹                                  (∂S/∂Φ_l = 0)

The density is normalisable iff I + S T_l S ≻ 0; (b) is a linear solve, so no kernel is inverted.

The range basis. Every Σ_l, and so every Φ_l, lives in range(Φ0), of rank r = rank X ≤ D_in.
In an orthonormal basis [V_r V_n] of range(Φ0) and its complement, Σ = [[Σ_r, 0], [0, 0]], and
the range block of (b) is s (I + T_rr Σ_r)⁻¹ T_rr, which depends on the range block T_rr of the
next layer's tilt alone; (a) reads only T_rr too, and A = blockdiag((αI + Φ_r)⁻¹, α⁻¹I) makes the
range block of (c) -2c a aᵀ with a = (αI + Φ_r)⁻¹ V_rᵀY. So the iteration runs on r × r blocks
(`reduce`) and never sees the null blocks, which are huge (about -2c YYᵀ/α² for a small α,
multiplied by s per layer down through (b)) and whose round-off would otherwise leak into the
range block. The result is lifted back (`lift`): Φ = V_r Φ_r V_rᵀ, and Φ̂ with its null blocks
from the closed-form block solution of (b) and (c), which ∂S/∂Φ = 0 defines and no kernel
depends on. Eigenvalues of Φ0 at or below RANK_RTOL times the largest are taken as its null space.

The iteration (`solve_linear`) starts at the prior, Φ̂ = 0 (normalisable for λ_r ≥ 0). At tilts
Φ̂ the kernels Φ(Φ̂) follow from (a), first layer to last, and the tilts G(Φ) from (c) and then
(b), last layer to first, each from the tilt just computed for the layer after it (so (b) and
(c) hold at (Φ, G(Φ)) exactly, ∂S/∂Φ = 0 there). The residual of that point is
max_l ||Φ_l^a - Φ_l|| / ||Φ_l||, Φ_l^a the kernel (a) gives layer l at the tilt G(Φ)_l and the
prior s Φ_{l-1} (∂S/∂Φ̂ = ½(Φ^a - Φ)); it does not shrink with the damping. A sweep steps
Φ̂ ← (1 - η)Φ̂ + η G(Φ(Φ̂)). It is not taken, and η is halved instead, when the new tilts are not
normalisable in some layer, or when its residual exceeds both linear_tol and the largest residual
of the last RESID_WINDOW accepted sweeps. A point whose G(Φ) is not normalisable has an infinite
residual: it is taken only while the window holds another (`_acceptable`), and more than
MAX_INF_RUN of them in a row raise. It converges when the residual is below
linear_tol. η does not grow back after a halving.

The residual is relative to ||Φ||. When the data move the kernels by less than its round-off
(the learned part ||Φ - Φ_prior|| / ||Φ|| about 1e-13, say, Φ_prior the kernels at Φ̂ = 0, the
starting point, with the rate tilt but no data), a converged solve is that starting point and
resolves nothing of the learned part: `Sweep.learned` and `Sweep.resid_learned` (the residual
relative to the learned part) say how much of it the tolerance resolves.
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

F64 = torch.float64
# A sweep is judged against the largest residual of this many accepted sweeps before it, not the
# last one alone (a non-monotone line search): where the sweep map has an eigenvalue close to 1
# the residual falls like 1/k with round-off on top, and a rise against the last sweep alone
# rejects every damping down to the floor although the iteration is converging.
RESID_WINDOW = 10
# A point whose tilts G(Φ) are not normalisable has an infinite residual. The path to the saddle
# point can pass through such points (runs of up to 39 sweeps on the synthetic problems of
# tests/test_linear_meanfield.py and its survey), but an iteration that stays there does not
# come back (runs of 600 to 3000 sweeps, then the floor or the cap): more than MAX_INF_RUN
# consecutive sweeps with an infinite residual raise at once.
MAX_INF_RUN = 100
# Eigenvalues of Φ0 at or below RANK_RTOL · λ_max are its null space. The exact zeros of
# XXᵀ/D_in (P > D_in) come out of eigh at about P · eps · λ_max (1e-14 at P = 100); a direction
# of Φ0 below 1e-12 of the largest is below the round-off of every kernel built on it.
RANK_RTOL = 1e-12


class LinearIterationError(RuntimeError):
    """The damped iteration did not reach the saddle point: the prior is not normalisable, the
    damping fell below its floor, or the sweep cap was reached. `fct.meanfield` reports it as
    an UnconvergedSolveError."""


class _NotNormalisable(ArithmeticError):
    """I + S T S is not positive definite in some layer: the tilted density does not exist.
    `margin` is λ_min(I + S T S) ≤ 0, how far from normalisable it is."""

    def __init__(self, layer: int, margin: float):
        super().__init__(layer, margin)
        self.layer, self.margin = layer, margin


@dataclass(frozen=True)
class LinearProblem:
    """The constants of the action (float64): Φ0 = XXᵀ/D_in, the targets, and the scalars."""

    Phi0: torch.Tensor  # (P, P)
    Y: torch.Tensor  # (P, D_out)
    L: int
    prior_scale: float
    g: float
    alpha: float
    rate_tilt: float
    learning_prefactor: float

    @property
    def s(self) -> float:
        """The prior scale of every layer after the first: Σ_l = s Φ_{l-1}."""
        return self.prior_scale * self.g**2

    @property
    def eye(self) -> torch.Tensor:
        return torch.eye(self.Phi0.shape[0], dtype=F64, device=self.Phi0.device)


@dataclass(frozen=True)
class Basis:
    """An orthonormal basis of range(Φ0) (V_r, P × r) and of its complement (V_n, P × (P - r)),
    and the targets in it."""

    V_r: torch.Tensor
    V_n: torch.Tensor
    Y_n: torch.Tensor  # V_nᵀ Y


@dataclass(frozen=True)
class IterationSettings:
    tol: float
    eta: float  # the starting damping
    eta_min: float
    max_sweeps: int


@dataclass(frozen=True)
class Point:
    """The kernels Φ = Φ(Φ̂) of the iterate's tilts Φ̂, and the saddle-point candidate
    (Φ, G(Φ)) with its residual per layer: inf in a layer whose density at G(Φ) does not
    exist, where `margin` (the smallest λ_min(I + S T S) of those layers, else +inf) says
    how far from normalisable it is."""

    Phi_hat: torch.Tensor  # (L, n, n), the iterate
    Phi: torch.Tensor  # (L, n, n)
    Phi_hat_new: torch.Tensor  # (L, n, n), G(Φ)
    resid: np.ndarray  # (L,)
    margin: float = float("inf")


@dataclass(frozen=True)
class Sweep:
    """An accepted sweep: the point it reached; the kernel change ||ΔΦ_l|| / (η ||Φ_l||) per
    layer it made; the damping η it was taken with and how often η was halved before; the
    learned part ||Φ_l - Φ_l^prior|| / ||Φ_l|| (Φ^prior the kernels at Φ̂ = 0: the rate tilt,
    no data) and the residual relative to it, ||Φ_l^a - Φ_l|| / ||Φ_l - Φ_l^prior|| (inf for
    no learned part); `solve_linear` fills the last two."""

    point: Point
    step: np.ndarray  # (L,)
    eta: float
    n_halved: int
    learned: np.ndarray | None = None  # (L,)
    resid_learned: np.ndarray | None = None  # (L,)


def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.mT)


def _psd_sqrt(Sigma: torch.Tensor) -> torch.Tensor:
    """Σ^½ of a positive semidefinite Σ; eigenvalues below zero (round-off) are taken as zero."""
    w, V = torch.linalg.eigh(_sym(Sigma))
    return _sym((V * w.clamp(min=0).sqrt()) @ V.mT)


# ----------------------------------------------------------------------------- the range basis
def range_basis(Phi0: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, Basis]:
    """The eigenvalues of Φ0 above RANK_RTOL · λ_max (Φ0 is diagonal in its range basis) and the
    basis. ValueError for Φ0 = 0 (X = 0), which has no range."""
    w, V = torch.linalg.eigh(_sym(Phi0))
    if w.max() <= 0:
        raise ValueError("Phi0 = X X^T / D_in is zero: the inputs X are all zero")
    keep = w > RANK_RTOL * w.max()
    V_r, V_n = V[:, keep], V[:, ~keep]
    return w[keep], Basis(V_r, V_n, V_n.mT @ Y)


def reduce(prob: LinearProblem) -> tuple[LinearProblem, Basis]:
    """The problem on the range block (r × r), and the basis to lift its solution with."""
    w, basis = range_basis(prob.Phi0, prob.Y)
    reduced = LinearProblem(
        Phi0=torch.diag(w),
        Y=basis.V_r.mT @ prob.Y,
        L=prob.L,
        prior_scale=prob.prior_scale,
        g=prob.g,
        alpha=prob.alpha,
        rate_tilt=prob.rate_tilt,
        learning_prefactor=prob.learning_prefactor,
    )
    return reduced, basis


def _from_blocks(basis: Basis, rr, rn, nn) -> torch.Tensor:
    """V [[rr, rn], [rnᵀ, nn]] Vᵀ with V = [V_r V_n]."""
    V = torch.cat([basis.V_r, basis.V_n], dim=1)
    M = torch.cat([torch.cat([rr, rn], dim=1), torch.cat([rn.mT, nn], dim=1)], dim=0)
    return _sym(V @ M @ V.mT)


def lift_kernels(basis: Basis, Phi_r: torch.Tensor) -> torch.Tensor:
    """V_r Φ_r V_rᵀ per layer."""
    return _sym(basis.V_r @ Phi_r @ basis.V_r.mT)


def lift_tilts(prob: LinearProblem, basis: Basis, Phi_r: torch.Tensor, G_r: torch.Tensor):
    """The full tilts G(Φ) (L, P, P) of the kernels Φ_r, whose range blocks are G_r: (c) and (b)
    in block form. (c): with a_r = (αI + Φ_r)⁻¹ V_rᵀY, a_n = V_nᵀY / α the blocks are
    -2c a aᵀ. (b) with B = (I + T_rr Σ_r)⁻¹: rr = s B T_rr, rn = s B T_rn,
    nn = s (T_nn - T_nr Σ_r B T_rn), from the next layer's full tilt T."""
    c, s, lam = prob.learning_prefactor, prob.s, prob.rate_tilt
    eye_r = torch.eye(G_r.shape[-1], dtype=F64, device=G_r.device)
    eye_n = torch.eye(basis.V_n.shape[1], dtype=F64, device=G_r.device)
    a_r = torch.linalg.solve(prob.alpha * eye_r + Phi_r[-1], basis.V_r.mT @ prob.Y)
    a_n = basis.Y_n / prob.alpha
    blocks = [(G_r[-1], -2.0 * c * a_r @ a_n.mT, _sym(-2.0 * c * a_n @ a_n.mT))]
    for l in reversed(range(prob.L - 1)):
        rr_next, rn_next, nn_next = blocks[0]
        T_rr, T_rn, T_nn = rr_next + lam * eye_r, rn_next, nn_next + lam * eye_n
        Sigma_r = s * Phi_r[l]
        BT_rn = torch.linalg.solve(eye_r + T_rr @ Sigma_r, T_rn)
        blocks.insert(0, (G_r[l], s * BT_rn, _sym(s * (T_nn - T_rn.mT @ Sigma_r @ BT_rn))))
    return torch.stack([_from_blocks(basis, *b) for b in blocks])


# ----------------------------------------------------------------------------- the equations
def site_kernel(Sigma: torch.Tensor, T: torch.Tensor, layer: int = 0) -> torch.Tensor:
    """(a): ⟨hhᵀ⟩ = S(I + S T S)⁻¹S of N(0, Σ) · exp(-½ hᵀT h), S = Σ^½. _NotNormalisable
    (naming `layer` and λ_min(I + S T S)) unless I + S T S ≻ 0, which Cholesky decides."""
    S = _psd_sqrt(Sigma)
    M = _sym(torch.eye(S.shape[0], dtype=S.dtype, device=S.device) + S @ T @ S)
    chol, info = torch.linalg.cholesky_ex(M)
    if info.item() != 0:
        raise _NotNormalisable(layer, torch.linalg.eigvalsh(M)[0].item())
    return _sym(S @ torch.cholesky_solve(S, chol))


def prior_cov(prob: LinearProblem, layer: int, Phi: Sequence[torch.Tensor]) -> torch.Tensor:
    """Σ of `layer` (index 0 is the first): s0 Φ0, then s Φ[layer - 1]."""
    return prob.prior_scale * prob.Phi0 if layer == 0 else prob.s * Phi[layer - 1]


def kernels(prob: LinearProblem, Phi_hat: torch.Tensor) -> torch.Tensor:
    """(a) for every layer, first to last (each layer's prior is the kernel before it)."""
    out: list[torch.Tensor] = []
    for l in range(prob.L):
        T = Phi_hat[l] + prob.rate_tilt * prob.eye
        out.append(site_kernel(prior_cov(prob, l, out), T, l))
    return torch.stack(out)


def last_tilt(prob: LinearProblem, Phi_last: torch.Tensor) -> torch.Tensor:
    """(c): -2c A Y Yᵀ A, A = (αI + Φ_L)⁻¹."""
    AY = torch.linalg.solve(prob.alpha * prob.eye + Phi_last, prob.Y)
    return _sym(-2.0 * prob.learning_prefactor * AY @ AY.mT)


def inner_tilt(
    prob: LinearProblem, Phi_l: torch.Tensor, Phi_hat_next: torch.Tensor
) -> torch.Tensor:
    """(b) for layer l: s (I + T Σ)⁻¹T with the next layer's prior Σ = s Φ_l and tilt
    T = Φ̂_{l+1} + λ_r I."""
    T = Phi_hat_next + prob.rate_tilt * prob.eye
    return _sym(prob.s * torch.linalg.solve(prob.eye + T @ (prob.s * Phi_l), T))


def tilts(prob: LinearProblem, Phi: torch.Tensor) -> torch.Tensor:
    """G(Φ): (c) for the last layer, then (b) back to the first, each from the tilt just
    computed for the layer after it, so that (b) and (c) hold at (Φ, G(Φ)) exactly."""
    out = [last_tilt(prob, Phi[-1])]
    for l in reversed(range(prob.L - 1)):
        out.insert(0, inner_tilt(prob, Phi[l], out[0]))
    return torch.stack(out)


def _relative_change(new: torch.Tensor, ref: torch.Tensor) -> np.ndarray:
    """||new_l - ref_l|| / ||ref_l|| per layer; where ref_l = 0 the plain ||new_l||."""
    norm = torch.linalg.matrix_norm(ref)
    diff = torch.linalg.matrix_norm(new - ref)
    return torch.where(norm > 0, diff / norm.clamp(min=1e-300), diff).cpu().numpy()


def saddle_residual(
    prob: LinearProblem, Phi: torch.Tensor, Phi_hat: torch.Tensor
) -> tuple[np.ndarray, float]:
    """||Φ_l^a - Φ_l|| / ||Φ_l|| per layer, Φ_l^a the kernel (a) gives at the tilt Φ̂_l and the
    prior of the given Φ_{l-1}: inf in a layer where that density does not exist; and the
    smallest λ_min(I + S T S) of those layers (+inf if there are none)."""
    resid, margin = [], float("inf")
    for l in range(prob.L):
        try:
            T = Phi_hat[l] + prob.rate_tilt * prob.eye
            Phi_a = site_kernel(prior_cov(prob, l, Phi), T, l)
        except _NotNormalisable as err:
            resid.append(float("inf"))
            margin = min(margin, err.margin)
        else:
            resid.append(float(_relative_change(Phi_a, Phi[l])))
    return np.array(resid), margin


def learned_part(prior: torch.Tensor, point: Point) -> dict[str, np.ndarray]:
    """learned = ||Φ_l - Φ_l^prior|| / ||Φ_l|| and resid_learned, the residual relative to
    ||Φ_l - Φ_l^prior||, for the kernels `prior` at Φ̂ = 0."""
    norm = torch.linalg.matrix_norm(point.Phi).cpu().numpy()
    learned = torch.linalg.matrix_norm(point.Phi - prior).cpu().numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        resid_learned = np.where(learned > 0, point.resid * norm / learned, np.inf)
    return {"learned": learned / norm, "resid_learned": resid_learned}


def evaluate(prob: LinearProblem, Phi_hat: torch.Tensor) -> Point:
    """The point of the tilts Φ̂ (_NotNormalisable if some layer's density does not exist)."""
    Phi = kernels(prob, Phi_hat)
    Phi_hat_new = tilts(prob, Phi)
    resid, margin = saddle_residual(prob, Phi, Phi_hat_new)
    return Point(Phi_hat, Phi, Phi_hat_new, resid, margin)


# ----------------------------------------------------------------------------- the iteration
def _acceptable(there: Point, bound: float, tol: float) -> bool:
    """Whether a sweep to `there` is taken, bound the largest residual of the last accepted
    sweeps. A finite residual must be at most max(bound, tol) (below tol a rise is round-off).
    An infinite one (G(Φ) not normalisable) is taken only while the window holds an infinite
    one too (bound = inf): after finite residuals alone it is a step back. How long the
    iteration may stay at infinite residuals is MAX_INF_RUN's business (`solve_linear`)."""
    r = float(there.resid.max())
    return r <= max(bound, tol) if np.isfinite(r) else bound == float("inf")


def damped_sweep(
    prob: LinearProblem, here: Point, bound: float, eta: float, settings: IterationSettings
) -> Sweep:
    """One accepted sweep from `here`, halving η until the new tilts are normalisable in every
    layer and `_acceptable` takes the step (bound: the largest residual of the last
    RESID_WINDOW accepted sweeps). LinearIterationError once η would fall below eta_min."""
    n_halved, why = 0, ""
    while eta >= settings.eta_min:
        try:
            there = evaluate(prob, here.Phi_hat + eta * (here.Phi_hat_new - here.Phi_hat))
        except _NotNormalisable as err:
            why = f"the tilts were not normalisable in layer {err.layer}"
        else:
            if _acceptable(there, bound, settings.tol):
                step = _relative_change(there.Phi, here.Phi) / eta
                return Sweep(there, step, eta, n_halved)
            why = f"the residual rose to {there.resid.max():.3g}"
        eta, n_halved = eta / 2, n_halved + 1
    raise LinearIterationError(
        f"exact linear solve: the damping fell below linear_eta_min={settings.eta_min:g} "
        f"({why}; residual {here.resid.max():.3g}), so the iteration from the prior did not "
        "reach the saddle point"
    )


def converged(point: Point, tol: float) -> bool:
    return bool(point.resid.max() < tol)


def lift(prob: LinearProblem, basis: Basis, sweep: Sweep) -> Sweep:
    """The sweep with its point lifted to P × P: Φ and the iterate on the range, G(Φ) in full
    (`lift_tilts`)."""
    p = sweep.point
    point = Point(
        Phi_hat=lift_kernels(basis, p.Phi_hat),
        Phi=lift_kernels(basis, p.Phi),
        Phi_hat_new=lift_tilts(prob, basis, p.Phi, p.Phi_hat_new),
        resid=p.resid,
        margin=p.margin,
    )
    return Sweep(point, sweep.step, sweep.eta, sweep.n_halved, sweep.learned, sweep.resid_learned)


def solve_linear(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
) -> Point:
    """Iterate from the prior to the saddle point on the range block (`reduce`); returns the
    converged point lifted to P × P, whose saddle point is (point.Phi, point.Phi_hat_new).
    `on_sweep(k, sweep)` is called with every accepted sweep k, lifted. LinearIterationError if
    the prior is not normalisable (a negative rate tilt can do that), at the damping floor, or
    after settings.max_sweeps sweeps."""
    reduced, basis = reduce(prob)
    try:
        here = evaluate(reduced, torch.zeros_like(reduced.Phi0).expand(prob.L, -1, -1).clone())
        prior = here.Phi
    except _NotNormalisable as err:
        raise LinearIterationError(
            f"exact linear solve: the prior (Phi_hat = 0) is not normalisable in layer "
            f"{err.layer}: I + rate_tilt Sigma is not positive definite "
            f"(rate_tilt={prob.rate_tilt:g})"
        ) from None
    # At least one sweep, also when the prior is the answer (no data, no rate tilt): the history
    # then has the sweep that confirmed it. The first sweep has no accepted sweep before it, so
    # it is judged on normalisability alone.
    recent: deque[float] = deque(maxlen=RESID_WINDOW)
    eta, inf_run = settings.eta, 0
    for k in range(settings.max_sweeps):
        sweep = damped_sweep(reduced, here, max(recent, default=float("inf")), eta, settings)
        sweep = replace(sweep, **learned_part(prior, sweep.point))
        if on_sweep is not None:
            on_sweep(k, lift(prob, basis, sweep))
        here, eta = sweep.point, sweep.eta
        recent.append(float(here.resid.max()))
        inf_run = 0 if np.isfinite(recent[-1]) else inf_run + 1
        if inf_run > MAX_INF_RUN:
            raise LinearIterationError(
                f"exact linear solve: the tilts the kernels imply were not normalisable for "
                f"{inf_run} consecutive sweeps (MAX_INF_RUN={MAX_INF_RUN}; at sweep {k} the "
                f"smallest eigenvalue of I + S T S was {here.margin:.3g}), so the iteration from "
                "the prior does not reach the saddle point"
            )
        if converged(here, settings.tol):
            return lift(prob, basis, sweep).point
    raise LinearIterationError(
        f"exact linear solve: not converged after linear_max_sweeps={settings.max_sweeps} "
        f"sweeps (residual {here.resid.max():.3g}, kernel change per unit damping "
        f"{sweep.step.max():.3g}, damping {eta:g}; linear_tol={settings.tol:g})"
    )
