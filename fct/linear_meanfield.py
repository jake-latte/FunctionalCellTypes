"""The exact mean-field saddle point of a linear network (phi = id): pure computation, no I/O.

With φ = id the single-site density of layer l is N(0, Σ_l) · exp(-½ hᵀT_l h), T_l = Φ̂_l + λ_r I,
a Gaussian, so ln Z_l = -½ ln det(I + T_l Σ_l) exactly and the action of `fct.meanfield`,

    S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] - Σ_l ln Z_l,

with Σ_1 = s0 Φ0 (s0 = prior_scale) and Σ_l = s Φ_{l-1} (s = prior_scale · g²), is stationary at

    (a) Φ_l = Σ_l(I + T_l Σ_l)⁻¹ = S(I + S T_l S)⁻¹S,  S = Σ_l^½              (∂S/∂Φ̂_l = 0)
    (b) Φ̂_l = s T_{l+1}(I + Σ_{l+1} T_{l+1})⁻¹ = s (I + T_{l+1} Σ_{l+1})⁻¹ T_{l+1},  l < L
    (c) Φ̂_L = -2c A Y Yᵀ A,  A = (αI + Φ_L)⁻¹                                  (∂S/∂Φ_l = 0)

The square-root form of (a) is finite when Σ_l is singular (P > D_in makes Φ0 singular), and
the density is normalisable iff I + S T_l S ≻ 0. (b) is a linear solve, so no kernel is ever
inverted.

The iteration (`solve_linear`) starts at the prior, Φ̂ = 0 (normalisable for λ_r ≥ 0). At tilts
Φ̂ the kernels Φ(Φ̂) follow from (a), first layer to last, and the tilts G(Φ) from (c) and then
(b), last layer to first, each from the tilt just computed for the layer after it. A sweep
steps Φ̂ ← (1 - η)Φ̂ + η G(Φ(Φ̂)). It is not taken, and η is halved instead, when the new tilts
are not normalisable in some layer or when the kernel change it makes, per unit of η, exceeds
that of the sweep before (and linear_tol).

Convergence is judged at the point (Φ, G(Φ)): (b) and (c) hold there exactly (∂S/∂Φ = 0), and
its residual is max_l ||Φ_l^a - Φ_l|| / ||Φ_l||, Φ_l^a the kernel (a) gives layer l at the tilt
G(Φ)_l and the prior s Φ_{l-1} (∂S/∂Φ̂ = ½(Φ^a - Φ)). This does not shrink with η, unlike the
change a damped sweep makes, and it measures the kernels, which the fixed-point residual of the
tilts does not: at the prior scales of the network constants (s = g²/λ_w in the thousands) the
sweep map of a deep network has an eigenvalue close to 1, along which Φ keeps moving while Φ̂
changes by a part in 1e8 of its norm.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

F64 = torch.float64
# A sweep is judged against the largest residual of this many accepted sweeps before it, not the
# last one alone (a non-monotone line search): where the sweep map has an eigenvalue close to 1
# the residual falls like 1/k with round-off on top, and a rise against the last sweep alone
# rejects every damping down to the floor although the iteration is converging.
RESID_WINDOW = 10


class LinearIterationError(RuntimeError):
    """The damped iteration did not reach the saddle point: the prior is not normalisable, the
    damping fell below its floor, or the sweep cap was reached. `fct.meanfield` reports it as
    an UnconvergedSolveError."""


class _NotNormalisable(ArithmeticError):
    """I + S T S is not positive definite in some layer: the tilted density does not exist."""

    def __init__(self, layer: int):
        super().__init__(layer)
        self.layer = layer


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
    # The orthogonal projector onto range(Φ0), where every Σ_l lives (`range_projector`).
    P_range: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "P_range", range_projector(self.Phi0))

    @property
    def s(self) -> float:
        """The prior scale of every layer after the first: Σ_l = s Φ_{l-1}."""
        return self.prior_scale * self.g**2

    @property
    def eye(self) -> torch.Tensor:
        return torch.eye(self.Phi0.shape[0], dtype=F64, device=self.Phi0.device)


@dataclass(frozen=True)
class IterationSettings:
    tol: float
    eta: float  # the starting damping
    eta_min: float
    max_sweeps: int


@dataclass(frozen=True)
class Point:
    """The kernels Φ = Φ(Φ̂) of the iterate's tilts Φ̂, and the saddle-point candidate
    (Φ, G(Φ)) with its residual per layer (inf in a layer whose density at G(Φ) does not
    exist)."""

    Phi_hat: torch.Tensor  # (L, P, P), the iterate
    Phi: torch.Tensor  # (L, P, P)
    Phi_hat_new: torch.Tensor  # (L, P, P), G(Φ)
    resid: np.ndarray  # (L,)


@dataclass(frozen=True)
class Sweep:
    """An accepted sweep: the point it reached, the kernel change ||ΔΦ_l|| / (η ||Φ_l||) per
    layer it made, the damping η it was taken with and how often η was halved before."""

    point: Point
    step: np.ndarray  # (L,)
    eta: float
    n_halved: int


def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.mT)


def range_projector(Phi0: torch.Tensor) -> torch.Tensor:
    """The orthogonal projector onto range(Φ0); eigenvalues below P · eps · λ_max are its null
    space (Φ0 = XXᵀ/D_in has rank D_in < P when P > D_in)."""
    w, V = torch.linalg.eigh(_sym(Phi0))
    floor = Phi0.shape[0] * torch.finfo(Phi0.dtype).eps * w.abs().max()
    V_r = V[:, w > floor]
    return V_r @ V_r.mT


def site_tilt(prob: "LinearProblem", Phi_hat_l: torch.Tensor) -> torch.Tensor:
    """T_l = Φ̂_l + λ_r I as (a) sees it: projected onto range(Φ0). The rest cannot change a
    kernel (Σ_l lives in that range), and it can be huge (where Φ_L is far below α, (c) is
    about -2c YYᵀ/α²): its round-off would otherwise leak into (a) and floor the residual."""
    P = prob.P_range
    return _sym(P @ (Phi_hat_l + prob.rate_tilt * prob.eye) @ P)


def _psd_sqrt(Sigma: torch.Tensor) -> torch.Tensor:
    """Σ^½ of a positive semidefinite Σ; eigenvalues below zero (round-off of a singular Σ)
    are taken as zero."""
    w, V = torch.linalg.eigh(_sym(Sigma))
    return _sym((V * w.clamp(min=0).sqrt()) @ V.mT)


def site_kernel(Sigma: torch.Tensor, T: torch.Tensor, layer: int = 0) -> torch.Tensor:
    """(a): ⟨hhᵀ⟩ = S(I + S T S)⁻¹S of N(0, Σ) · exp(-½ hᵀT h), S = Σ^½. _NotNormalisable
    (naming `layer`) unless I + S T S ≻ 0, which a Cholesky factorisation decides."""
    S = _psd_sqrt(Sigma)
    M = _sym(torch.eye(S.shape[0], dtype=S.dtype, device=S.device) + S @ T @ S)
    chol, info = torch.linalg.cholesky_ex(M)
    if info.item() != 0:
        raise _NotNormalisable(layer)
    return _sym(S @ torch.cholesky_solve(S, chol))


def prior_cov(prob: LinearProblem, layer: int, Phi: torch.Tensor) -> torch.Tensor:
    """Σ of `layer` (index 0 is the first): s0 Φ0, then s Φ[layer - 1]."""
    return prob.prior_scale * prob.Phi0 if layer == 0 else prob.s * Phi[layer - 1]


def kernels(prob: LinearProblem, Phi_hat: torch.Tensor) -> torch.Tensor:
    """(a) for every layer, first to last (each layer's prior is the kernel before it)."""
    out: list[torch.Tensor] = []
    for l in range(prob.L):
        Sigma = prob.prior_scale * prob.Phi0 if l == 0 else prob.s * out[-1]
        out.append(site_kernel(Sigma, site_tilt(prob, Phi_hat[l]), l))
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


def saddle_residual(prob: LinearProblem, Phi: torch.Tensor, Phi_hat: torch.Tensor) -> np.ndarray:
    """||Φ_l^a - Φ_l|| / ||Φ_l|| per layer, Φ_l^a the kernel (a) gives at the tilt Φ̂_l and the
    prior of the given Φ_{l-1}; inf in a layer where that density does not exist."""

    def layer(l: int) -> float:
        try:
            Phi_a = site_kernel(prior_cov(prob, l, Phi), site_tilt(prob, Phi_hat[l]), l)
        except _NotNormalisable:
            return float("inf")
        return float(_relative_change(Phi_a, Phi[l]))

    return np.array([layer(l) for l in range(prob.L)])


def evaluate(prob: LinearProblem, Phi_hat: torch.Tensor) -> Point:
    """The point of the tilts Φ̂ (_NotNormalisable if some layer's density does not exist)."""
    Phi = kernels(prob, Phi_hat)
    Phi_hat_new = tilts(prob, Phi)
    return Point(Phi_hat, Phi, Phi_hat_new, saddle_residual(prob, Phi, Phi_hat_new))


def damped_sweep(
    prob: LinearProblem, here: Point, resid_before: float, eta: float, settings: IterationSettings
) -> Sweep:
    """One accepted sweep from `here`, halving η until the new tilts are normalisable in every
    layer and the residual is at most max(resid_before, tol) (below tol a rise is round-off);
    resid_before is the largest residual of the last RESID_WINDOW accepted sweeps.
    LinearIterationError once η would fall below settings.eta_min."""
    n_halved, why = 0, ""
    while eta >= settings.eta_min:
        try:
            there = evaluate(prob, here.Phi_hat + eta * (here.Phi_hat_new - here.Phi_hat))
        except _NotNormalisable as err:
            why = f"the tilts were not normalisable in layer {err.layer}"
        else:
            if there.resid.max() <= max(resid_before, settings.tol):
                step = _relative_change(there.Phi, here.Phi) / eta
                return Sweep(there, step, eta, n_halved)
            why = f"the residual rose to {there.resid.max():.3g}"
        eta, n_halved = eta / 2, n_halved + 1
    raise LinearIterationError(
        f"exact linear solve: the damping fell below linear_eta_min={settings.eta_min:g} "
        f"({why}; residual {resid_before:.3g}), so the iteration from the prior did not reach "
        "the saddle point"
    )


def converged(point: Point, tol: float) -> bool:
    return bool(point.resid.max() < tol)


def solve_linear(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
) -> Point:
    """Iterate from the prior to the saddle point; returns the converged point, whose saddle
    point is (point.Phi, point.Phi_hat_new). `on_sweep(k, sweep)` is called after every
    accepted sweep k. LinearIterationError if the prior is not normalisable (a negative rate
    tilt can do that), at the damping floor, or after settings.max_sweeps sweeps."""
    try:
        here = evaluate(prob, torch.zeros_like(prob.Phi0).expand(prob.L, -1, -1).clone())
    except _NotNormalisable as err:
        raise LinearIterationError(
            f"exact linear solve: the prior (Phi_hat = 0) is not normalisable in layer "
            f"{err.layer}: I + rate_tilt Sigma is not positive definite "
            f"(rate_tilt={prob.rate_tilt:g})"
        ) from None
    # At least one sweep, also when the prior is the answer (no data, no rate tilt): the history
    # then has the sweep that confirmed it. The first sweep is judged on normalisability alone:
    # the residual of the prior, where the data have not acted yet, is no reference for it.
    recent: deque[float] = deque(maxlen=RESID_WINDOW)
    eta = settings.eta
    for k in range(settings.max_sweeps):
        sweep = damped_sweep(prob, here, max(recent, default=float("inf")), eta, settings)
        if on_sweep is not None:
            on_sweep(k, sweep)
        here, eta = sweep.point, sweep.eta
        recent.append(float(here.resid.max()))
        if converged(here, settings.tol):
            return here
    raise LinearIterationError(
        f"exact linear solve: not converged after linear_max_sweeps={settings.max_sweeps} "
        f"sweeps (residual {here.resid.max():.3g}, kernel change per unit damping "
        f"{sweep.step.max():.3g}, damping {eta:g}; linear_tol={settings.tol:g})"
    )
