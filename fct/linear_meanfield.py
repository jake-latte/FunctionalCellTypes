"""The exact mean-field saddle point of a linear network (phi = id): pure computation, no I/O.

With φ = id the single-site density of layer l is N(0, Σ_l) · exp(-½ hᵀT_l h), T_l = Φ̂_l + λ_r I,
a Gaussian, so ln Z_l = -½ ln det(I + T_l Σ_l) exactly and the action of `fct.meanfield`,

    S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] + (γ/2) ln det(αI + Φ_L) - Σ_l ln Z_l,

with Σ_1 = s0 Φ0 (s0 = prior_scale) and Σ_l = s Φ_{l-1} (s = prior_scale · g²), and γ = D_out / N
the weight of the readout determinant term (see `fct.meanfield`), is stationary at

    (a) Φ_l = Σ_l(I + T_l Σ_l)⁻¹ = S(I + S T_l S)⁻¹S,  S = Σ_l^½              (∂S/∂Φ̂_l = 0)
    (b) Φ̂_l = s T_{l+1}(I + Σ_{l+1} T_{l+1})⁻¹ = s (I + T_{l+1} Σ_{l+1})⁻¹ T_{l+1},  l < L
    (c) Φ̂_L = -2c A Y Yᵀ A + γ A,  A = (αI + Φ_L)⁻¹                            (∂S/∂Φ_l = 0)

The density is normalisable iff I + S T_l S ≻ 0; (b) is a linear solve, so no kernel is inverted.

The range basis. Every Σ_l, and so every Φ_l, lives in range(Φ0), of rank r = rank X ≤ D_in.
In an orthonormal basis [V_r V_n] of range(Φ0) and its complement, Σ = [[Σ_r, 0], [0, 0]], and
the range block of (b) is s (I + T_rr Σ_r)⁻¹ T_rr, which depends on the range block T_rr of the
next layer's tilt alone; (a) reads only T_rr too, and A = blockdiag((αI + Φ_r)⁻¹, α⁻¹I) makes the
range block of (c) -2c a aᵀ + γ(αI + Φ_r)⁻¹ with a = (αI + Φ_r)⁻¹ V_rᵀY, and its null block
-2c a_n a_nᵀ + (γ/α) I with a_n = V_nᵀY / α. So the iteration runs on r × r blocks (`reduce`) and
never sees the null blocks, which are huge (about -2c YYᵀ/α² for a small α, multiplied by s per
layer down through (b)) and whose round-off would otherwise leak into the range block. The
result is lifted back (`lift`): Φ = V_r Φ_r V_rᵀ, and Φ̂ with its null blocks from the
closed-form block solution of (b) and (c), which ∂S/∂Φ = 0 defines and no kernel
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
residual: it is taken only while the window holds another (`_acceptable`), and MAX_INF_IN_WINDOW
of them among the last INF_WINDOW accepted sweeps raise (`_check_infinite_residuals`). It
converges when the residual is below linear_tol. η does not grow back after a halving.

Acceleration (settings.accel "anderson", the default; "none" is the damped iteration above
alone). Where the Picard map Φ̂ ↦ G(Φ(Φ̂)) contracts by nearly 1 per sweep (γ near 1 with α far
below the kernels: γA feeds Φ_L back into the last tilt with a gain of about γ(Φ_L/(α + Φ_L))²)
the damped iteration takes thousands of sweeps. A memory of the last depth + 1 iterates Φ̂ and
their residuals G - Φ̂ (all layers stacked, Frobenius inner product) gives the type-II Anderson
iterate (`anderson_extrapolate`); a sweep is first tried there (`anderson_trial`). The iterate is
a combination of symmetric tilts, so symmetric, and the kernels (a) of normalisable tilts are
positive definite by construction, so nothing is projected: the extrapolation is refused when
its tilts are not finite or not normalisable, or when its residual is not finite and below the
current one (`improves`). A refusal restarts the memory at the current point, keeping the
refused point if its residual is finite (`restart`), and the damped sweep is taken instead. The
convergence test is the same for both kinds of sweep: the residual belongs to the point, not to
how it was reached.

Residual and error. linear_tol bounds the residual, not the kernels' error. Near the saddle
point the iteration contracts by some ρ < 1 per sweep, and the error is about
residual / (1 - ρ): at L ≥ 2 with a rate tilt ρ can be 0.9 to 0.999, and the error ten to a
thousand times linear_tol. `Sweep.error_estimate` is residual / (1 - ρ̂), ρ̂ the mean ratio of
successive residuals over the last RESID_WINDOW accepted sweeps (`error_estimate`); NaN before
three sweeps, inf if the residuals did not fall. It assumes one real slow mode and a steady
damping: it is unreliable while η is being halved, when the residuals oscillate (complex
eigenvalues), and at round-off, where the ratios are noise. Under acceleration the residuals
fall faster than ρ per sweep, so their ratios would understate the error; the estimate is then
residual / min |μ| (`picard_amplification`), μ the Ritz values of J - I (J the Jacobian of the
Picard map) on the span of the memory's iterate differences: residual · ||(I - J)⁻¹|| to first
order, residual / (1 - ρ) for one real slow mode. It is a diagnostic, not a bound
(`picard_amplification`).

The learned part. `Sweep.learned` is ||Φ_l - Φ_prior,l|| / ||Φ_l||, the part of the kernels the
data moved, against the saddle point without data Φ_prior: the same iteration at Y = 0
(`reference_saddle`), which is not the starting point Φ(0), since a rate tilt reaches the inner
layers through (b) (at Y = 0, Φ̂_{L-1} = s λ_r (I + λ_r Σ_L)⁻¹ ≠ 0). Its error is
absolute, not relative: the data solve and the Y = 0 solve converge along the same slow
direction, so their errors cancel in the difference only if both stop at the same point of their
convergence (the same sweep, at the same residual); then it is much smaller than the kernels'
error (tested against a per-mode oracle), otherwise it keeps an error of order linear_tol.
Extrapolated sweeps do not converge geometrically, so the cancellation is not guaranteed under
acceleration (with weak data the two accelerated solves take nearly the same path and much of
it survives; tests/test_linear_anderson.py bounds it on one problem). So the learned part is
`learned_resolved` only above `learned_floor(error)`: LEARNED_ERROR_FACTOR times the error
estimates of the two solves added (`solver_error`), and never below the round-off
LEARNED_FLOOR_EPS · eps. At or below it the answer is the saddle point without data to the
precision of the solves, which `solve_linear` warns about (PriorToWorkingPrecisionWarning).
If the Y = 0 solve does not converge, the learned part is
undefined (NaN, `Sweep.prior_converged` False), `reference_saddle` warns
(ReferenceSolveFailedWarning) and the data solve goes on.
"""

import warnings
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
# point can pass through a few such points, but an iteration that keeps returning to them does
# not reach it: MAX_INF_IN_WINDOW of the last INF_WINDOW accepted sweeps raise, counted in the
# window rather than in a row so that alternating ones are caught too
# (`_check_infinite_residuals`; the measurements behind the numbers are in the issue file).
INF_WINDOW = 100
MAX_INF_IN_WINDOW = 50
# Eigenvalues of Φ0 at or below RANK_RTOL · λ_max are its null space. The exact zeros of
# XXᵀ/D_in (P > D_in) come out of eigh at about P · eps · λ_max (1e-14 at P = 100); a direction
# of Φ0 below 1e-12 of the largest is below the round-off of every kernel built on it.
RANK_RTOL = 1e-12
# The learned part ||Φ - Φ_prior|| / ||Φ|| is resolved only above its round-off, LEARNED_FLOOR_EPS ·
# eps. Measured against 50-digit per-mode oracles, its absolute round-off error was at most
# 6.5e-15, about 30 eps, up to L = 5 (learned parts of 3e-16 to 6.5e-15 where the oracle gives
# 1e-20 or less); 100 eps (2.2e-14) leaves a factor of 3 above that. This is a lower bound: the
# solves' own error counts too (LEARNED_ERROR_FACTOR).
LEARNED_FLOOR_EPS = 100.0
# The learned part is resolved only if it exceeds LEARNED_ERROR_FACTOR times the error estimates
# of the data solve and the Y = 0 solve added (`solver_error`): the two solves' errors cancel in
# the difference only when they stop at the same point of a common convergence, which neither
# the damped iteration (different stopping sweeps) nor the Anderson one guarantees, so the sum is
# the most the learned part can be off by. The estimate is between 0.85 and 5.4 times the true
# error on the agreement problems of tests/test_linear_anderson.py (against the per-mode
# oracle), so a learned part ten times the estimate is known to about 10 % (1/k) even where the
# estimate understates by the largest factor seen; a smaller k would call a part resolved that
# the estimate puts within a few multiples of the noise.
LEARNED_ERROR_FACTOR = 10.0
# How a sweep may be accelerated: Anderson extrapolation over the last steps, or not at all (the
# damped Picard iteration alone).
ACCELERATIONS = ("anderson", "none")
# Singular values of the matrix of residual differences at or below ANDERSON_RCOND times its
# largest are dropped from the extrapolation's least-squares fit (and from the Ritz estimate of
# the contraction): near convergence the differences become nearly collinear, and an exactly or
# numerically dependent direction would give unbounded coefficients. The cutoff is deliberately
# loose: a direction above it that is mostly round-off gives a poor extrapolation, which the
# safeguard (`improves`) refuses at the cost of one evaluation.
ANDERSON_RCOND = 1e-10


class PriorToWorkingPrecisionWarning(RuntimeWarning):
    """The data moved the kernels by less than `learned_floor`, the round-off of the learned
    part: the solve is the saddle point without data to working precision."""


class ReferenceSolveFailedWarning(RuntimeWarning):
    """The Y = 0 solve did not converge, so the learned part is undefined (NaN)."""


class LinearIterationError(RuntimeError):
    """The damped iteration did not reach the saddle point: the prior is not normalisable, the
    damping fell below its floor, the sweep cap was reached, or the tilts kept failing to be
    normalisable (`_check_infinite_residuals`). `fct.meanfield` reports it as an
    UnconvergedSolveError."""


class NotNormalisable(ArithmeticError):
    """I + S T S is not positive definite in some layer: the tilted density does not exist.
    `margin` is λ_min(I + S T S) ≤ 0, how far from normalisable it is (for kernels diagonal in a
    basis, `fct.ansatz_meanfield`, the smallest 1 + t σ over the modes)."""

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
    # D_out / N, the weight of the readout determinant term; 0 is the action without it (the
    # N -> infinity limit at fixed D_out). Required, so no caller drops the term by omission.
    gamma: float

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
    """The settings of `_iterate` (SolverConfig's linear_* fields): the residual threshold, the
    starting damping and its floor, the sweep cap, and the acceleration ("anderson" or "none",
    ACCELERATIONS) with the number of past steps its extrapolation combines (`depth`)."""

    tol: float
    eta: float  # the starting damping
    eta_min: float
    max_sweeps: int
    accel: str = "anderson"
    depth: int = 5

    def __post_init__(self) -> None:
        if self.accel not in ACCELERATIONS:
            raise ValueError(f"accel must be one of {ACCELERATIONS}, got {self.accel!r}")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError(f"depth must be an integer >= 1, got {self.depth!r}")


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
    layer it made (for an extrapolated sweep the whole jump from the previous point, divided by
    its mixing β: not a per-damping quantity, and not comparable with a damped sweep's; it is
    still zero exactly at a fixed point); the damping η it was taken with (for an
    extrapolation, its mixing β = η) and how often η was halved before; whether it was an
    Anderson extrapolation; the
    estimate residual / (1 - ρ̂) of the kernels' error (`error_estimate`); and, filled by
    `solve_linear`, the learned part ||Φ_l - Φ_prior,l|| / ||Φ_l|| against the saddle point
    without data, whether it is above `learned_floor`, whether that Y = 0 solve converged
    (if not, the learned part is NaN and never resolved), and the readout determinant term of
    the action at the point (`determinant_term`)."""

    point: Point
    step: np.ndarray  # (L,)
    eta: float
    n_halved: int
    error_estimate: float = float("nan")
    accelerated: bool = False  # an Anderson extrapolation (n_halved 0), not a damped sweep
    learned: np.ndarray | None = None  # (L,)
    learned_resolved: np.ndarray | None = None  # (L,) bool
    prior_converged: bool | None = None
    s_det: float = float("nan")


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
        gamma=prob.gamma,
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
    -2c a aᵀ plus γ A = γ blockdiag((αI + Φ_r)⁻¹, I/α), whose range block G_r already holds and
    whose null block is (γ/α) I. (b) with B = (I + T_rr Σ_r)⁻¹: rr = s B T_rr, rn = s B T_rn,
    nn = s (T_nn - T_nr Σ_r B T_rn), from the next layer's full tilt T."""
    c, s, lam = prob.learning_prefactor, prob.s, prob.rate_tilt
    eye_r = torch.eye(G_r.shape[-1], dtype=F64, device=G_r.device)
    eye_n = torch.eye(basis.V_n.shape[1], dtype=F64, device=G_r.device)
    a_r = torch.linalg.solve(prob.alpha * eye_r + Phi_r[-1], basis.V_r.mT @ prob.Y)
    a_n = basis.Y_n / prob.alpha
    nn_last = _sym(-2.0 * c * a_n @ a_n.mT + (prob.gamma / prob.alpha) * eye_n)
    blocks = [(G_r[-1], -2.0 * c * a_r @ a_n.mT, nn_last)]
    for l in reversed(range(prob.L - 1)):
        rr_next, rn_next, nn_next = blocks[0]
        T_rr, T_rn, T_nn = rr_next + lam * eye_r, rn_next, nn_next + lam * eye_n
        Sigma_r = s * Phi_r[l]
        BT_rn = torch.linalg.solve(eye_r + T_rr @ Sigma_r, T_rn)
        blocks.insert(0, (G_r[l], s * BT_rn, _sym(s * (T_nn - T_rn.mT @ Sigma_r @ BT_rn))))
    return torch.stack([_from_blocks(basis, *b) for b in blocks])


# ----------------------------------------------------------------------------- the equations
def site_kernel(Sigma: torch.Tensor, T: torch.Tensor, layer: int = 0) -> torch.Tensor:
    """(a): ⟨hhᵀ⟩ = S(I + S T S)⁻¹S of N(0, Σ) · exp(-½ hᵀT h), S = Σ^½. NotNormalisable
    (naming `layer` and λ_min(I + S T S)) unless I + S T S ≻ 0, which Cholesky decides."""
    S = _psd_sqrt(Sigma)
    M = _sym(torch.eye(S.shape[0], dtype=S.dtype, device=S.device) + S @ T @ S)
    chol, info = torch.linalg.cholesky_ex(M)
    if info.item() != 0:
        raise NotNormalisable(layer, torch.linalg.eigvalsh(M)[0].item())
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
    """(c): -2c A Y Yᵀ A + γ A, A = (αI + Φ_L)⁻¹."""
    M = prob.alpha * prob.eye + Phi_last
    AY = torch.linalg.solve(M, prob.Y)
    A = torch.linalg.solve(M, prob.eye)
    return _sym(-2.0 * prob.learning_prefactor * AY @ AY.mT + prob.gamma * A)


def determinant_term(gamma: float, alpha: float, Phi_last: torch.Tensor) -> float:
    """(γ/2) ln det(I + Φ_L/α): the readout determinant term of the action, without the
    constant (γ/2) P ln α, so 0 at Φ_L = 0 (and at γ = 0). Φ_L = V_r Φ_r V_rᵀ has the value of
    its range block Φ_r, so it can be evaluated on r × r."""
    eye = torch.eye(Phi_last.shape[-1], dtype=Phi_last.dtype, device=Phi_last.device)
    return 0.5 * gamma * torch.linalg.slogdet(eye + Phi_last / alpha)[1].item()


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
        except NotNormalisable as err:
            resid.append(float("inf"))
            margin = min(margin, err.margin)
        else:
            resid.append(float(_relative_change(Phi_a, Phi[l])))
    return np.array(resid), margin


def solver_error(sweep: Sweep) -> float:
    """The solve's error estimate at `sweep` (`Sweep.error_estimate`; inf if the residuals did
    not fall). Where it is not yet defined (NaN: fewer than three sweeps under "none") the
    sweep's residual: a deliberate, conservative stand-in, not a bound (the error is
    residual / (1 - ρ), which is below the residual for an oscillating mode, ρ < 0); a converged
    solve this short has no rate to estimate from."""
    estimate = sweep.error_estimate
    return float(sweep.point.resid.max()) if np.isnan(estimate) else float(estimate)


def learned_floor(error: float = 0.0) -> float:
    """The smallest learned part that is resolved: LEARNED_ERROR_FACTOR times `error` (the
    error estimates of the data and Y = 0 solves added, see `solver_error`), and never below the
    round-off LEARNED_FLOOR_EPS · eps. inf is fail-safe (nothing is resolved); NaN is a
    ValueError, not a silent round-off-only floor."""
    if np.isnan(error):
        raise ValueError("learned_floor: the solver error is NaN (an unknown error is not zero)")
    return max(LEARNED_FLOOR_EPS * torch.finfo(F64).eps, LEARNED_ERROR_FACTOR * error)


def learned_part(prior: torch.Tensor | None, Phi: torch.Tensor, floor: float) -> dict:
    """The learned part ||Φ_l - Φ_prior,l|| / ||Φ_l|| per layer against `prior`, the kernels of
    the saddle point without data (None if that solve did not converge: NaN, unresolved), and
    whether it is above `floor` (`learned_floor`)."""
    if prior is None:
        nan = np.full(Phi.shape[0], np.nan)
        unresolved = np.zeros(Phi.shape[0], dtype=bool)
        return {"learned": nan, "learned_resolved": unresolved, "prior_converged": False}
    learned = (torch.linalg.matrix_norm(Phi - prior) / torch.linalg.matrix_norm(Phi)).cpu().numpy()
    return {"learned": learned, "learned_resolved": learned > floor, "prior_converged": True}


def error_estimate(resids: Sequence[float]) -> float:
    """residual / (1 - ρ̂) for the residuals of the last accepted sweeps (oldest first), ρ̂ their
    mean ratio (r_n / r_1)^(1/(n-1)): NaN for fewer than three, inf unless they are finite,
    positive and fell. See the module docstring for when it is unreliable."""
    r = np.asarray(resids, dtype=float)
    if len(r) < 3:
        return float("nan")
    if not (np.isfinite(r).all() and (r > 0).all() and r[-1] < r[0]):
        return float("inf")
    rho = (r[-1] / r[0]) ** (1.0 / (len(r) - 1))
    return float(r[-1] / (1.0 - rho))


def evaluate(prob: LinearProblem, Phi_hat: torch.Tensor) -> Point:
    """The point of the tilts Φ̂ (NotNormalisable if some layer's density does not exist)."""
    Phi = kernels(prob, Phi_hat)
    Phi_hat_new = tilts(prob, Phi)
    resid, margin = saddle_residual(prob, Phi, Phi_hat_new)
    return Point(Phi_hat, Phi, Phi_hat_new, resid, margin)


# ----------------------------------------------------------------------------- the iteration
def _acceptable(there: Point, bound: float, tol: float) -> bool:
    """Whether a sweep to `there` is taken, bound the largest residual of the last accepted
    sweeps. A finite residual must be at most max(bound, tol) (below tol a rise is round-off).
    An infinite one (G(Φ) not normalisable) is taken only while the window holds an infinite
    one too (bound = inf): after finite residuals alone it is a step back. How many of them
    the iteration may take is `_check_infinite_residuals`'s business."""
    r = float(there.resid.max())
    return r <= max(bound, tol) if np.isfinite(r) else bound == float("inf")


def _check_infinite_residuals(flags: deque[bool], point: Point, k: int) -> None:
    """LinearIterationError once MAX_INF_IN_WINDOW of the last accepted sweeps (`flags`, True
    for an infinite residual) had tilts G(Φ) that are not normalisable, naming the layers where
    they are not at sweep k."""
    n_inf = sum(flags)
    if n_inf < MAX_INF_IN_WINDOW:
        return
    layers = np.flatnonzero(~np.isfinite(point.resid)).tolist()
    raise LinearIterationError(
        f"exact linear solve: the tilts the kernels imply were not normalisable in {n_inf} "
        f"of the last {len(flags)} sweeps (MAX_INF_IN_WINDOW={MAX_INF_IN_WINDOW}); at sweep {k} "
        f"in layer(s) {layers} (smallest eigenvalue of I + S T S {point.margin:.3g}), so the "
        "iteration from the prior does not reach the saddle point"
    )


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
        except NotNormalisable as err:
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


def _start(prob: LinearProblem) -> Point:
    """The point at Φ̂ = 0; LinearIterationError if it is not normalisable (a negative rate tilt
    can do that)."""
    try:
        return evaluate(prob, torch.zeros_like(prob.Phi0).expand(prob.L, -1, -1).clone())
    except NotNormalisable as err:
        raise LinearIterationError(
            f"exact linear solve: the prior (Phi_hat = 0) is not normalisable in layer "
            f"{err.layer}: I + rate_tilt Sigma is not positive definite "
            f"(rate_tilt={prob.rate_tilt:g})"
        ) from None


# ----------------------------------------------------------------------------- the acceleration
# A past iterate Φ̂ and its fixed-point residual G(Φ(Φ̂)) - Φ̂, both (L, n, n).
Step = tuple[torch.Tensor, torch.Tensor]


def _step_of(point: Point) -> Step:
    """The step of a point for the Anderson memory. LinearIterationError if its residual
    G(Φ) - Φ̂ is not finite: a point with an infinite residual (G(Φ) not normalisable) can be
    accepted, but a NaN or inf in the tilts themselves would reach the SVD and eigenvalue
    routines as a LinAlgError, so it is refused here, at the source."""
    residual = point.Phi_hat_new - point.Phi_hat
    if not torch.isfinite(residual).all():
        raise LinearIterationError(
            "exact linear solve: the fixed-point residual G(Φ) - Φ̂ is not finite (the tilts "
            f"G(Φ) have {(~torch.isfinite(point.Phi_hat_new)).sum().item()} non-finite entries), "
            "so the iteration cannot continue"
        )
    return point.Phi_hat, residual


def _columns(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """The tensors flattened into the columns of one matrix (the Frobenius inner product of the
    stacked layers)."""
    return torch.stack([t.reshape(-1) for t in tensors], dim=1)


def _truncated_svd(M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The thin SVD of M without the singular values at or below ANDERSON_RCOND times the
    largest (with none left when M = 0)."""
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    keep = S > ANDERSON_RCOND * S[0]
    return U[:, keep], S[keep], Vh[keep]


def _differences(memory: Sequence[Step]) -> tuple[torch.Tensor, torch.Tensor]:
    """ΔX and ΔF: the differences of successive iterates and of their residuals, as columns."""
    X = _columns([x for x, _ in memory])
    F = _columns([f for _, f in memory])
    return X.diff(dim=1), F.diff(dim=1)


def anderson_extrapolate(memory: Sequence[Step], beta: float) -> torch.Tensor:
    """The type-II Anderson iterate from the past steps (oldest first, at least two):
    x + β f - (ΔX + β ΔF) θ, θ minimising ||f - ΔF θ|| (truncated SVD, ANDERSON_RCOND), with
    (x, f) the last step. With θ = 0 it is the damped Picard step x + β f. A combination of
    symmetric matrices, so symmetric; whether its kernels exist is for `evaluate` to say."""
    dX, dF = _differences(memory)
    x, f = memory[-1]
    U, S, Vh = _truncated_svd(dF)
    theta = Vh.mT @ ((U.mT @ f.reshape(-1)) / S)
    new = x.reshape(-1) + beta * f.reshape(-1) - (dX + beta * dF) @ theta
    return _sym(new.reshape(x.shape))


def picard_amplification(memory: Sequence[Step]) -> float:
    """1 / min |μ|, μ the Ritz values of J - I on the span of the past iterate differences
    (J the Jacobian of the Picard map Φ̂ ↦ G(Φ(Φ̂)); ΔF ≈ (J - I) ΔX): about ||(I - J)⁻¹||,
    which turns a residual into an error. For a real slow eigenvalue ρ of J it is 1 / (1 - ρ),
    the factor of `error_estimate`, here read from the steps instead of from the residuals'
    rate of fall, which under acceleration is not the Picard map's. ValueError for fewer than
    two steps; NaN if the iterate differences are all zero, inf if some μ is 0.

    Diagnostic only: its one reader is `_iterate`, which stores residual · this as
    `Sweep.error_estimate` (history "exact_error_estimate"), and the learned part's resolution
    (`learned_floor`); no stopping or acceptance decision depends on it. It is not a bound:
    min |μ| can understate ||(I - J)⁻¹||'s true size (so the estimate understates the error) for a
    non-normal J, whose Ritz values on a subspace say little of its smallest singular value of
    I - J, and just after a restart, when the memory spans only the few directions the iteration
    has visited and may miss the slow one."""
    if len(memory) < 2:
        raise ValueError("picard_amplification needs at least two steps in memory")
    dX, dF = _differences(memory)
    U, S, Vh = _truncated_svd(dX)
    if S.numel() == 0:
        return float("nan")
    H = (U.mT @ dF @ Vh.mT) / S  # J - I in the orthonormal basis U of span ΔX
    smallest = np.abs(np.linalg.eigvals(H.cpu().numpy())).min()
    return float("inf") if smallest == 0 else float(1.0 / smallest)


def anderson_trial(prob: LinearProblem, memory: Sequence[Step], eta: float) -> Point | None:
    """The point of the Anderson iterate of `memory` with the mixing β = η, or None when its
    tilts are not finite or their kernels do not exist (not normalisable)."""
    tilts_new = anderson_extrapolate(memory, eta)
    if not torch.isfinite(tilts_new).all():
        return None
    try:
        return evaluate(prob, tilts_new)
    except NotNormalisable:
        return None


def improves(there: Point | None, here: Point) -> bool:
    """Whether an extrapolated point is taken: its residual is finite and below the residual
    at `here` (strictly: unlike a damped sweep, which `_acceptable` judges against a window, an
    extrapolation must make progress at once)."""
    if there is None:
        return False
    r = float(there.resid.max())
    return bool(np.isfinite(r) and r < float(here.resid.max()))


def restart(memory: deque[Step], here: Point, refused: Point | None) -> None:
    """Restart the memory after a refused extrapolation: at `here`, preceded by the refused
    point when it has a finite residual. That point was evaluated anyway, and its step is as
    good a secant of the map as any; without it the memory would hold one difference after
    every refusal, and where the extrapolations keep missing by a little (a contraction close
    to 1) the iteration would never build up more."""
    memory.clear()
    if refused is not None and np.isfinite(refused.resid).all():
        memory.append(_step_of(refused))
    memory.append(_step_of(here))


def _iterate(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
) -> Sweep:
    """The iteration from Φ̂ = 0; returns the last sweep, whose point is converged (on whatever
    block `prob` is). At least one sweep, also when the start is the answer (no data, no rate
    tilt), so the history has the sweep that confirmed it; the first sweep has no accepted
    sweep before it and is judged on normalisability alone.

    With settings.accel "none" every sweep is a `damped_sweep`. With "anderson" a memory holds
    the last settings.depth + 1 steps (iterate and residual); a sweep is first tried as their
    Anderson extrapolation (`anderson_trial`) and taken if it `improves` on the current point;
    otherwise the memory `restart`s and the damped sweep is taken. The first sweep, with one
    step in memory, is a damped one. The error estimate is then residual ·
    `picard_amplification` of the memory, not `error_estimate` of the residuals."""
    here = _start(prob)
    recent: deque[float] = deque(maxlen=RESID_WINDOW)
    infinite: deque[bool] = deque(maxlen=INF_WINDOW)
    eta = settings.eta
    accelerate = settings.accel == "anderson"
    memory: deque[Step] = deque([_step_of(here)], maxlen=settings.depth + 1)
    for k in range(settings.max_sweeps):
        trial = anderson_trial(prob, memory, eta) if accelerate and len(memory) > 1 else None
        if improves(trial, here):
            step = _relative_change(trial.Phi, here.Phi) / eta
            sweep = Sweep(trial, step, eta, 0, accelerated=True)
        else:
            if accelerate and len(memory) > 1:
                restart(memory, here, trial)
            sweep = damped_sweep(prob, here, max(recent, default=float("inf")), eta, settings)
        here, eta = sweep.point, sweep.eta
        recent.append(float(here.resid.max()))
        if accelerate:
            memory.append(_step_of(here))
            estimate = recent[-1] * picard_amplification(memory)
        else:
            estimate = error_estimate(recent)
        sweep = replace(sweep, error_estimate=estimate)
        if on_sweep is not None:
            on_sweep(k, sweep)
        infinite.append(not np.isfinite(recent[-1]))
        _check_infinite_residuals(infinite, here, k)
        if converged(here, settings.tol):
            return sweep
    raise LinearIterationError(
        f"exact linear solve: not converged after linear_max_sweeps={settings.max_sweeps} "
        f"sweeps (residual {here.resid.max():.3g}, kernel change per unit damping "
        f"{sweep.step.max():.3g}, damping {eta:g}; linear_tol={settings.tol:g})"
    )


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
    return replace(sweep, point=point)


@dataclass(frozen=True)
class Reference:
    """The saddle point without data: its kernels (P × P per layer, None if the Y = 0 solve did
    not converge), its sweeps, why it failed ("" if it did not), and its error estimate
    (`solver_error` of its last sweep; NaN only if it failed, ValueError otherwise)."""

    Phi: torch.Tensor | None
    n_sweeps: int
    failure: str = ""
    error: float = float("nan")

    def __post_init__(self) -> None:
        if self.Phi is not None and np.isnan(self.error):
            raise ValueError("a Reference with kernels needs the error estimate of its solve")


def reference_saddle(
    prob: LinearProblem, settings: IterationSettings, log: Callable[[str], object] | None = None
) -> Reference:
    """The same iteration at Y = 0, on the range block, lifted. ReferenceSolveFailedWarning
    (with the reason) if it does not converge; `log` gets a line at its start and end."""
    say = log if log is not None else (lambda _message: None)
    say("Y = 0 reference solve (the saddle point without data, for the learned part)")
    reduced, basis = reduce(replace(prob, Y=torch.zeros_like(prob.Y)))
    n_sweeps = [0]
    try:
        last = _iterate(reduced, settings, lambda k, _sweep: n_sweeps.__setitem__(0, k + 1))
    except LinearIterationError as err:
        warnings.warn(
            f"the Y = 0 reference solve did not converge ({err}); the learned part is undefined",
            ReferenceSolveFailedWarning,
            stacklevel=2,
        )
        say(f"Y = 0 reference solve failed: {err}")
        return Reference(None, n_sweeps[0], str(err))
    say(f"Y = 0 reference solve converged in {n_sweeps[0]} sweeps")
    return Reference(lift_kernels(basis, last.point.Phi), n_sweeps[0], error=solver_error(last))


def _warn_if_unresolved(sweep: Sweep, floor: float) -> None:
    """PriorToWorkingPrecisionWarning if the converged sweep's learned part is at or below
    `floor` in some layer (not if it is undefined: that is warned about by `reference_saddle`)."""
    if sweep.prior_converged and not sweep.learned_resolved.all():
        warnings.warn(
            f"exact linear solve: the data moved the kernels by "
            f"{np.array2string(sweep.learned, precision=2)} (per layer, relative), at or below "
            f"{floor:.2g}, the larger of the round-off and {LEARNED_ERROR_FACTOR:g} times the "
            "solves' error estimate: the solve is the saddle point without data to the "
            "precision of the solves",
            PriorToWorkingPrecisionWarning,
            stacklevel=3,
        )


def solve_linear(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
    reference: Reference | None = None,
) -> Point:
    """Iterate from Φ̂ = 0 to the saddle point on the range block (`reduce`); returns the
    converged point lifted to P × P, whose saddle point is (point.Phi, point.Phi_hat_new).
    `on_sweep(k, sweep)` is called with every accepted sweep k, lifted, with its error estimate
    and its learned part against `reference` (`reference_saddle`, solved here if not given).
    LinearIterationError if Φ̂ = 0 is not normalisable, at the damping floor, after
    settings.max_sweeps sweeps, or when the tilts keep failing to be normalisable
    (`_check_infinite_residuals`). PriorToWorkingPrecisionWarning if the learned part is not
    resolved (at or below `learned_floor` of the two solves' error estimates)."""
    reference = reference_saddle(prob, settings) if reference is None else reference
    reduced, basis = reduce(prob)

    def floor(sweep: Sweep) -> float:
        # without a reference there is no learned part to resolve (NaN, flagged), so no floor
        if reference.Phi is None:
            return float("inf")
        return learned_floor(solver_error(sweep) + reference.error)

    def full(sweep: Sweep) -> Sweep:
        lifted = lift(prob, basis, sweep)
        s_det = determinant_term(prob.gamma, prob.alpha, sweep.point.Phi[-1])  # on r x r
        learned = learned_part(reference.Phi, lifted.point.Phi, floor(sweep))
        return replace(lifted, s_det=s_det, **learned)

    def report(k: int, sweep: Sweep) -> None:
        if on_sweep is not None:
            on_sweep(k, full(sweep))

    final = _iterate(reduced, settings, report)
    last = full(final)
    _warn_if_unresolved(last, floor(final))
    return last.point
