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

Spatial kernels (`LinearProblem.spatial`, `SpatialKernels`; None is everything above, unchanged).
The weights of layer l have the prior K_l ⊗ K_{l-1} (post ⊗ pre), so hidden population l has one
symmetric PSD kernel K_l (N × N) with eigenvalues λ_q (`Spectrum`), the input layer K_1 ⊗ K_in and
the readout K_out ⊗ K_L, K_out = U_out diag(μ) U_outᵀ (`OutputKernel`). The order parameter of
layer l is the K-weighted C_l = (1/N)⟨φᵀ K_l φ⟩ (P × P), held in `Point.Phi`; Φ0 is
C_0 = X K_in Xᵀ / D_in (`input_kernel`). In the eigenbasis of K_l the layer's N × P Gaussian (prior
K_l ⊗ Σ_l, tilt K_l ⊗ Ĉ_l + λ_r I) splits into N independent P-dimensional ones, mode q with prior
Σ_{l,q} = λ_q Σ_l and tilt T_{l,q} = λ_q Ĉ_l + λ_r I. The action is

    S = -½ Σ_l Tr C_l Ĉ_l + c Σ_o ỹ_oᵀ A_o ỹ_o + (γ/2D_out) Σ_o ln det(αI + μ_o C_L)
        + (1/2N) Σ_l Σ_q ln det(I + T_{l,q} Σ_{l,q}),    A_o = (αI + μ_o C_L)⁻¹,  ỹ = Y U_out,

(the readout is a Gaussian over the D_out × P outputs of covariance K_out ⊗ C_L/λ_w, so it splits
over the output eigendirections; γ/D_out = 1/N), stationary at

    (a_K) C_l = (1/N) Σ_q λ_q Σ_{l,q}(I + T_{l,q}Σ_{l,q})⁻¹ = (1/N) Σ_q λ_q² S(I + λ_q S T_{l,q} S)⁻¹S
    (b_K) Ĉ_l = (1/N) Σ_q s λ_q (I + T_{l+1,q}Σ_{l+1,q})⁻¹ T_{l+1,q},   l < L
    (c_K) Ĉ_L = Σ_o μ_o [-2c A_o ỹ_o ỹ_oᵀ A_o + (γ/D_out) A_o],

S = Σ_l^½. λ ≡ 1 and μ ≡ 1 are (a), (b), (c). A layer is normalisable iff I + λ_q S T_{l,q} S ≻ 0
for every q (a mode with λ_q = 0 always is). The plain kernel Φ_l = (1/N)⟨φᵀφ⟩ is
(1/N) Σ_q ⟨h̃_q h̃_qᵀ⟩, ⟨h̃_q h̃_qᵀ⟩ = λ_q S(I + λ_q S T_{l,q} S)⁻¹S the second moment of mode q
(`spatial_solution`). The sums over q run over the distinct λ_q, weighted by multiplicity / N:
one eigh of Σ_l per layer, then one batched Cholesky over the distinct λ_q and its inverse, whose
weighted sum is sandwiched by S once (`spatial_kernel`; the plain kernel and the per-mode moments are
computed only by `spatial_solution`). Every
Σ_{l,q} has the range of C_0, so the range block, the lift (with the per-mode sums of (b_K) folded
into r × r matrices, `_spatial_lift_tilts`), the iteration, the acceleration, the error estimate,
the Y = 0 reference and the learned part carry over unchanged; (c_K) is one eigh of C_L, after
which every A_o is diagonal (`spatial_last_tilt`).
"""

import enum
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial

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
# Eigenvalues of a kernel K_l, K_out or K_in with |λ| at or below SPECTRUM_RTOL times the largest
# are round-off of a PSD matrix's zeros and are taken as zero, on either side of zero (eigh returns
# the exact zeros of a smooth kernel at about ±2e-16 λ_max, measured at N = 2048; kept as modes,
# they would only enlarge the batch); one below -SPECTRUM_RTOL λ_max means the kernel is not PSD
# and is refused.
SPECTRUM_RTOL = 1e-12


class PriorToWorkingPrecisionWarning(RuntimeWarning):
    """The data moved the kernels by less than `learned_floor`, the round-off of the learned
    part: the solve is the saddle point without data to working precision."""


class ReferenceSolveFailedWarning(RuntimeWarning):
    """The Y = 0 solve did not converge, so the learned part is undefined (NaN)."""


class IterationFailure(enum.Enum):
    """Why the iteration stopped short of the saddle point (`LinearIterationError.reason`)."""

    # Φ̂ = 0 is not normalisable (a negative rate tilt): no damping changes that
    PRIOR_NOT_NORMALISABLE = "prior not normalisable"
    # η fell below eta_min while the trial tilts were not normalisable
    DAMPING_FLOOR = "damping floor"
    # η fell below eta_min while the trial sweeps raised the residual
    RESIDUAL_ROSE = "residual rose"
    # MAX_INF_IN_WINDOW of the last INF_WINDOW accepted sweeps had non-normalisable tilts G(Φ)
    NOT_NORMALISABLE_WINDOW = "not normalisable in the window"
    # max_sweeps sweeps without converging
    SWEEP_CAP = "sweep cap"
    # the fixed-point residual G(Φ) - Φ̂ was not finite
    NON_FINITE_RESIDUAL = "non-finite residual"


class LinearIterationError(RuntimeError):
    """The damped iteration did not reach the saddle point: the prior is not normalisable, the
    damping fell below its floor (on non-normalisable tilts, or on a rising residual), the sweep
    cap was reached, the tilts kept failing to be normalisable (`_check_infinite_residuals`), or
    the residual was not finite. `reason` (`IterationFailure`) says which, for callers that
    treat them differently (`fct.meanfield.backed_off` retries the spatial solve on the
    non-normalisable and rising-residual kinds alone); the message says it to a person.
    `dampings` holds the dampings a back-off tried before giving up (empty if none did).
    `fct.meanfield` reports it as an UnconvergedSolveError."""

    def __init__(self, message: str, reason: IterationFailure):
        super().__init__(message)
        self.reason = reason
        self.dampings: tuple[float, ...] = ()

    def __reduce__(self):
        # the instance dict carries `dampings` and any `__notes__` through a pickle
        return type(self), (str(self), self.reason), self.__dict__


class NotNormalisable(ArithmeticError):
    """I + S T S is not positive definite in some layer: the tilted density does not exist.
    `margin` is λ_min(I + S T S) ≤ 0, how far from normalisable it is (for kernels diagonal in a
    basis, `fct.ansatz_meanfield`, the smallest 1 + t σ over the modes)."""

    def __init__(self, layer: int, margin: float):
        super().__init__(layer, margin)
        self.layer, self.margin = layer, margin


def _psd_eigvals(w: torch.Tensor, name: str) -> torch.Tensor:
    """The eigenvalues w of a PSD kernel with round-off (|w| ≤ SPECTRUM_RTOL max |w|) set to
    zero; ValueError if they are not finite or some is negative beyond round-off."""
    if not torch.isfinite(w).all():
        raise ValueError(f"{name}: the eigenvalues are not all finite")
    cutoff = SPECTRUM_RTOL * w.abs().max()
    if (w < -cutoff).any():
        raise ValueError(f"{name}: negative eigenvalue {w.min().item():.3g}, not a PSD kernel")
    return torch.where(w.abs() <= cutoff, torch.zeros_like(w), w)


def _check_symmetric(K: torch.Tensor, name: str) -> None:
    """ValueError unless K is a square matrix, symmetric to 1e-12 of its largest entry."""
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"{name}: not a square matrix (shape {tuple(K.shape)})")
    asymmetry = (K - K.mT).abs().max()
    if asymmetry > 1e-12 * K.abs().max():
        raise ValueError(f"{name}: not symmetric (max |K - Kᵀ| = {asymmetry.item():.3g})")


def _check_like(t: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    """ValueError unless t has ref's dtype and device."""
    if t.dtype != ref.dtype or t.device != ref.device:
        raise ValueError(
            f"spatial kernels: {name} is {t.dtype} on {t.device}, but Phi0 is {ref.dtype} on "
            f"{ref.device}; build the spectra on the problem's device and dtype"
        )


@dataclass(frozen=True)
class Spectrum:
    """The spectrum of one hidden population's kernel K_l (N × N): its distinct positive
    eigenvalues λ_k (ascending) and their weights m_k / N (m_k the multiplicity), so that
    (1/N) Σ_q f(λ_q) = Σ_k w_k f(λ_k) for any f with f(0) = 0, which every term of (a_K), (b_K)
    and of the plain kernel is. Build it with `Spectrum.of`."""

    values: torch.Tensor  # (k,)
    weights: torch.Tensor  # (k,)

    def __post_init__(self) -> None:
        v, w = self.values, self.weights
        if v.ndim != 1 or w.shape != v.shape or v.numel() == 0:
            raise ValueError(
                f"spectrum: values and weights must be equal non-empty 1-D tensors, got "
                f"{tuple(v.shape)} and {tuple(w.shape)}"
            )
        if not (torch.isfinite(v).all() and (v > 0).all()):
            raise ValueError("spectrum: the values must be finite and positive (drop zeros)")
        if not ((w > 0).all() and w.sum() <= 1 + 1e-12):
            raise ValueError(
                f"spectrum: the weights (multiplicity / N) must be positive with a sum of at most "
                f"1, got sum {w.sum().item():.6g}"
            )

    @classmethod
    def of(cls, eigenvalues: torch.Tensor) -> "Spectrum":
        """From all N eigenvalues of K_l (with multiplicity). Exactly equal values are grouped
        (values equal only to round-off stay separate: exact, at the cost of a larger batch);
        zeros, and round-off on either side of zero (SPECTRUM_RTOL), are dropped but still count
        in N. ValueError if a value is not finite, negative beyond round-off, or none is
        positive."""
        lam = _psd_eigvals(torch.as_tensor(eigenvalues, dtype=F64).reshape(-1), "hidden kernel")
        values, counts = torch.unique(lam, return_counts=True)
        positive = values > 0
        if not positive.any():
            raise ValueError("hidden kernel: no positive eigenvalue, the layer would be zero")
        return cls(values[positive], counts[positive].to(F64) / lam.numel())


@dataclass(frozen=True)
class OutputKernel:
    """K_out = eigvecs diag(eigvals) eigvecsᵀ (D_out × D_out), the readout's output kernel. Build
    it with `OutputKernel.of`."""

    eigvals: torch.Tensor  # (D_out,) μ_o ≥ 0
    eigvecs: torch.Tensor  # (D_out, D_out) orthonormal columns U_out

    def __post_init__(self) -> None:
        mu, U = self.eigvals, self.eigvecs
        if mu.ndim != 1 or U.shape != (mu.numel(), mu.numel()):
            raise ValueError(
                f"output kernel: eigvals (D_out,) and eigvecs (D_out, D_out) expected, got "
                f"{tuple(mu.shape)} and {tuple(U.shape)}"
            )
        if not (torch.isfinite(mu).all() and (mu >= 0).all()):
            raise ValueError("output kernel: the eigenvalues must be finite and non-negative")
        eye = torch.eye(mu.numel(), dtype=U.dtype, device=U.device)
        if (U.mT @ U - eye).abs().max() > 1e-10:
            raise ValueError("output kernel: the eigenvectors are not orthonormal")

    @classmethod
    def of(cls, K_out: torch.Tensor) -> "OutputKernel":
        """From the matrix; ValueError unless it is symmetric and PSD (to round-off)."""
        K = torch.as_tensor(K_out, dtype=F64)
        _check_symmetric(K, "output kernel")
        mu, U = torch.linalg.eigh(_sym(K))
        return cls(_psd_eigvals(mu, "output kernel"), U)


@dataclass(frozen=True)
class SpatialKernels:
    """The spatial kernels of the network: one `Spectrum` per hidden layer (first to last) and
    the `OutputKernel`. K_in enters through Φ0 alone (`input_kernel`)."""

    hidden: tuple[Spectrum, ...]
    output: OutputKernel


def input_kernel(X: torch.Tensor, K_in: torch.Tensor | None = None) -> torch.Tensor:
    """C_0 = X K_in Xᵀ / D_in (P × P), the input kernel `LinearProblem.Phi0`; K_in = None is the
    identity, XXᵀ / D_in. ValueError unless K_in is symmetric and PSD (to SPECTRUM_RTOL), so that
    no later symmetrisation hides a wrong kernel."""
    if K_in is None:
        return X @ X.mT / X.shape[1]
    _check_symmetric(K_in, "input kernel")
    _psd_eigvals(torch.linalg.eigvalsh(_sym(K_in)), "input kernel")
    return X @ K_in @ X.mT / X.shape[1]


@dataclass(frozen=True)
class LinearProblem:
    """The constants of the action (float64): Φ0 = X K_in Xᵀ/D_in (`input_kernel`), the
    targets, the scalars, and the spatial kernels (None: K_l = I, K_out = I, the isotropic
    network)."""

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
    spatial: SpatialKernels | None = None

    def __post_init__(self) -> None:
        P = self.Y.shape[0]
        if tuple(self.Phi0.shape) != (P, P):
            raise ValueError(
                f"Phi0 must be P x P with P = {P} the rows of Y, got {tuple(self.Phi0.shape)}"
            )
        if self.spatial is None:
            return
        if len(self.spatial.hidden) != self.L:
            raise ValueError(
                f"spatial kernels: one spectrum per hidden layer is needed, got "
                f"{len(self.spatial.hidden)} for L = {self.L}"
            )
        for l, spec in enumerate(self.spatial.hidden):
            _check_like(spec.values, self.Phi0, f"the spectrum of layer {l}")
            _check_like(spec.weights, self.Phi0, f"the weights of layer {l}")
        _check_like(self.spatial.output.eigvals, self.Phi0, "the output kernel")
        _check_like(self.spatial.output.eigvecs, self.Phi0, "the output kernel's eigenvectors")
        if self.spatial.output.eigvals.numel() != self.Y.shape[1]:
            raise ValueError(
                f"spatial kernels: the output kernel is {self.spatial.output.eigvals.numel()} × "
                f"{self.spatial.output.eigvals.numel()} but Y has D_out = {self.Y.shape[1]} columns"
            )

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
    how far from normalisable it is.

    With spatial kernels (`LinearProblem.spatial`) `Phi` is the K-weighted kernel
    C_l = (1/N)⟨φᵀ K_l φ⟩, the order parameter, NOT the plain kernel (1/N)⟨φᵀφ⟩: that one, and
    the per-mode moments, are `spatial_solution`'s."""

    Phi_hat: torch.Tensor  # (L, n, n), the iterate
    Phi: torch.Tensor  # (L, n, n); with spatial kernels the K-weighted C_l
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
    the action at the point (`readout_determinant`). With spatial kernels the residual, the step
    and the learned part are those of the K-weighted C_l (`Point`)."""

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
        spatial=prob.spatial,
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
    nn = s (T_nn - T_nr Σ_r B T_rn), from the next layer's full tilt T. Spatial kernels:
    `_spatial_lift_tilts`."""
    if prob.spatial is not None:
        return _spatial_lift_tilts(prob, basis, Phi_r, G_r)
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


def layer_kernel(
    prob: LinearProblem, layer: int, Sigma: torch.Tensor, Phi_hat_l: torch.Tensor
) -> torch.Tensor:
    """The kernel of `layer` at its prior Σ and tilt Φ̂_l: (a) at T = Φ̂_l + λ_r I, or with
    spatial kernels the K-weighted C_l of (a_K) (`spatial_kernel`). NotNormalisable if the
    layer's density does not exist."""
    if prob.spatial is not None:
        return spatial_kernel(prob, layer, Sigma, Phi_hat_l)
    T = Phi_hat_l + prob.rate_tilt * prob.eye
    return site_kernel(Sigma, T, layer)


def kernels(prob: LinearProblem, Phi_hat: torch.Tensor) -> torch.Tensor:
    """(a) for every layer, first to last (each layer's prior is the kernel before it)."""
    out: list[torch.Tensor] = []
    for l in range(prob.L):
        out.append(layer_kernel(prob, l, prior_cov(prob, l, out), Phi_hat[l]))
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
    computed for the layer after it, so that (b) and (c) hold at (Φ, G(Φ)) exactly. With
    spatial kernels (c_K) and (b_K)."""
    if prob.spatial is not None:
        out = [spatial_last_tilt(prob, Phi[-1])]
        for l in reversed(range(prob.L - 1)):
            out.insert(0, spatial_inner_tilt(prob, l, Phi[l], out[0]))
        return torch.stack(out)
    out = [last_tilt(prob, Phi[-1])]
    for l in reversed(range(prob.L - 1)):
        out.insert(0, inner_tilt(prob, Phi[l], out[0]))
    return torch.stack(out)


# ----------------------------------------------------------------------------- spatial kernels
def _per_mode(spec: Spectrum, power: int) -> torch.Tensor:
    """w_k λ_k^power as a (k, 1, 1) batch of scalars."""
    return (spec.weights * spec.values**power)[:, None, None]


def _mode_matrices(
    Sigma: torch.Tensor, Chat: torch.Tensor, spec: Spectrum, rate_tilt: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """S = Σ^½ and M_k = I + λ_k S T_k S (k, n, n), T_k = λ_k Ĉ + λ_r I, for every distinct λ_k
    of `spec`: the matrices whose positive definiteness is mode k's normalisability."""
    S = _psd_sqrt(Sigma)
    lam = spec.values[:, None, None]
    eye = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
    # λ S T_k S = λ² S Ĉ S + λ λ_r S²: the two n × n products once, not once per mode
    return S, _sym(eye + lam * (lam * (S @ Chat @ S) + rate_tilt * (S @ S)))


def _mode_inverses(
    Sigma: torch.Tensor, Chat: torch.Tensor, spec: Spectrum, rate_tilt: float, layer: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """S = Σ^½ and M_k⁻¹ (k, n, n), M_k = I + λ_k S T_k S with T_k = λ_k Ĉ + λ_r I, for every
    distinct λ_k of `spec`: one eigh (for S), then one Cholesky batched over the modes, which
    decides normalisability: NotNormalisable (naming `layer` and the smallest λ_min(M_k) over the
    modes that fail) unless every mode is normalisable."""
    S, M = _mode_matrices(Sigma, Chat, spec, rate_tilt)
    chol, info = torch.linalg.cholesky_ex(M)
    failed = info != 0
    if failed.any():
        raise NotNormalisable(layer, torch.linalg.eigvalsh(M[failed])[:, 0].min().item())
    return S, torch.cholesky_inverse(chol)


def mode_moments(
    Sigma: torch.Tensor, Chat: torch.Tensor, spec: Spectrum, rate_tilt: float, layer: int = 0
) -> torch.Tensor:
    """⟨h̃_k h̃_kᵀ⟩ = λ_k S M_k⁻¹ S (k, n, n), the second moment of spatial mode k at prior λ_k Σ
    and tilt T_k = λ_k Ĉ + λ_r I (`_mode_inverses`). Off the iteration's path: two batched
    products per mode, which `spatial_kernel` avoids."""
    S, M_inv = _mode_inverses(Sigma, Chat, spec, rate_tilt, layer)
    return _sym(spec.values[:, None, None] * (S @ M_inv @ S))


def spatial_kernel(
    prob: LinearProblem, layer: int, Sigma: torch.Tensor, Chat: torch.Tensor
) -> torch.Tensor:
    """(a_K) for `layer`, the K-weighted C_l = S (Σ_k w_k λ_k² M_k⁻¹) S: the per-mode inverses
    are summed first and sandwiched by S once, so a sweep pays no batched product beyond the
    Cholesky and its inverse."""
    spec = prob.spatial.hidden[layer]
    S, M_inv = _mode_inverses(Sigma, Chat, spec, prob.rate_tilt, layer)
    return _sym(S @ (_per_mode(spec, 2) * M_inv).sum(0) @ S)


def spatial_layer(
    prob: LinearProblem, layer: int, Sigma: torch.Tensor, Chat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(a_K) for `layer` with everything `spatial_solution` reports: the K-weighted
    C_l = Σ_k w_k λ_k ⟨h̃_k h̃_kᵀ⟩, the plain Φ_l = Σ_k w_k ⟨h̃_k h̃_kᵀ⟩, and the per-mode
    moments (`mode_moments`)."""
    spec = prob.spatial.hidden[layer]
    moments = mode_moments(Sigma, Chat, spec, prob.rate_tilt, layer)
    C = _sym((_per_mode(spec, 1) * moments).sum(0))
    return C, _sym((_per_mode(spec, 0) * moments).sum(0)), moments


def _readout_columns(
    C_last: torch.Tensor, Y_out: torch.Tensor, mu: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """With one eigh C_L = V diag(w) Vᵀ every A_o = (αI + μ_o C_L)⁻¹ is V diag(d_o) Vᵀ,
    d_io = 1 / (α + μ_o w_i): returns the columns a_o = A_o ỹ_o (n, D_out) of the rotated targets
    Y_out = Y U_out, d (n, D_out) and V."""
    w, V = torch.linalg.eigh(_sym(C_last))
    d = 1.0 / (alpha + w[:, None] * mu[None, :])
    return V @ (d * (V.mT @ Y_out)), d, V


def spatial_last_tilt(prob: LinearProblem, C_last: torch.Tensor) -> torch.Tensor:
    """(c_K): Σ_o μ_o [-2c A_o ỹ_o ỹ_oᵀ A_o + (γ/D_out) A_o], A_o = (αI + μ_o C_L)⁻¹."""
    out = prob.spatial.output
    mu = out.eigvals
    a, d, V = _readout_columns(C_last, prob.Y @ out.eigvecs, mu, prob.alpha)
    det = (prob.gamma / mu.numel()) * (d * mu).sum(dim=1)
    return _sym(-2.0 * prob.learning_prefactor * (a * mu) @ a.mT + (V * det) @ V.mT)


def readout_predictor(prob: LinearProblem, C_last: torch.Tensor) -> torch.Tensor:
    """The theory's prediction on the solved points (P, D_out), the posterior mean of a readout
    of covariance K_out ⊗ C_L and ridge α: output o of the rotated targets is
    μ_o C_L A_o ỹ_o, rotated back by U_out. Without spatial kernels it is Φ_L (αI + Φ_L)⁻¹ Y."""
    if prob.spatial is None:
        return C_last @ torch.linalg.solve(prob.alpha * prob.eye + C_last, prob.Y)
    out = prob.spatial.output
    a, _, _ = _readout_columns(C_last, prob.Y @ out.eigvecs, out.eigvals, prob.alpha)
    return (C_last @ a * out.eigvals) @ out.eigvecs.mT


def spatial_inner_tilt(
    prob: LinearProblem, layer: int, C_l: torch.Tensor, Chat_next: torch.Tensor
) -> torch.Tensor:
    """(b_K) for `layer` (l < L): Σ_k w_k s λ_k (I + T_k Σ_k)⁻¹T_k over the distinct λ_k of the
    next layer, its prior Σ_k = λ_k s C_l and tilt T_k = λ_k Ĉ_{l+1} + λ_r I: a linear solve
    batched over the modes, as in `inner_tilt`."""
    spec = prob.spatial.hidden[layer + 1]
    lam = spec.values[:, None, None]
    T = lam * Chat_next + prob.rate_tilt * prob.eye
    BT = torch.linalg.solve(prob.eye + T @ (lam * (prob.s * C_l)), T)
    return _sym(prob.s * (_per_mode(spec, 1) * BT).sum(0))


def readout_determinant(prob: LinearProblem, Phi_last: torch.Tensor) -> float:
    """The readout determinant term of the action without its constant: `determinant_term`, or
    with spatial kernels (γ/2D_out) Σ_o ln det(I + μ_o C_L/α), from the eigenvalues of C_L (its
    range block has the same nonzero ones)."""
    if prob.spatial is None:
        return determinant_term(prob.gamma, prob.alpha, Phi_last)
    mu = prob.spatial.output.eigvals
    w = torch.linalg.eigvalsh(_sym(Phi_last)).clamp(min=0)
    logdet = torch.log1p(w[:, None] * mu[None, :] / prob.alpha).sum()
    return 0.5 * prob.gamma / mu.numel() * logdet.item()


def _spatial_lift_tilts(
    prob: LinearProblem, basis: Basis, C_r: torch.Tensor, G_r: torch.Tensor
) -> torch.Tensor:
    """`lift_tilts` for spatial kernels: (c_K) and (b_K) in block form. (c_K): A_o is
    blockdiag((αI + μ_o C_r)⁻¹, I/α), so with a_{r,o} = (αI + μ_o C_r)⁻¹ V_rᵀỹ_o and
    a_{n,o} = V_nᵀỹ_o / α the off-diagonal block is -2c Σ_o μ_o a_{r,o} a_{n,o}ᵀ and the null block
    -2c Σ_o μ_o a_{n,o} a_{n,o}ᵀ + (γ/D_out)(Σ_o μ_o / α) I. (b_K) per mode k, with the blocks G of
    the next layer's tilt, T_k = λ_k G + λ_r I and B_k = (I + T_{k,rr} Σ_{k,r})⁻¹, Σ_{k,r} = λ_k s C_r:
    the blocks of `lift_tilts` weighted by w_k s λ_k, whose sums over k fold into r × r matrices,
        rn = s (Σ_k w_k λ_k² B_k) G_rn,
        nn = s [(Σ_k w_k λ_k²) G_nn + λ_r (Σ_k w_k λ_k) I] - s² G_nr C_r (Σ_k w_k λ_k⁴ B_k) G_rn,
    so no (k, r, P - r) batch is formed."""
    c, s, lam_r = prob.learning_prefactor, prob.s, prob.rate_tilt
    out = prob.spatial.output
    mu = out.eigvals
    eye_r = torch.eye(G_r.shape[-1], dtype=F64, device=G_r.device)
    eye_n = torch.eye(basis.V_n.shape[1], dtype=F64, device=G_r.device)
    a_r, _, _ = _readout_columns(C_r[-1], basis.V_r.mT @ prob.Y @ out.eigvecs, mu, prob.alpha)
    a_n = basis.Y_n @ out.eigvecs / prob.alpha
    det_n = (prob.gamma / mu.numel()) * mu.sum() / prob.alpha
    nn_last = _sym(-2.0 * c * (a_n * mu) @ a_n.mT + det_n * eye_n)
    blocks = [(G_r[-1], -2.0 * c * (a_r * mu) @ a_n.mT, nn_last)]
    for l in reversed(range(prob.L - 1)):
        rr_next, rn_next, nn_next = blocks[0]
        spec = prob.spatial.hidden[l + 1]
        lam = spec.values[:, None, None]
        T_rr = lam * rr_next + lam_r * eye_r
        B = torch.linalg.solve(eye_r + T_rr @ (lam * (s * C_r[l])), eye_r.expand_as(T_rr))
        B2, B4 = (_per_mode(spec, 2) * B).sum(0), (_per_mode(spec, 4) * B).sum(0)
        rn = s * B2 @ rn_next
        w1, w2 = _per_mode(spec, 1).sum(), _per_mode(spec, 2).sum()
        nn = s * (w2 * nn_next + lam_r * w1 * eye_n) - s**2 * rn_next.mT @ C_r[l] @ B4 @ rn_next
        blocks.insert(0, (G_r[l], rn, _sym(nn)))
    return torch.stack([_from_blocks(basis, *b) for b in blocks])


@dataclass(frozen=True)
class ModeMoments:
    """One hidden layer's per-mode second moments ⟨h̃_k h̃_kᵀ⟩ on the range block (`blocks`,
    (k, r, r)), one per distinct eigenvalue λ_k (`values`) of its kernel, with the weights
    multiplicity / N (`weights`); mode k's P × P moment is V_r blocks[k] V_rᵀ."""

    values: torch.Tensor  # (k,)
    weights: torch.Tensor  # (k,)
    blocks: torch.Tensor  # (k, r, r)


@dataclass(frozen=True)
class SpatialSolution:
    """The kernels of a solved problem: the K-weighted C_l (the order parameter,
    `Point.Phi`), the plain Φ_l = (1/N)⟨φᵀφ⟩, both (L, P, P), the range basis V_r (P × r) and
    the per-mode moments of every layer on it."""

    C: torch.Tensor
    Phi: torch.Tensor
    V_r: torch.Tensor
    modes: tuple[ModeMoments, ...]


def _isotropic_kernels(L: int, D_out: int, device: torch.device) -> SpatialKernels:
    """K_l = I and K_out = I: one spatial mode λ = 1 of weight 1 per layer."""
    ones = partial(torch.ones, dtype=F64, device=device)
    unit = Spectrum(ones(1), ones(1))
    eye = torch.eye(D_out, dtype=F64, device=device)
    return SpatialKernels((unit,) * L, OutputKernel(ones(D_out), eye))


def spatial_solution(prob: LinearProblem, point: Point) -> SpatialSolution:
    """C, the plain Φ and the per-mode moments at the kernels of `point` (`solve_linear`'s
    return): (a_K) layer by layer on the range block at the iterate's tilts `point.Phi_hat`, the
    tilts `point.Phi` was computed from, so `C` reproduces it (to round-off: it is summed from the
    per-mode moments, not as `spatial_kernel` sums it). A problem without spatial kernels
    is K_l = I: one mode, and C = Φ."""
    reduced, basis = reduce(prob)
    if reduced.spatial is None:
        reduced = replace(
            reduced, spatial=_isotropic_kernels(prob.L, prob.Y.shape[1], prob.Phi0.device)
        )
    Chat = basis.V_r.mT @ point.Phi_hat @ basis.V_r
    C: list[torch.Tensor] = []
    Phi, modes = [], []
    for l in range(prob.L):
        C_l, Phi_l, moments = spatial_layer(reduced, l, prior_cov(reduced, l, C), Chat[l])
        spec = reduced.spatial.hidden[l]
        C.append(C_l)
        Phi.append(Phi_l)
        modes.append(ModeMoments(spec.values, spec.weights, moments))
    lift = partial(lift_kernels, basis)
    return SpatialSolution(lift(torch.stack(C)), lift(torch.stack(Phi)), basis.V_r, tuple(modes))


def saddle_margins(prob: LinearProblem, point: Point) -> np.ndarray:
    """Per layer, the smallest λ_min(I + λ_q S T_{l,q} S) over the spatial modes at the saddle
    candidate of `point` (prior from point.Phi, tilts G(Φ) = point.Phi_hat_new; without spatial
    kernels the one mode λ = 1, λ_min(I + S T S)), on the range block: how far the candidate is
    from losing normalisability (≤ 0: it has lost it). A diagnostic, off the iteration's path.
    `point` is lifted (P × P), as `solve_linear` and `on_sweep` give it."""
    reduced, basis = reduce(prob)
    if reduced.spatial is None:
        reduced = replace(
            reduced, spatial=_isotropic_kernels(prob.L, prob.Y.shape[1], prob.Phi0.device)
        )
    V = basis.V_r
    Phi, G = V.mT @ point.Phi @ V, V.mT @ point.Phi_hat_new @ V
    margins = []
    for l in range(prob.L):
        spec = reduced.spatial.hidden[l]
        _, M = _mode_matrices(prior_cov(reduced, l, Phi), G[l], spec, prob.rate_tilt)
        margins.append(torch.linalg.eigvalsh(M)[:, 0].min().item())
    return np.array(margins)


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
    smallest λ_min(I + S T S) of those layers (+inf if there are none; with spatial kernels
    the smallest over the failing modes too)."""
    resid, margin = [], float("inf")
    for l in range(prob.L):
        try:
            Phi_a = layer_kernel(prob, l, prior_cov(prob, l, Phi), Phi_hat[l])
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
        "iteration from the prior does not reach the saddle point",
        IterationFailure.NOT_NORMALISABLE_WINDOW,
    )


def damped_sweep(
    prob: LinearProblem, here: Point, bound: float, eta: float, settings: IterationSettings
) -> Sweep:
    """One accepted sweep from `here`, halving η until the new tilts are normalisable in every
    layer and `_acceptable` takes the step (bound: the largest residual of the last
    RESID_WINDOW accepted sweeps). LinearIterationError once η would fall below eta_min."""
    n_halved, why, reason = 0, "", IterationFailure.DAMPING_FLOOR
    while eta >= settings.eta_min:
        try:
            there = evaluate(prob, here.Phi_hat + eta * (here.Phi_hat_new - here.Phi_hat))
        except NotNormalisable as err:
            why = f"the tilts were not normalisable in layer {err.layer}"
            reason = IterationFailure.DAMPING_FLOOR
        else:
            if _acceptable(there, bound, settings.tol):
                step = _relative_change(there.Phi, here.Phi) / eta
                return Sweep(there, step, eta, n_halved)
            why = f"the residual rose to {there.resid.max():.3g}"
            reason = IterationFailure.RESIDUAL_ROSE
        eta, n_halved = eta / 2, n_halved + 1
    raise LinearIterationError(
        f"exact linear solve: the damping fell below linear_eta_min={settings.eta_min:g} "
        f"({why}; residual {here.resid.max():.3g}), so the iteration from the prior did not "
        "reach the saddle point",
        reason,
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
            f"(rate_tilt={prob.rate_tilt:g})",
            IterationFailure.PRIOR_NOT_NORMALISABLE,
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
            "so the iteration cannot continue",
            IterationFailure.NON_FINITE_RESIDUAL,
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


def _warm_start(prob: LinearProblem, start: torch.Tensor) -> Point:
    """The point at the given tilts (L, n, n) on the block `prob` is; ValueError if they are not
    normalisable: a warm start is the caller's choice of tilts, so a bad one is a bad argument,
    not a failure of the iteration."""
    try:
        return evaluate(prob, _sym(start))
    except NotNormalisable as err:
        raise ValueError(
            f"the starting tilts are not normalisable in layer {err.layer} (smallest eigenvalue "
            f"of I + S T S {err.margin:.3g}); start from tilts the problem's prior can carry"
        ) from None


def _iterate(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
    start: torch.Tensor | None = None,
) -> Sweep:
    """The iteration from Φ̂ = 0, or from the tilts `start` (on `prob`'s block; `_warm_start`);
    returns the last sweep, whose point is converged (on whatever block `prob` is). At least one
    sweep, also when the start is the answer (no data, no rate
    tilt), so the history has the sweep that confirmed it; the first sweep has no accepted
    sweep before it and is judged on normalisability alone.

    With settings.accel "none" every sweep is a `damped_sweep`. With "anderson" a memory holds
    the last settings.depth + 1 steps (iterate and residual); a sweep is first tried as their
    Anderson extrapolation (`anderson_trial`) and taken if it `improves` on the current point;
    otherwise the memory `restart`s and the damped sweep is taken. The first sweep, with one
    step in memory, is a damped one. The error estimate is then residual ·
    `picard_amplification` of the memory, not `error_estimate` of the residuals."""
    here = _start(prob) if start is None else _warm_start(prob, start)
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
        f"{sweep.step.max():.3g}, damping {eta:g}; linear_tol={settings.tol:g})",
        IterationFailure.SWEEP_CAP,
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
    not converge), its sweeps, why it failed ("" if it did not, and the `IterationFailure` as
    `reason`), and its error estimate (`solver_error` of its last sweep; NaN only if it failed,
    ValueError otherwise)."""

    Phi: torch.Tensor | None
    n_sweeps: int
    failure: str = ""
    error: float = float("nan")
    reason: IterationFailure | None = None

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
        return Reference(None, n_sweeps[0], str(err), reason=err.reason)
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


def _start_on_range(prob: LinearProblem, basis: Basis, start: torch.Tensor) -> torch.Tensor:
    """The range block V_rᵀ Φ̂ V_r of starting tilts (L, P, P); ValueError for another shape."""
    expected = (prob.L, *prob.Phi0.shape)
    if tuple(start.shape) != expected:
        raise ValueError(f"the starting tilts must be (L, P, P) = {expected}, got {start.shape}")
    return basis.V_r.mT @ start.to(basis.V_r) @ basis.V_r


def solve_linear(
    prob: LinearProblem,
    settings: IterationSettings,
    on_sweep: Callable[[int, Sweep], object] | None = None,
    reference: Reference | None = None,
    start: torch.Tensor | None = None,
) -> Point:
    """Iterate from Φ̂ = 0 (or from the tilts `start`, (L, P, P), e.g. the `Point.Phi_hat` of a
    nearby problem's solve: a warm start, projected onto this problem's range block; ValueError if
    they are not normalisable here) to the saddle point on the range block (`reduce`); returns the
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
        s_det = readout_determinant(prob, sweep.point.Phi[-1])  # on r x r
        learned = learned_part(reference.Phi, lifted.point.Phi, floor(sweep))
        return replace(lifted, s_det=s_det, **learned)

    def report(k: int, sweep: Sweep) -> None:
        if on_sweep is not None:
            on_sweep(k, full(sweep))

    # the cold solve passes no start, so a three-argument stand-in for _iterate (tests patch one)
    # still fits it
    if start is None:
        final = _iterate(reduced, settings, report)
    else:
        final = _iterate(reduced, settings, report, start=_start_on_range(prob, basis, start))
    last = full(final)
    _warn_if_unresolved(last, floor(final))
    return last.point
