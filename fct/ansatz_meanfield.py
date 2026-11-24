"""The ansatz-restricted mean-field saddle point of a linear network (phi = id): every layer's
kernel Φ_l and conjugate Φ̂_l diagonal in one fixed orthonormal basis U. Pure computation, no I/O.

The action is that of `fct.linear_meanfield` (readout gain and determinant term included), on the
same `LinearProblem` (`fct.meanfield.linear_problem` / `config_linear_problem` build it, so the
constants are those of the general solve by construction):

    S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] + (γ/2) ln det(αI + Φ_L) + ½ Σ_l ln det(I + T_l Σ_l),

restricted to Φ_l = U diag(φ_l) Uᵀ, Φ̂_l = U diag(h_l) Uᵀ. Write t_l = h_l + λ_r, σ_1 = s0 x, σ_l
= s φ_{l-1}, x = diag(UᵀΦ0U), y = diag(UᵀYYᵀU). Its gradient in (φ, h) is the diagonal (in U)
of the general gradient, so the restricted stationary point solves, per mode k,

    (a_k) φ_l = σ_l / (1 + t_l σ_l)                                  (∂S/∂h_l = 0)
    (b_k) h_l = s t_{l+1} / (1 + s φ_l t_{l+1}),  l < L               (∂S/∂φ_l = 0)
    (c_k) h_L = -2c y / (α + φ_L)² + γ / (α + φ_L)

which are the general solver's per-mode equations (latex/notes/linear_meanfield_iteration.tex,
Section sec:modes) with y the diagonal of YYᵀ in U, whatever YYᵀ's off-diagonal part. They
decouple mode by mode when U diagonalises Φ0 (`decouples`): the eigenbasis of XXᵀ, the basis the
prior carries. In any other basis (YYᵀ's) layer 1 couples the modes: its prior s0 Φ0 is not
diagonal, and (a) of layer 1 is the diagonal of the general site kernel,
φ_1 = diag(Uᵀ Σ_1 (I + T_1 Σ_1)⁻¹ U), T_1 = U diag(t_1) Uᵀ, evaluated on the range of Φ0
(`first_layer_kernel`); layers 2..L and (b), (c) stay per mode.

When XXᵀ and YYᵀ commute and U is a shared eigenbasis, every iterate of the general solver is
diagonal in U, so the general saddle point is the ansatz's: that is the test of this module. A
shared eigenbasis must resolve degenerate eigenvalues of one matrix by the other (`eigenbasis`):
eigh's basis of a degenerate span is arbitrary.

The "yy" basis is therefore a modelling choice beyond YYᵀ itself: YYᵀ has rank at most D_out, and
its null span is completed by Φ0's eigenvectors there. Another rotation of that span is another
ansatz, and it can move the kernels by tens of percent when range Y is not inside range X (Φ_L by
27-29% on a random problem). When range Y ⊆ range X, as for a linear teacher (both are range Z),
the span carries no kernel and the choice is immaterial.

The iteration (`solve_ansatz`) is that of `fct.linear_meanfield._iterate` on the (L, P) vectors
(φ, h): from h = 0, kernels by (a) first to last, tilts G(φ) by (c) then (b) last to first, the
residual max_l ||φ^a_l - φ_l|| / ||φ_l|| (φ^a the kernels (a) gives at G(φ)), sweeps
h ← (1 - η)h + η G(φ(h)) with η halved on a non-normalisable point or a residual above both tol
and the largest of the last RESID_WINDOW accepted sweeps, the same infinite-residual guard, and
converged below tol. It is never accelerated: `settings.accel` and `settings.depth` are not
read. The same rules from the same start take the same path where the general iteration under
accel "none" stays diagonal, so the two land on the same branch of the per-mode equations (which
for L ≥ 2 need not have one root). The general solve's default Anderson acceleration keeps its
iterates diagonal too (they are combinations of diagonal ones) but takes another path to the
saddle point. A sweep costs O(L P) (plus an r × r Cholesky in layer 1 of a
coupled basis) instead of O(L r³).
"""

import warnings
from collections import deque
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import torch

from fct import linear_meanfield as lin

F64 = torch.float64
# The two bases of the item: the eigenbasis of X Xᵀ (the prior's; Φ0 = X Xᵀ / D_in) and of Y Yᵀ.
BASES = ("xx", "yy")
# Eigenvalues closer than this times the largest are one degenerate span, inside which the basis
# diagonalises the other matrix. Exact degeneracies (an orthonormal teacher's null space, P - K
# zeros) come out of eigh about P eps λ_max apart; distinct eigenvalues of real data are 1e-3 or
# more apart (`fct.linear_theory.min_rel_gap`: 0.47% at its first percentile at P = 256, K = 3).
DEGENERATE_RTOL = 1e-10
# U diagonalises Φ0 when its off-diagonal part in U is at most this times ||Φ0||: the eigenbasis
# of Φ0 leaves round-off of about P eps there.
DECOUPLED_RTOL = 1e-12
# UᵀU = I to this (absolute, elementwise) for U to be accepted as orthonormal.
ORTHONORMAL_ATOL = 1e-10


# ----------------------------------------------------------------------------- the basis
def _sym(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.mT)


def _degenerate_spans(w: torch.Tensor) -> list[slice]:
    """The runs of consecutive eigenvalues (descending) less than DEGENERATE_RTOL · max |w|
    apart."""
    scale = w.abs().max().clamp(min=torch.finfo(w.dtype).tiny)
    breaks = (w[:-1] - w[1:] > DEGENERATE_RTOL * scale).nonzero().flatten().tolist()
    edges = [0, *(b + 1 for b in breaks), len(w)]
    return [slice(a, b) for a, b in pairwise(edges)]


def eigenbasis(A: torch.Tensor, tiebreak: torch.Tensor) -> torch.Tensor:
    """The orthonormal eigenvectors of the symmetric A (columns), by descending eigenvalue, with
    every degenerate span (`DEGENERATE_RTOL`) rotated to diagonalise `tiebreak` inside it (again
    descending). When A and tiebreak commute this is a shared eigenbasis."""
    w, V = torch.linalg.eigh(_sym(A))
    w, V = w.flip(0), V.flip(1)
    columns = []
    for span in _degenerate_spans(w):
        V_c = V[:, span]
        if V_c.shape[1] > 1:
            _, Q = torch.linalg.eigh(_sym(V_c.mT @ tiebreak @ V_c))
            V_c = V_c @ Q.flip(1)
        columns.append(V_c)
    return torch.cat(columns, dim=1)


def refuse_spatial(prob: lin.LinearProblem) -> None:
    """ValueError for a problem with spatial kernels: the ansatz action, its predictor and
    train MSE are the isotropic ones (K_l = I, K_out = I), and would silently ignore them."""
    if prob.spatial is not None:
        raise ValueError(
            "the ansatz solve has no spatial kernels (LinearProblem.spatial is set); solve a "
            "spatial problem with fct.linear_meanfield.solve_linear"
        )


def ansatz_basis(prob: lin.LinearProblem, name: str) -> torch.Tensor:
    """U (P, P) of the named basis: "xx", the eigenbasis of Φ0 = XXᵀ/D_in with ties broken by
    YYᵀ, or "yy", that of YYᵀ with ties broken by Φ0 (`eigenbasis`). ValueError otherwise."""
    YY = prob.Y @ prob.Y.mT
    if name == "xx":
        return eigenbasis(prob.Phi0, YY)
    if name == "yy":
        return eigenbasis(YY, prob.Phi0)
    raise ValueError(f"unknown ansatz basis {name!r}; the bases are {BASES}")


def _check_basis(prob: lin.LinearProblem, U: torch.Tensor) -> None:
    """ValueError unless U is P × P and orthonormal to ORTHONORMAL_ATOL."""
    P = prob.Phi0.shape[0]
    if U.shape != (P, P):
        raise ValueError(f"the basis must be P x P = {P} x {P}, got {tuple(U.shape)}")
    error = (U.mT @ U - prob.eye).abs().max().item()
    if not error <= ORTHONORMAL_ATOL:
        raise ValueError(f"the basis is not orthonormal: max |UᵀU - I| = {error:.3g}")


def decouples(prob: lin.LinearProblem, U: torch.Tensor) -> bool:
    """Whether U diagonalises Φ0 (to DECOUPLED_RTOL), so that every mode solves its own 2L
    equations, layer 1 included."""
    M = U.mT @ prob.Phi0 @ U
    off = M - torch.diag(torch.diagonal(M))
    return bool(off.norm() <= DECOUPLED_RTOL * prob.Phi0.norm())


# ----------------------------------------------------------------------------- the problem in U
@dataclass(frozen=True)
class ModeProblem:
    """The restricted problem in the basis U: the scalars of the action, the targets' diagonal
    y = diag(UᵀYYᵀU), and layer 1's prior: per mode, σ_1 = s0 diag(UᵀΦ0U) with exact zeros off
    the range of Φ0, when U diagonalises Φ0; else W = UᵀV_r and Σ_r = s0 diag(w), Φ0's range
    basis and eigenvalues (`fct.linear_meanfield.range_basis`)."""

    L: int
    s: float
    alpha: float
    c: float
    gamma: float
    lam: float
    y: torch.Tensor  # (P,)
    sigma1: torch.Tensor | None  # (P,), when U diagonalises Φ0
    W: torch.Tensor | None  # (P, r), otherwise
    Sigma_r: torch.Tensor | None  # (r, r)


def mode_problem(prob: lin.LinearProblem, U: torch.Tensor) -> ModeProblem:
    """The problem of `prob` restricted to diagonal kernels in U."""
    _check_basis(prob, U)
    w, basis = lin.range_basis(prob.Phi0, prob.Y)
    sigma1 = W = Sigma_r = None
    if decouples(prob, U):
        x = torch.diagonal(U.mT @ prob.Phi0 @ U)
        # the same null space as the general solve's range basis: round-off zeros are zeros
        sigma1 = torch.where(x > lin.RANK_RTOL * w.max(), prob.prior_scale * x, 0.0)
    else:
        W, Sigma_r = U.mT @ basis.V_r, torch.diag(prob.prior_scale * w)
    return ModeProblem(
        L=prob.L,
        s=prob.s,
        alpha=prob.alpha,
        c=prob.learning_prefactor,
        gamma=prob.gamma,
        lam=prob.rate_tilt,
        y=torch.diagonal(U.mT @ prob.Y @ prob.Y.mT @ U),
        sigma1=sigma1,
        W=W,
        Sigma_r=Sigma_r,
    )


# ----------------------------------------------------------------------------- per-mode equations
def mode_kernel(sigma: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """(a_k): φ = σ / (1 + t σ), per mode."""
    return sigma / (1.0 + t * sigma)


def mode_inner_tilt(s: float, phi_l: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
    """(b_k): h_l = s t_{l+1} / (1 + s φ_l t_{l+1}), per mode."""
    return s * t_next / (1.0 + s * phi_l * t_next)


def mode_last_tilt(
    c: float, gamma: float, alpha: float, y: torch.Tensor, phi_L: torch.Tensor
) -> torch.Tensor:
    """(c_k): h_L = -2c y / (α + φ_L)² + γ / (α + φ_L), per mode."""
    return -2.0 * c * y / (alpha + phi_L) ** 2 + gamma / (alpha + phi_L)


def _checked_mode_kernel(sigma: torch.Tensor, t: torch.Tensor, layer: int) -> torch.Tensor:
    """(a_k), NotNormalisable unless 1 + t σ > 0 in every mode."""
    margin = (1.0 + t * sigma).min().item()
    if not margin > 0:
        raise lin.NotNormalisable(layer, margin)
    return mode_kernel(sigma, t)


def first_layer_kernel(mp: ModeProblem, t1: torch.Tensor) -> torch.Tensor:
    """φ_1 at the tilts t_1 = h_1 + λ_r: (a_k) per mode when U diagonalises Φ0; otherwise the
    diagonal in U of the general site kernel on the range of Φ0,
    diag(W S(I + S T_rr S)⁻¹S Wᵀ), T_rr = Wᵀ diag(t_1) W (`fct.linear_meanfield.site_kernel`).
    NotNormalisable(0, ...) where the density does not exist."""
    if mp.sigma1 is not None:
        return _checked_mode_kernel(mp.sigma1, t1, 0)
    T_rr = mp.W.mT @ (t1[:, None] * mp.W)
    K_r = lin.site_kernel(mp.Sigma_r, T_rr, 0)
    return torch.einsum("kr,rs,ks->k", mp.W, K_r, mp.W)


def layer_kernel(
    mp: ModeProblem, layer: int, t: torch.Tensor, phi_below: torch.Tensor | None
) -> torch.Tensor:
    """(a) of `layer` (0 the first) at tilts t, its prior from the kernel below (unused at 0)."""
    if layer == 0:
        return first_layer_kernel(mp, t)
    return _checked_mode_kernel(mp.s * phi_below, t, layer)


def kernels(mp: ModeProblem, h: torch.Tensor) -> torch.Tensor:
    """φ (L, P) of the tilts h (L, P): (a), first layer to last."""
    out: list[torch.Tensor] = []
    for l in range(mp.L):
        out.append(layer_kernel(mp, l, h[l] + mp.lam, out[-1] if out else None))
    return torch.stack(out)


def tilts(mp: ModeProblem, phi: torch.Tensor) -> torch.Tensor:
    """G(φ) (L, P): (c) for the last layer, then (b) back to the first, each from the tilt just
    computed for the layer after it."""
    out = [mode_last_tilt(mp.c, mp.gamma, mp.alpha, mp.y, phi[-1])]
    for l in reversed(range(mp.L - 1)):
        out.insert(0, mode_inner_tilt(mp.s, phi[l], out[0] + mp.lam))
    return torch.stack(out)


def _relative_change(new: torch.Tensor, ref: torch.Tensor) -> float:
    """||new - ref|| / ||ref||; the plain ||new - ref|| where ref = 0."""
    norm, diff = ref.norm().item(), (new - ref).norm().item()
    return diff / norm if norm > 0 else diff


def residual(mp: ModeProblem, phi: torch.Tensor, h: torch.Tensor) -> tuple[np.ndarray, float]:
    """||φ^a_l - φ_l|| / ||φ_l|| per layer, φ^a_l the kernel (a) gives at the tilt h_l and the
    prior of the given φ_{l-1} (2 ∂S/∂h_l of the restricted action): inf where that density does
    not exist; and the smallest margin of those layers (+inf if none)."""
    resid, margin = [], float("inf")
    for l in range(mp.L):
        try:
            phi_a = layer_kernel(mp, l, h[l] + mp.lam, phi[l - 1] if l else None)
        except lin.NotNormalisable as err:
            resid.append(float("inf"))
            margin = min(margin, err.margin)
        else:
            resid.append(_relative_change(phi_a, phi[l]))
    return np.array(resid), margin


# ----------------------------------------------------------------------------- the iteration
@dataclass(frozen=True)
class _Point:
    """The kernels φ(h) of the iterate's tilts h and the candidate (φ, G(φ)) with its residual."""

    h: torch.Tensor  # (L, P), the iterate
    phi: torch.Tensor  # (L, P)
    h_new: torch.Tensor  # (L, P), G(φ)
    resid: np.ndarray  # (L,)
    margin: float


def _evaluate(mp: ModeProblem, h: torch.Tensor) -> _Point:
    """The point of the tilts h (NotNormalisable if some layer's density does not exist)."""
    phi = kernels(mp, h)
    h_new = tilts(mp, phi)
    resid, margin = residual(mp, phi, h_new)
    return _Point(h, phi, h_new, resid, margin)


def _acceptable(resid_max: float, bound: float, tol: float) -> bool:
    """`fct.linear_meanfield._acceptable`: a finite residual at most max(bound, tol); an infinite
    one only while the window holds one too."""
    return resid_max <= max(bound, tol) if np.isfinite(resid_max) else bound == float("inf")


def _damped_sweep(
    mp: ModeProblem, here: _Point, bound: float, eta: float, settings: lin.IterationSettings
) -> tuple[_Point, float, int]:
    """One accepted sweep from `here`: (point, η, times η was halved before), halving η until the
    new tilts are normalisable and `_acceptable` takes the step. LinearIterationError below
    eta_min."""
    n_halved, why, reason = 0, "", lin.IterationFailure.DAMPING_FLOOR
    while eta >= settings.eta_min:
        try:
            there = _evaluate(mp, here.h + eta * (here.h_new - here.h))
        except lin.NotNormalisable as err:
            why = f"the tilts were not normalisable in layer {err.layer}"
            reason = lin.IterationFailure.DAMPING_FLOOR
        else:
            if _acceptable(float(there.resid.max()), bound, settings.tol):
                return there, eta, n_halved
            why = f"the residual rose to {there.resid.max():.3g}"
            reason = lin.IterationFailure.RESIDUAL_ROSE
        eta, n_halved = eta / 2, n_halved + 1
    raise lin.LinearIterationError(
        f"ansatz solve: the damping fell below eta_min={settings.eta_min:g} ({why}; residual "
        f"{here.resid.max():.3g})",
        reason,
    )


def _start(mp: ModeProblem, P: int) -> _Point:
    """The point at h = 0; LinearIterationError if it is not normalisable."""
    try:
        return _evaluate(mp, torch.zeros(mp.L, P, dtype=F64, device=mp.y.device))
    except lin.NotNormalisable as err:
        raise lin.LinearIterationError(
            f"ansatz solve: the prior (h = 0) is not normalisable in layer {err.layer} "
            f"(rate_tilt={mp.lam:g}, margin {err.margin:.3g})",
            lin.IterationFailure.PRIOR_NOT_NORMALISABLE,
        ) from None


def _check_infinite(flags: deque[bool], k: int) -> None:
    """LinearIterationError once MAX_INF_IN_WINDOW of the last INF_WINDOW accepted sweeps had
    non-normalisable tilts G(φ) (`fct.linear_meanfield._check_infinite_residuals`)."""
    if sum(flags) >= lin.MAX_INF_IN_WINDOW:
        raise lin.LinearIterationError(
            f"ansatz solve: the tilts the kernels imply were not normalisable in {sum(flags)} of "
            f"the last {len(flags)} sweeps (at sweep {k})",
            lin.IterationFailure.NOT_NORMALISABLE_WINDOW,
        )


History = dict[str, list]


def _iterate(mp: ModeProblem, P: int, settings: lin.IterationSettings) -> tuple[_Point, History]:
    """The damped iteration from h = 0 to a point whose residual is below settings.tol, and its
    history (one entry per accepted sweep, at least one)."""
    here = _start(mp, P)
    history: History = {"resid": [], "eta": [], "n_halved": [], "error_estimate": []}
    recent: deque[float] = deque(maxlen=lin.RESID_WINDOW)
    infinite: deque[bool] = deque(maxlen=lin.INF_WINDOW)
    eta = settings.eta
    for k in range(settings.max_sweeps):
        here, eta, n_halved = _damped_sweep(mp, here, max(recent, default=np.inf), eta, settings)
        recent.append(float(here.resid.max()))
        for key, value in [("resid", here.resid.copy()), ("eta", eta), ("n_halved", n_halved),
                           ("error_estimate", lin.error_estimate(recent))]:  # fmt: skip
            history[key].append(value)
        infinite.append(not np.isfinite(recent[-1]))
        _check_infinite(infinite, k)
        if recent[-1] < settings.tol:
            return here, history
    raise lin.LinearIterationError(
        f"ansatz solve: not converged after max_sweeps={settings.max_sweeps} sweeps (residual "
        f"{here.resid.max():.3g}, damping {eta:g}, tol={settings.tol:g})",
        lin.IterationFailure.SWEEP_CAP,
    )


# ----------------------------------------------------------------------------- the solve
@dataclass(frozen=True)
class AnsatzResult:
    """The restricted saddle point of `problem` in the basis U (columns are the modes): the
    per-layer per-mode kernels φ (L, P) and tilts h = G(φ) (L, P), whether the modes decouple
    (U diagonalises Φ0), and the history of the iteration (per accepted sweep: the residual per
    layer, η, how often η was halved before, the error estimate residual / (1 - ρ̂))."""

    problem: lin.LinearProblem
    U: torch.Tensor
    phi: torch.Tensor
    h: torch.Tensor
    decoupled: bool
    history: History

    @property
    def Phi(self) -> torch.Tensor:
        """Φ_l = U diag(φ_l) Uᵀ, (L, P, P)."""
        return _sym((self.U * self.phi[:, None, :]) @ self.U.mT)

    @property
    def Phi_hat(self) -> torch.Tensor:
        """Φ̂_l = U diag(h_l) Uᵀ, (L, P, P)."""
        return _sym((self.U * self.h[:, None, :]) @ self.U.mT)

    @property
    def n_sweeps(self) -> int:
        return len(self.history["resid"])


def solve_ansatz(
    prob: lin.LinearProblem, U: torch.Tensor, settings: lin.IterationSettings
) -> AnsatzResult:
    """The stationary point of the action of `prob` restricted to kernels and conjugates diagonal
    in U (P × P, orthonormal: ValueError otherwise), by the damped iteration from the prior (see
    the module docstring) with `settings` (`fct.meanfield.config_linear_problem` gives a config's).
    LinearIterationError if the prior is not normalisable, at the damping floor, at the sweep cap,
    or when the tilts keep failing to be normalisable. ValueError for spatial kernels
    (`refuse_spatial`)."""
    refuse_spatial(prob)
    mp = mode_problem(prob, U)
    point, history = _iterate(mp, U.shape[0], settings)
    return AnsatzResult(prob, U, point.phi, point.h_new, mp.sigma1 is not None, history)


# ----------------------------------------------------------------------------- the distance
def predictor(prob: lin.LinearProblem, Phi_last: torch.Tensor) -> torch.Tensor:
    """The kernel predictor on the training points, f = Φ_L (αI + Φ_L)⁻¹ Y (P, D_out).
    ValueError for a problem with spatial kernels (`refuse_spatial`)."""
    refuse_spatial(prob)
    return Phi_last @ torch.linalg.solve(prob.alpha * prob.eye + Phi_last, prob.Y)


def train_mse(prob: lin.LinearProblem, Phi_last: torch.Tensor) -> float:
    """mean((Y - f)²) of the kernel predictor `predictor`."""
    return ((prob.Y - predictor(prob, Phi_last)) ** 2).mean().item()


@dataclass(frozen=True)
class AnsatzDistance:
    """How far the ansatz is from the general saddle point: ||Φ_a,l - Φ_g,l|| / ||Φ_g,l|| per
    layer (Frobenius); the same of the predictor f; the train MSE of each; and, given the
    saddle point without data Φ_prior, ||Φ_a,l - Φ_g,l|| / ||Φ_g,l - Φ_prior,l|| per layer, the
    distance on the scale of what the data moved (None without it), with `learned_resolved`
    per layer: whether the learned part ||Φ_g,l - Φ_prior,l|| / ||Φ_g,l|| is above
    `fct.linear_meanfield.learned_floor` (its round-off, and a multiple of the two solves' error
    estimates). Where it is not, the ratio would divide by noise and is NaN instead, and
    `ansatz_distance` warns."""

    kernel: np.ndarray  # (L,)
    predictor: float
    mse_general: float
    mse_ansatz: float
    of_learned: np.ndarray | None = None  # (L,)
    learned_resolved: np.ndarray | None = None  # (L,) bool


def _of_learned(
    diff: torch.Tensor, general: torch.Tensor, prior: torch.Tensor, floor: float
) -> tuple[np.ndarray, np.ndarray]:
    """||Φ_a - Φ_g|| / ||Φ_g - Φ_prior|| per layer (diff the numerator), NaN where the learned
    part is at or below `floor` (`learned_floor`), and where it is above
    (PriorToWorkingPrecisionWarning if it is not in some layer)."""
    moved = torch.linalg.matrix_norm(general - prior)
    learned = (moved / torch.linalg.matrix_norm(general)).cpu().numpy()
    resolved = learned > floor
    ratio = (diff / moved.clamp(min=torch.finfo(F64).tiny)).cpu().numpy()
    if not resolved.all():
        warnings.warn(
            f"the data moved the general kernels by {np.array2string(learned, precision=2)} "
            f"(per layer, relative), at or below the resolution floor {floor:.2g}: "
            "the distance relative to the learned part is undefined (NaN) there",
            lin.PriorToWorkingPrecisionWarning,
            stacklevel=3,
        )
    return np.where(resolved, ratio, np.nan), resolved


def ansatz_distance(
    general: torch.Tensor,
    ansatz: AnsatzResult,
    prior: torch.Tensor | None = None,
    *,
    solver_error: float = 0.0,
) -> AnsatzDistance:
    """`AnsatzDistance` between the general kernels (L, P, P) and the ansatz's, on the ansatz's
    problem; `prior` (L, P, P) the kernels of the saddle point without data
    (`fct.linear_meanfield.reference_saddle`), for the distance relative to the learned part,
    which is resolved only above `fct.linear_meanfield.learned_floor(solver_error)`:
    `solver_error` is the error estimates of the general and the Y = 0 solve added
    (`fct.linear_meanfield.solver_error`). The default 0.0 means a round-off-only floor: the
    solves' errors are then NOT taken into account; pass them whenever they are known."""
    prob, Phi = ansatz.problem, ansatz.Phi
    if general.shape != Phi.shape:
        raise ValueError(f"general kernels {tuple(general.shape)} vs ansatz {tuple(Phi.shape)}")
    diff = torch.linalg.matrix_norm(Phi - general)
    f_g, f_a = predictor(prob, general[-1]), predictor(prob, Phi[-1])
    learned = resolved = None
    if prior is not None:
        learned, resolved = _of_learned(diff, general, prior, lin.learned_floor(solver_error))
    return AnsatzDistance(
        kernel=(diff / torch.linalg.matrix_norm(general)).cpu().numpy(),
        predictor=((f_a - f_g).norm() / f_g.norm()).item(),
        mse_general=train_mse(prob, general[-1]),
        mse_ansatz=train_mse(prob, Phi[-1]),
        of_learned=learned,
        learned_resolved=resolved,
    )


@dataclass(frozen=True)
class Comparison:
    """The general solve's kernels and sweeps, the saddle point without data (None, with the
    reason in `reference_failure`, if that solve did not converge; the distances then have no
    of_learned), and per basis name the ansatz result and its distance from the general solve."""

    general: torch.Tensor
    general_sweeps: int
    prior: torch.Tensor | None
    reference_failure: str
    ansatz: dict[str, AnsatzResult]
    distance: dict[str, AnsatzDistance]


def compare_bases(
    prob: lin.LinearProblem, settings: lin.IterationSettings, bases: tuple[str, ...] = BASES
) -> Comparison:
    """The general exact solve of `prob` and the ansatz solve in each named basis, with their
    distances (relative to the learned part too, against the Y = 0 saddle point, which
    `fct.linear_meanfield.reference_saddle` warns about if it fails). Both general solves run
    the damped Picard iteration (accel "none", whatever `settings` say), like the ansatz solve:
    an Anderson solve stops at a different point of its convergence and would put its own error
    (about 1e-10 at linear_tol 1e-10) into a distance that is round-off where the kernels
    agree."""
    refuse_spatial(prob)
    n_sweeps, solver_error = 0, 0.0
    picard = replace(settings, accel="none")

    def count(k: int, sweep: lin.Sweep) -> None:
        nonlocal n_sweeps, solver_error
        n_sweeps, solver_error = k + 1, lin.solver_error(sweep)

    reference = lin.reference_saddle(prob, picard)
    general = lin.solve_linear(prob, picard, count, reference).Phi
    ansatz = {name: solve_ansatz(prob, ansatz_basis(prob, name), settings) for name in bases}
    distance = {
        name: ansatz_distance(
            general, result, reference.Phi, solver_error=solver_error + reference.error
        )
        for name, result in ansatz.items()
    }
    return Comparison(general, n_sweeps, reference.Phi, reference.failure, ansatz, distance)
