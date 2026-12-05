"""Mean-field saddle-point solver: Algorithm 1 of arXiv:2502.07998 with single-site
expectations from persistent HMC or from importance sampling, plus checkpoint / resume of the
outer loop.

The solver finds  min_Φ max_Φ̂ S(Φ, Φ̂)  for the action

    S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] + (γ/2) ln det(αI + Φ_L) - Σ_l ln Z_l,

where Z_l normalises the single-site density of layer l (see `fct.hmc`): prior
N(0, Σ_l), Σ_l = prior_scale · g² Φ_{l-1} (Σ_0 = prior_scale · Φ0, Φ0 = XXᵀ/D_in), tilted by
exp(-½ ψᵀΦ̂_l ψ - ½ λ_r φᵀφ).  ln Z is never estimated: every derivative of S is an
expectation under that density, which a per-layer sampler provides: `SingleSiteHMC` chains
(solver.sampler="hmc") or an `ImportanceSampler` drawing from the prior ("importance"):

    ∂S/∂Φ̂_l = ½(⟨ψψᵀ⟩_l - Φ_l)
    ∂S/∂Φ_l = -½ Φ̂_l + ½ sym(⟨u hᵀ⟩_{l+1} Φ_l⁻¹)        (Stein form of Eq. 31b)
    ∂S/∂Φ_L = -½ Φ̂_L - c A Y Yᵀ A + (γ/2) A,  A = (αI + Φ_L)⁻¹      (Eq. 31c)

The determinant term is what integrating out the D_out readout columns leaves besides the data
term (latex/notes/large_data_saddle_point.tex, eq. 4.2): per N it is
(D_out / 2N) ln det(I + Φ_L/α) = (γ/2) ln det(αI + Φ_L) + const, γ = D_out / net.N, an O(1)
correction wherever D_out is comparable with N. `run_meanfield` reads γ from the config; a direct
`solve` takes it as an argument, and γ = 0 there is the action's N → ∞ limit at fixed D_out.
`fct.config.MEANFIELD_ACTION_VERSION` (2: with the term) is in every solve hash.

Mapping of the network's (β, λ_w, λ_r) onto the action (`network_constants`; each constant can be
overridden in MeanFieldConfig): prior_scale = 1/λ_w, α = λ_w P D_out / β, rate tilt λ_r,
c = learning_prefactor = λ_w/2, each of α and c divided by c_r² for a readout of gain c_r
(`net.readout`: c_r = 1 for "N", √D_out for "sqrt_D_over_N"; γ does not depend on it), with
α computed from the P points solved on (`run_meanfield`: all training points for the exact
solve unless meanfield.n_points picks the first n; `MeanFieldConfig.points`), β = train.beta
for SGLD and 1 for Adam (`resolve_beta`). The loss carries the weight prior as λ_w/(2β)‖θ‖²
(`fct.train.prior_coefficient`), so the stationary law exp(-βL) of SGLD has weights
N(0, 1/λ_w) for every β; the readout is a Gaussian likelihood of precision βN/(P D_out); the rate
penalty λ_r/(2β) Σφ² (`fct.train.rate_coefficient`) enters the law as exp(-½λ_r Σφ²), a tilt of
λ_r for every β (the tilt multiplies φᵀφ summed over the P solved points, a per-sample
coefficient, as the rate penalty is); and the kernels are unscaled (Σ = prior_scale Φ0), so the
data-term prefactor is 1/(2 prior_scale c_r²).  Under Adam there is no Gibbs distribution and
β = 1 is the convention of the loss.

Layers: `solve` is the computation (it touches disk only when given a checkpoint_dir),
`run_meanfield` / `load_meanfield` are the cache-directory I/O.  The outer loop mutates one
`_SolverState`; everything needed to continue it bit-for-bit (up to the float round trip of
the chain state) is in that object, which is what makes checkpoint / resume straightforward.
The problem constants come from `MeanFieldConfig`, everything about how it is solved from its
`solver` group (`SolverConfig`).
"""

import math
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import torch

from fct import linear_meanfield as lin
from fct import no_saddle as ns
from fct.activations import PHI, Activation, get_phi, identity, known_tilt_class, phi_prime
from fct.cache import (
    StaleCacheError,
    cache_paths,
    latest_checkpoint,
    load_artefact,
    read_config_hash,
    save_artefact,
    write_checkpoint,
)
from fct.config import (
    EXACT_LINEAR_FIELDS,
    MEANFIELD_ACTION_VERSION,
    SPATIAL_MEANFIELD_VERSION,
    BiasUnsupportedError,
    Config,
    MeanFieldConfig,
    SolverConfig,
    law_beta,
    refuse_bias,
    refuse_online,
    resolve_dtype,
)
from fct.data import Dataset, check_dataset_sizes, task_dims
from fct.hmc import (
    SingleSiteHMC,
    kernel_alignment,
    project_pd,
    relative_fro,
    sym,
    tilt_and_grad,
    tilt_rule,
)
from fct.importance import ImportanceSampler
from fct.model import MLP, EnsembleMLP, readout_gain
from fct.spatial_meanfield import SpatialMeanfieldInputs, spatial_meanfield_inputs

F64 = torch.float64
CKPT_PREFIX, CKPT_WIDTH, FINAL_NAME = "ckpt_", 5, "final.pt"

# One entry per outer step for every key; plots read these names.  NET_KEYS are present
# only when `solve` is given a net: their entries are per-layer arrays, and a list of None
# in their place would break code that stacks them.  `train_mse_net` is a scalar per step and
# stays a per-step None without a net (None is weights_only-loadable, and
# `draw.fig_solver_history` treats an all-None column as absent).  The hmc_* keys are filled
# by both samplers where they mean something (ess_frac, mc_err, stein_mismatch, h2_ratio) and
# are NaN under importance sampling where they do not (accept, eps, div, reset, max_abs_dH,
# rho1); the is_* keys are NaN under HMC.
HISTORY_KEYS = (
    "outer_step", "time", "inner_steps", "inner_residual", "inner_grad_rel", "inner_converged",
    "step_clipped", "eta_phi", "eta_phihat", "n_backtrack_inner", "n_accepted_inner",
    "n_rejected_inner", "n_backtrack_outer", "n_retry_outer_run", "outer_run_dropped",
    "outer_grad_rel", "phihat_fp_resid_stein", "phihat_fp_resid_direct", "stein_vs_direct",
    "picard_resid",
    "trace_term", "learning_term", "s_det", "train_mse_theory", "train_mse_net",
    "phi_lambda_min", "n_pd_clamped", "norm_margin",
    "hmc_accept", "hmc_eps", "hmc_div", "hmc_reset", "hmc_max_abs_dH", "hmc_rho1", "hmc_ess_frac",
    "hmc_mc_err", "hmc_stein_mismatch", "hmc_h2_ratio", "is_max_weight",
    "align_net", "dist_net", "phi_change_rel", "phihat_change_rel", "tilt_projected_rel",
)  # fmt: skip
NET_KEYS = ("align_net", "dist_net")
# The history of an exact linear solve, one entry per accepted sweep ("outer_step" is the
# sweep): the saddle-point residual and the kernel change per unit damping, per layer (for an
# extrapolated sweep the change is divided by its mixing β, which is not a damping: see
# `fct.linear_meanfield.Sweep`); the damping and how often it was halved before the sweep was
# accepted; whether the sweep was an Anderson extrapolation (exact_accel; False for a damped
# Picard sweep, which under linear_accel "anderson" is the first sweep and every sweep after a
# refused extrapolation); a diagnostic estimate of the kernels' error (linear_tol bounds the
# residual, not the error): residual / (1 - rho) under "none", residual / min|Ritz value| of
# J - I under "anderson", and the learned part's resolution reads it (`learned_floor`); the
# learned part ||Phi - Phi_prior|| / ||Phi|| per layer against the saddle point without data,
# whether it is resolved per layer (above its round-off and LEARNED_ERROR_FACTOR times the
# solves' error estimates), and whether that Y = 0 solve converged (if not, the learned part is
# NaN); the readout determinant term s_det = (γ/2) ln det(I + Φ_L/α) of the action (0 at γ = 0);
# the train MSE of the theory (and of the net). See `fct.linear_meanfield`.
EXACT_HISTORY_KEYS = (
    "outer_step", "time", "exact_resid", "exact_step", "exact_eta", "exact_n_halved",
    "exact_accel", "exact_error_estimate", "exact_learned", "exact_learned_resolved",
    "exact_prior_converged", "s_det", "train_mse_theory", "train_mse_net", "align_net",
    "dist_net",
)  # fmt: skip
# Keys whose per-step entry is a per-layer numpy array (saved as a list, restored on load).
_ARRAY_KEYS = frozenset(HISTORY_KEYS) - {
    "outer_step", "time", "inner_steps", "inner_converged", "eta_phi", "n_backtrack_outer",
    "trace_term", "learning_term", "s_det", "train_mse_theory", "train_mse_net", "picard_resid",
} | {"exact_resid", "exact_step", "exact_learned", "exact_learned_resolved"}  # fmt: skip

History = dict[str, list]
Log = Callable[[str], Any]
Sampler = SingleSiteHMC | ImportanceSampler


class OuterSnapshot(NamedTuple):
    """What an `on_outer` callback sees after outer step `outer`: the kernels and the history
    so far. The kernels and the history's lists are copies, so the solver cannot be reached
    through them; the history's entries (numpy arrays) are shared and must be treated as
    read-only. With spatial kernels (`spatial` True) Phi is the plain kernel and Phi_hat the
    tilt conjugate to the K-weighted C, not to Phi."""

    outer: int
    history: History
    Phi: torch.Tensor  # (L, P, P)
    Phi_hat: torch.Tensor  # (L, P, P)
    spatial: bool = False


OnOuter = Callable[[OuterSnapshot], Any]


class SpatialPriorUnsupportedError(ValueError):
    """The config sets `spatial` for a solve that is not the exact linear one: only that solve
    has the spatial prior (`fct.spatial_meanfield`); the sampled solver knows the iid prior
    alone."""


class NegativityPenaltyUnsupportedError(ValueError):
    """The config sets `train.neg_lambda` > 0: the exact linear mean-field theory has no
    negativity term, so solving it would answer a different problem than the one trained."""


def require_no_negativity_penalty(cfg: Config) -> None:
    """Raise NegativityPenaltyUnsupportedError if cfg.train.neg_lambda > 0."""
    if cfg.train.neg_lambda > 0:
        raise NegativityPenaltyUnsupportedError(
            f"train.neg_lambda = {cfg.train.neg_lambda}: the mean-field theory has no negativity "
            "penalty (min(phi, 0)^2 is not in the action), so its solution would not describe "
            "this loss; set neg_lambda = 0 or do not solve"
        )


class ReadoutUnsupportedError(ValueError):
    """The config sets `net.readout` to a scale whose action is not derived (the solver
    describes the readouts whose action is derived: "N" and "sqrt_D_over_N")."""


class InadequateSamplerError(RuntimeError):
    """Importance sampling from the prior cannot represent the density at an accepted point."""


class UnhealthySolveError(RuntimeError):
    """A sampler run failed its health checks (`_healthy`) and backtracking could not cure it:
    an inner step still broke the sampler after max_backtrack reverts since the last accepted
    point, or an outer-gradient run stayed unhealthy with nothing left to try, which is after
    max_backtrack retries of the inner ascent's trailing step, at once when there is no
    trailing step, or at the validated point after the step was dropped at the step-size floor.
    Typically chains escaped the prior's scale on a tilt whose density is not normalisable; the
    message names the checks that failed and their values."""


class UnhealthyCacheError(StaleCacheError):
    """A cached solve whose recorded outer-gradient runs fail checks the current solver makes
    (`audit_history`): the solver would have retaken or rejected those steps. Opt out with
    `allow_unhealthy=True` to inspect it."""


class UnconvergedSolveError(RuntimeError):
    """The solve did not reach a saddle point.
    Exact linear solve: the damped iteration stopped at its damping floor or sweep cap, or the
    prior is not normalisable (`fct.linear_meanfield.solve_linear`); a spatial solve that reaches
    no saddle point from the prior by its damping back-off raises the subclass NoSaddleError.
    Sampled solve: the tilt tripwire fired: over the last outer steps Φ̂ stayed at a fixed-point
    residual of order one (it has lost its tilt, e.g. to the projection), so the result is
    certainly not a saddle point. Not raising this does not mean a sampled solve converged."""


class NoSaddleError(UnconvergedSolveError):
    """The spatial exact solve reached no saddle point from the prior by its damping back-off: it
    failed at every one of the back-off's dampings, after accepting some sweeps, with one of
    NO_SADDLE_REASONS. A finding about the setting under this solver and its cold start, not a
    proof that no saddle point exists (a warm start or a continuation may reach one), and not a
    fault: `solve` writes it to meanfield/no_saddle.json (`fct.no_saddle`) and the loaders raise
    this error, with `record` the file's contents (`_no_saddle_record`), instead of
    FileNotFoundError."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record

    def __reduce__(self):
        return type(self), (str(self), self.record), self.__dict__


class NonlinearMeanFieldDeferred(NotImplementedError):
    """The mean-field solve of a network whose phi is not the identity is deferred until the
    normalisability rule of the tilt is decided (work item relu-tilt-rule)."""


class SampledLinearSingleSiteDisabled(NotImplementedError):
    """meanfield.linear_single_site = "sampled": the sampler route for a linear network is kept
    in the code but disabled until its correctness is checked against the exact route."""


def _phi_name(phi: Activation) -> str:
    """The registry name of `phi` ("id" only for `fct.activations.identity` itself), else its
    __name__ for the message."""
    names = [name for name, fn in PHI.items() if fn is phi]
    return names[0] if names else getattr(phi, "__name__", repr(phi))


def require_exact_linear(phi: Activation | str, cfg: MeanFieldConfig) -> None:
    """Raise unless the solve is the exact linear one: NonlinearMeanFieldDeferred for any phi
    but the identity (a callable, or its name in `fct.activations.PHI`),
    SampledLinearSingleSiteDisabled for a linear one with linear_single_site="sampled"."""
    linear = phi == "id" if isinstance(phi, str) else phi is identity
    if not linear:
        name = phi if isinstance(phi, str) else _phi_name(phi)
        raise NonlinearMeanFieldDeferred(
            f"the mean-field solve of phi={name!r} is deferred: only linear networks "
            "(net.phi='id') are solved until the tilt rule of nonlinear layers is decided "
            "(work item relu-tilt-rule)"
        )
    if not cfg.is_exact_linear("id"):
        raise SampledLinearSingleSiteDisabled(
            "sampled linear single site: deliberately disabled until it is checked against the "
            "exact Gaussian single site; set meanfield.linear_single_site to 'exact'"
        )


# ----------------------------------------------------------------------------- health predicates
# Each check of the sampler's health that the cache audit can repeat is one predicate, used by
# the solver (`_health_failures`, `_accept_point`) and by the audit (`_row_findings`), so that
# strictness and the handling of NaN cannot differ between them.
def _h2_ok(ratio: float, bound: float) -> bool:
    """The sample scale ||h||²/P over the prior's is within `bound` (a NaN fails)."""
    return ratio <= bound


def _div_frac(n_divergent: float, n_chains: int, n_trans: int) -> float:
    """The fraction of divergent transitions of a run of n_trans transitions of n_chains."""
    return n_divergent / (n_chains * n_trans)


def _div_ok(frac: float, bound: float) -> bool:
    """The divergent fraction is within `bound` (a NaN fails)."""
    return frac <= bound


def _reset_ok(n_reset: float) -> bool:
    """No chain was reset."""
    return n_reset == 0


def _ess_floor_ok(ess: float, floor: float) -> bool:
    """The ESS fraction reaches `floor` (a NaN passes: nothing is known to be below it)."""
    return not ess < floor


# ----------------------------------------------------------------------------- cache audit
# The history columns the audit reads in some configuration. A column of these is never
# completed with NaN on restore: NaN would read as a failure of h2 and resets.
AUDITED_COLUMNS = ("hmc_h2_ratio", "hmc_div", "hmc_reset", "hmc_ess_frac")


def _audit_columns(solver: SolverConfig) -> tuple[str, ...]:
    """The history columns the audit reads under `solver.sampler`."""
    if solver.sampler == "importance":
        return ("hmc_h2_ratio", "hmc_ess_frac")
    return ("hmc_h2_ratio", "hmc_div", "hmc_reset")


def _step_label(history: History, k: int, layer: int) -> str:
    return f"outer step {history['outer_step'][k]}, layer {layer}"


def _row_findings(history: History, k: int, solver: SolverConfig) -> list[str]:
    """What outer step index k's recorded outer-gradient run fails, per layer; the same
    checks and messages as `_health_failures` and `_accept_point`, on the columns the history
    holds."""
    found = []
    if "hmc_h2_ratio" in history:
        for layer, ratio in enumerate(np.asarray(history["hmc_h2_ratio"][k], dtype=float)):
            if not _h2_ok(ratio, solver.max_h2_prior_ratio):
                found.append(
                    f"{_step_label(history, k, layer)}: h2/prior {ratio:.3g} > "
                    f"max_h2_prior_ratio={solver.max_h2_prior_ratio:g}"
                )
    if solver.sampler == "importance":
        if "hmc_ess_frac" in history:
            for layer, ess in enumerate(np.asarray(history["hmc_ess_frac"][k], dtype=float)):
                if not _ess_floor_ok(ess, solver.min_ess_frac):
                    found.append(
                        f"{_step_label(history, k, layer)}: ESS fraction {ess:.3g} < "
                        f"min_ess_frac={solver.min_ess_frac:g}"
                    )
        return found
    if "hmc_div" in history:
        for layer, div in enumerate(history["hmc_div"][k]):
            frac = _div_frac(div, solver.n_chains, solver.n_trans_outer)
            if not _div_ok(frac, solver.max_div_frac):
                found.append(
                    f"{_step_label(history, k, layer)}: divergent fraction "
                    f"{frac:.3g} > max_div_frac={solver.max_div_frac:g}"
                )
    if "hmc_reset" in history:
        for layer, reset in enumerate(history["hmc_reset"][k]):
            if not _reset_ok(reset):
                found.append(f"{_step_label(history, k, layer)}: {reset:g} chain resets")
    return found


class UnauditedCacheWarning(UserWarning):
    """A cached sampled solve lacks a history column the audit reads, so that check was
    skipped."""


class MalformedHistoryError(ValueError):
    """A history with neither the sampled solver's columns (hmc_*) nor the exact linear
    solve's (exact_*): which solver wrote it, and so what to audit, is unknown."""


def _is_sampled(history: History) -> bool:
    """Whether `history` is a sampled solve's (hmc_* columns) rather than the exact linear
    solve's (any exact_* column); MalformedHistoryError for neither."""
    if any(k.startswith("hmc_") for k in history):
        return True
    if any(k.startswith("exact_") for k in history):
        return False
    raise MalformedHistoryError(
        "history holds neither the sampled solver's columns (hmc_*) nor the exact linear "
        "solve's (exact_*), so which solver wrote it is unknown"
    )


def _unaudited_columns(history: History, solver: SolverConfig) -> list[str]:
    """The history columns `audit_history` reads under `solver` that `history` lacks (their
    checks are skipped); empty for the exact linear solve, which has nothing to audit.
    MalformedHistoryError for a history of neither kind."""
    if not _is_sampled(history):
        return []
    return [c for c in _audit_columns(solver) if c not in history]


def _warn_unaudited(history: History, solver: SolverConfig, stacklevel: int) -> None:
    """One UnauditedCacheWarning per skipped column; `stacklevel` counts from this function."""
    for column in _unaudited_columns(history, solver):
        warnings.warn(
            f"the history has no column {column!r}: the check that reads it was skipped",
            UnauditedCacheWarning,
            stacklevel=stacklevel,
        )


def _findings(history: History, solver: SolverConfig) -> list[str]:
    """`audit_history` without the warnings: the findings of every step of a sampled history, none
    for the exact linear solve."""
    if not _is_sampled(history):
        return []
    return [f for k in range(len(history["outer_step"])) for f in _row_findings(history, k, solver)]


def audit_history(history: History, solver: SolverConfig) -> list[str]:
    """The outer steps and layers of a recorded solve whose outer-gradient run fails a check
    the history lets one repeat, one line each (empty: no finding).

    Sampled solve, per `solver`: h2/prior above max_h2_prior_ratio; under HMC a reset, or
    divergences above max_div_frac of the chains x n_trans_outer transitions; under importance
    sampling an ESS fraction below min_ess_frac. A column the history lacks skips its check
    with an `UnauditedCacheWarning` naming it; the others run.

    Not auditable, since each compares with a reference the history does not hold: the
    step-to-step h2 growth (the inner point before), the HMC step-size collapse (`eps_ref`,
    the warm-up step size), the importance ESS drop (`ess_ref`, the ESS of the last accepted
    inner point, which is not the previous outer run's) and the MC error growth (`mc_ref`). A
    cache can pass this audit and still differ from a fresh solve through them. The exact
    linear solve (any exact_* column) records no sampler columns and runs no sampler, so it has
    nothing to audit. MalformedHistoryError for a history of neither kind."""
    _warn_unaudited(history, solver, stacklevel=3)
    return _findings(history, solver)


def check_cache_health(
    history: History, solver: SolverConfig, where: Path, allow_unhealthy: bool, log: Log
) -> None:
    """Refuse (UnhealthyCacheError) a cached solve whose history `audit_history` finds
    unhealthy; with `allow_unhealthy`, log the findings and go on. A warning for a skipped
    column points at the caller of the public function that called this (stacklevel 4)."""
    _warn_unaudited(history, solver, stacklevel=4)
    findings = _findings(history, solver)
    if not findings:
        return
    listing = "\n  ".join(findings)
    if allow_unhealthy:
        log(f"WARNING: {where} fails the solver's health checks (allow_unhealthy):\n  {listing}")
        return
    raise UnhealthyCacheError(
        f"{where}: the recorded outer-gradient runs fail the solver's health checks:\n  "
        f"{listing}\nDelete it to solve again, or pass allow_unhealthy=True to inspect it."
    )


# ----------------------------------------------------------------------------- public results
def readout_activities(
    H: torch.Tensor, phi: Callable[[torch.Tensor], torch.Tensor]
) -> list[torch.Tensor]:
    """ψ^l = φ(h^l) (P, N) of every hidden layer from the pre-activations H (P, L, N). The last
    one is what the output reads, Z = Vᵀ φ(h^L) / N."""
    return [phi(H[:, l]) for l in range(H.shape[1])]


@torch.no_grad()
def empirical_kernels(net: MLP, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Φ_l = φ(h^l) φ(h^l)ᵀ / N from the trained network at the solver's inputs, and the
    raw pre-activations (P, L, N) (the N neurons are samples from the net's own
    single-site density, which is what the theory predicts)."""
    H, _ = net(X)  # (P, L, N)
    N = H.shape[2]
    psis = readout_activities(H, net.phi)
    return torch.stack([psi @ psi.T / N for psi in psis]), H


def _solver_inputs(dataset: Dataset, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """(X, Y) = the solver's inputs: the first cfg.meanfield.n_points training points, or all of
    them when it is None (`MeanFieldConfig.points`)."""
    n = cfg.meanfield.points(dataset.x.shape[0], cfg.net.phi)
    return dataset.x[:n], dataset.y[:n]


def net_kernels(net: MLP, dataset: Dataset, cfg: Config) -> torch.Tensor:
    """The trained net's empirical kernels (L, P, P), float64, on exactly the solver's inputs
    so they are directly comparable with the solver's Φ."""
    X, _ = _solver_inputs(dataset, cfg)
    Phi, _ = empirical_kernels(net, X.to(net.dtype))
    return Phi.to(F64)


@dataclass(frozen=True)
class SpatialRecord:
    """What a spatial solve saves beside its plain kernels (final.pt's "spatial" entry):
    - `C`, the K-weighted kernels C_l = (1/N)<phi^T K_l phi> (L, P, P), the order parameter the
      iteration solves for. The history's residual, error estimate and learned part (with its
      resolved flag) are measured on C, not on the plain Phi (`learned_part_of`);
    - `hidden`, each hidden layer's spectrum (distinct eigenvalues and weights multiplicity / N),
      and `output_eigvals`, the eigenvalues mu_o of K_out: the spectra the solve used;
    - `eta`, the linear_eta the data solve converged from (the config's, or the first of its
      halvings that converged, `_solve_spatial`), and `reference_eta`, the Y = 0 reference
      solve's (None if it failed at every damping tried);
    - `version`, the SPATIAL_MEANFIELD_VERSION it was solved under.
    The per-mode second moments are not saved (`fct.linear_meanfield.spatial_solution` gives
    them from a problem and a point)."""

    C: torch.Tensor
    hidden: tuple[lin.Spectrum, ...]
    output_eigvals: torch.Tensor
    eta: float
    reference_eta: float | None
    learned_part_of: str = "C"
    version: int = SPATIAL_MEANFIELD_VERSION

    def to_payload(self) -> dict:
        """A dict of tensors, lists, numbers and strings, which `torch.load(weights_only=True)`
        reads."""
        return {
            "C": self.C,
            "hidden_values": [spec.values for spec in self.hidden],
            "hidden_weights": [spec.weights for spec in self.hidden],
            "output_eigvals": self.output_eigvals,
            "eta": self.eta,
            "reference_eta": self.reference_eta,
            "learned_part_of": self.learned_part_of,
            "version": self.version,
        }

    @classmethod
    def from_payload(cls, saved: dict) -> "SpatialRecord":
        """The record from final.pt's "spatial" entry (`to_payload`), its tensors as float64 on
        the device they were loaded to; the spectra are validated again (`Spectrum`)."""
        hidden = tuple(
            lin.Spectrum(values.to(F64), weights.to(F64))
            for values, weights in zip(saved["hidden_values"], saved["hidden_weights"], strict=True)
        )
        return cls(
            C=saved["C"].to(F64),
            hidden=hidden,
            output_eigvals=saved["output_eigvals"].to(F64),
            eta=saved["eta"],
            reference_eta=saved["reference_eta"],
            learned_part_of=saved["learned_part_of"],
            version=saved["version"],
        )


@dataclass
class SolveResult:
    """The solved kernels and tilts, the history and the samplers. With a spatial prior `Phi` is
    the plain kernel (1/N)<phi^T phi>, comparable with the net's (`net_kernels`), `Phi_hat` the
    tilt conjugate to the K-weighted C, and `spatial` holds C, the spectra and the damping used
    (`SpatialRecord`); without one, Phi is that kernel and C = Phi, and `spatial` is None."""

    Phi: torch.Tensor  # (L, P, P)
    Phi_hat: torch.Tensor  # (L, P, P)
    history: History  # HISTORY_KEYS -> one entry per outer step
    samplers: list[Sampler]  # live samplers at the end of the run, for inspection
    spatial: SpatialRecord | None = None


# ----------------------------------------------------------------------------- problem constants
@dataclass(frozen=True)
class _Problem:
    """Everything the iteration reads but never changes."""

    X: torch.Tensor  # (P, D_in) float64
    Y: torch.Tensor  # (P, D_out) float64
    L: int
    phi: Activation
    g: float
    cfg: MeanFieldConfig
    Phi0: torch.Tensor  # X Xᵀ / D_in
    eye: torch.Tensor
    alpha: float
    prior_scale: float
    rate_tilt: float
    lp: float  # learning_prefactor c
    sample_dtype: torch.dtype
    readout_gain: float  # c_r of the network's output; alpha and lp above already carry it
    gamma: float  # D_out / N, the weight of the readout determinant term (γ/2) ln det(αI + Φ_L)
    # The spatial kernels (exact linear solve only); with them Phi0 is X K_in Xᵀ / D_in
    spatial: lin.SpatialKernels | None = None

    @property
    def P(self) -> int:
        return self.X.shape[0]

    @property
    def solver(self) -> SolverConfig:
        return self.cfg.solver

    @property
    def dev(self) -> torch.device:
        return self.X.device


def _make_problem(
    X: torch.Tensor,
    Y: torch.Tensor,
    L: int,
    lambda_w: float,
    lambda_r: float,
    phi: Activation,
    g: float,
    cfg: MeanFieldConfig,
    readout_gain: float = 1.0,
    *,
    gamma: float,
    spatial: SpatialMeanfieldInputs | None = None,
) -> _Problem:
    """The problem's constants. With `spatial` (the exact linear solve of a spatial prior) Phi0
    is its input kernel and its kernels are the problem's, on X's device."""
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError(f"X (P, D_in) and Y (P, D_out) must share P; got {X.shape}, {Y.shape}")
    if L < 1:
        raise ValueError(f"L must be >= 1, got {L}")
    if cfg.solver.project_tilt:
        tilt_rule(phi, True)  # fail now, not at the first step, if phi has no projection rule
    X, Y = X.to(F64), Y.to(F64)
    P, D_in = X.shape
    k = _effective_constants(cfg, lambda_w, lambda_r, P, Y.shape[1], readout_gain)
    return _Problem(
        X=X,
        Y=Y,
        L=L,
        phi=phi,
        g=g,
        cfg=cfg,
        Phi0=X @ X.T / D_in if spatial is None else spatial.Phi0.to(X.device, F64),
        eye=torch.eye(P, device=X.device, dtype=F64),
        alpha=k["alpha"],
        prior_scale=k["prior_scale"],
        rate_tilt=k["rate_tilt"],
        lp=k["learning_prefactor"],
        sample_dtype=resolve_dtype(cfg.solver.sample_dtype),
        readout_gain=float(readout_gain),
        gamma=_checked_gamma(gamma),
        spatial=None if spatial is None else _kernels_on(spatial.kernels, X.device),
    )


def _kernels_on(kernels: lin.SpatialKernels, device: torch.device) -> lin.SpatialKernels:
    """`kernels` on `device` (float64): the spectra are built on the CPU, the solve runs where X
    is, and `LinearProblem` refuses kernels on another device."""

    def on(t: torch.Tensor) -> torch.Tensor:
        return t.to(device, F64)

    hidden = tuple(lin.Spectrum(on(spec.values), on(spec.weights)) for spec in kernels.hidden)
    output = lin.OutputKernel(on(kernels.output.eigvals), on(kernels.output.eigvecs))
    return lin.SpatialKernels(hidden, output)


def _effective_constants(
    cfg: MeanFieldConfig,
    lambda_w: float,
    lambda_r: float,
    n_points: int,
    d_out: int,
    readout_gain: float,
) -> dict[str, float]:
    """The action's constants: each one cfg sets, else the network's (`network_constants`, on
    the n_points points solved on). `run_meanfield` resolves an unset beta from the network; a
    direct `solve` has no network, so it takes beta = 1, the Adam convention of the loss."""
    beta = 1.0 if cfg.beta is None else cfg.beta
    derived = network_constants(beta, lambda_w, lambda_r, n_points, d_out, readout_gain)
    explicit = {
        "prior_scale": cfg.prior_scale,
        "alpha": cfg.alpha,
        "rate_tilt": cfg.rate_tilt,
        "learning_prefactor": cfg.learning_prefactor,
    }
    return {name: derived[name] if value is None else value for name, value in explicit.items()}


def _checked_gamma(gamma: float) -> float:
    """γ = D_out / N as a float; ValueError unless it is a real number (`_as_real`) that is
    finite and non-negative (0 drops the determinant term)."""
    message = f"gamma = D_out / N must be a finite real >= 0, got {gamma!r}"
    value = _as_real(gamma, message)
    if not 0 <= value < math.inf:
        raise ValueError(message)
    return value


def _as_real(x: object, message: str) -> float:
    """x as a float; ValueError(message) for a bool (Python's or numpy's, which convert to 0 or 1
    without complaint), a string (float("1e3") would parse it) or anything float() refuses or
    overflows on (an int beyond the float range)."""
    # ValueError, not TypeError: the documented contract is one ValueError for every bad value.
    if isinstance(x, bool | np.bool_ | str | bytes):
        raise ValueError(message)  # noqa: TRY004
    try:
        return float(x)
    except (OverflowError, TypeError, ValueError) as err:
        raise ValueError(message) from err


def network_constants(
    beta: float,
    weight_lambda: float,
    rate_lambda: float,
    n_points: int,
    d_out: int,
    readout_gain: float = 1.0,
) -> dict[str, float]:
    """The action's constants (prior_scale, alpha, rate_tilt, learning_prefactor) under which the
    theory describes the stationary law exp(-beta L) of the repo loss L (see the module docstring,
    `fct.train.prior_coefficient` and `fct.train.rate_coefficient`); `beta` is the network's
    (`resolve_beta`). The rate tilt is rate_lambda itself, whatever beta.

    `readout_gain` is the c_r of the output c_r Vᵀφ/N (`fct.model.readout_gain`). Integrating out
    V replaces Φ by c_r²Φ in the data term only, which is the unscaled term with the ridge alpha
    and the prefactor both divided by c_r²: the gain enters nowhere else. ValueError unless it is
    a finite positive real whose square is also finite and positive (the rule of `fct.model.MLP`,
    plus the square: a gain of 1e200 would otherwise make alpha 0, and 1e-200 divide by zero;
    a bool is refused, and an int is taken as the float it converts to). ValueError too unless
    prior_scale, alpha and learning_prefactor come out normal floats (finite, positive, not
    subnormal), naming the first that does not."""
    c_r2 = _checked_gain_squared(readout_gain)
    constants = {
        "prior_scale": 1.0 / weight_lambda,
        "alpha": weight_lambda * n_points * d_out / beta / c_r2,
        "rate_tilt": rate_lambda,
        "learning_prefactor": 0.5 * weight_lambda / c_r2,
    }
    for name in ("prior_scale", "alpha", "learning_prefactor"):
        if not _is_normal_positive(constants[name]):
            raise ValueError(
                f"the action's {name} = {constants[name]!r} is not a normal positive float "
                f"(beta={beta!r}, weight_lambda={weight_lambda!r}, n_points={n_points}, "
                f"d_out={d_out}, readout gain {readout_gain!r})"
            )
    return constants


def _is_normal_positive(x: float) -> bool:
    """Finite, positive and not subnormal: a constant every other one can be divided by."""
    return sys.float_info.min <= x < math.inf


def _checked_gain_squared(readout_gain: float) -> float:
    """c_r² of a gain that is a finite positive real with c_r² itself finite and positive. The
    gain is converted to float first, so an int beyond the float range is refused here rather
    than overflowing later in the float constants."""
    message = (
        "the readout gain must be a positive finite real with a representable square, "
        f"got {readout_gain!r}"
    )
    gain = _as_real(readout_gain, message)
    c_r2 = gain * gain  # overflows to inf, where `**` would raise
    if not (0 < gain < math.inf and 0 < c_r2 < math.inf):
        raise ValueError(message)
    return c_r2


# The readouts whose action is derived. `fct.model.readout_gain` may know more; a readout stays
# refused here until its action has been derived, so this set is deliberately its own.
READOUTS = ("N", "sqrt_D_over_N")


def action_readout_gain(readout: str, d_out: int) -> float:
    """The gain c_r the action carries for `net.readout`; ReadoutUnsupportedError for a readout the
    action does not describe."""
    if readout not in READOUTS:
        raise ReadoutUnsupportedError(
            f"the mean-field solver describes net.readout in {READOUTS}, got {readout!r}"
        )
    return readout_gain(readout, d_out)


def resolve_beta(cfg: Config) -> float:
    """The inverse temperature of the action: `meanfield.beta` if set, else the network's
    (train.beta for SGLD, 1 for Adam)."""
    if cfg.meanfield.beta is not None:
        return cfg.meanfield.beta
    return law_beta(cfg.train.optimizer, cfg.train.beta)


def _prior_cov(prob: _Problem, l: int, Phi: torch.Tensor) -> torch.Tensor:
    """Σ_l = prior_scale · Φ0 for l = 0, prior_scale · g² Φ_{l-1} otherwise."""
    return prob.prior_scale * (prob.Phi0 if l == 0 else (prob.g**2) * Phi[l - 1])


def _draws_per_transition(c: SolverConfig) -> int:
    """Samples one transition adds: HMC chains, or fresh importance draws."""
    return c.n_importance_samples if c.sampler == "importance" else c.n_chains


def _warmup_trans(c: SolverConfig) -> int:
    """Warm-up transitions: HMC chains must equilibrate; independent importance draws need no
    warm-up, so one transition just measures the starting point."""
    return 1 if c.sampler == "importance" else c.warmup_trans


def _new_sampler(
    prob: _Problem, l: int, Sigma: torch.Tensor, M: torch.Tensor, generator: torch.Generator
) -> Sampler:
    """Sampler for layer l with prior Σ and tilt M, of the kind and settings of the solver."""
    c = prob.solver
    if c.sampler == "importance":
        return ImportanceSampler(
            Sigma,
            M,
            prob.rate_tilt,
            prob.phi,
            True,  # ψ = φ on every layer, the read-out one included
            n_samples=c.n_importance_samples,
            proposal_scale=c.importance_proposal_scale,
            jitter_rel=c.jitter_rel,
            sample_dtype=prob.sample_dtype,
            generator=generator,
        )
    return SingleSiteHMC(
        Sigma,
        M,
        prob.rate_tilt,
        prob.phi,
        True,
        n_chains=c.n_chains,
        eps=c.eps0,
        n_leap=c.n_leap,
        target_accept=c.target_accept,
        adapt_rate=c.adapt_rate,
        jitter_rel=c.jitter_rel,
        sample_dtype=prob.sample_dtype,
        precondition=c.precondition,
        generator=generator,
    )


def _make_samplers(prob: _Problem, Phi, Phi_hat, gen) -> list[Sampler]:
    """One persistent sampler per layer, prior Σ_l(Φ) and tilt Φ̂_l (draws from gen)."""
    return [_new_sampler(prob, l, _prior_cov(prob, l, Phi), Phi_hat[l], gen) for l in range(prob.L)]


# ----------------------------------------------------------------------------- initial guesses
def _init_gaussian(prob: _Problem, Phi: torch.Tensor, gen) -> None:
    """The paper's lazy guess (Sec. G.2): Φ_l = ⟨ψψᵀ⟩ under the untilted Gaussian N(0, Σ_l),
    layer by layer, from exact samples.  Ignores the rate tilt, so Φ̂ = 0 is not the inner
    solution at step 0."""
    n = prob.solver.n_init_samples
    for l in range(prob.L):
        Sigma = _prior_cov(prob, l, Phi)
        Lc = torch.linalg.cholesky(
            sym(Sigma) + prob.solver.jitter_rel * Sigma.diagonal().mean() * prob.eye
        )
        h = torch.randn(n, prob.P, device=prob.dev, dtype=F64, generator=gen) @ Lc.T
        psi = prob.phi(h)
        Phi[l] = psi.T @ psi / n


def _init_lazy(prob: _Problem, Phi, Phi_hat, gen, log: Log) -> None:
    """Lazy guess consistent with the rate tilt: Φ_l = ⟨ψψᵀ⟩ under the Φ̂ = 0 density of each
    layer (sampled with the solver's sampler), layer by layer.  Then Φ̂ = 0 is exactly the
    inner solution at step 0 and the outer loop starts from a self-consistent point."""
    c = prob.solver
    for l in range(prob.L):
        tmp = _new_sampler(prob, l, _prior_cov(prob, l, Phi), Phi_hat[l], gen)
        tmp.run(_warmup_trans(c), collect=False)
        mom, d = tmp.run(max(c.n_init_samples // _draws_per_transition(c), 1))
        Phi[l] = mom["psi_psi"]
        log(
            f"init layer {l}: tr/P={Phi[l].diagonal().mean().item():.3e} "
            f"(untilted prior tr/P={_prior_cov(prob, l, Phi).diagonal().mean().item():.3e}) "
            + _quality(d, c.sampler)
            + f" mc_err={d['psi_psi_rel_mc_err']:.1e}"
        )


def _init_from_net(prob: _Problem, Phi, Phi_hat, net_Phi, net_H) -> None:
    """Φ = the net's empirical kernels; Φ̂ from the stationarity conditions using the net's
    own neurons as samples: Φ̂_L = -2c A Y Yᵀ A + γ A (Eq. 31c),
    Φ̂_l = sym(Φ_l⁻¹ ⟨h uᵀ⟩_{l+1}) (Eq. 31b, Stein form)."""
    Phi[:] = net_Phi
    A = torch.linalg.solve(prob.alpha * prob.eye + Phi[-1], prob.eye)
    Phi_hat[-1] = _last_stein_target(prob, A)
    dphi = phi_prime(prob.phi)
    for l in range(prob.L - 2, -1, -1):
        h = net_H[:, l + 1].T  # (N, P)
        M = sym(Phi_hat[l + 1].to(F64))
        _, u = tilt_and_grad(h, M, float(prob.rate_tilt), prob.phi, dphi, True)
        h_u = h.T @ u / h.shape[0]
        Phi_hat[l] = sym(torch.linalg.solve(Phi[l], h_u))


def _init_kernels(prob: _Problem, gen, net_Phi, net_H, log: Log):
    """Initial (Φ, Φ̂), (L, P, P) float64 each, by cfg.solver.init in {gaussian, lazy, net}."""
    L, P, init = prob.L, prob.P, prob.solver.init
    Phi = torch.zeros(L, P, P, device=prob.dev, dtype=F64)
    Phi_hat = torch.zeros(L, P, P, device=prob.dev, dtype=F64)
    if init == "gaussian":
        _init_gaussian(prob, Phi, gen)
    elif init == "lazy":
        _init_lazy(prob, Phi, Phi_hat, gen, log)
    elif init == "net":
        if net_Phi is None:
            raise ValueError("init='net' needs the trained network (pass net=...)")
        _init_from_net(prob, Phi, Phi_hat, net_Phi, net_H)
    else:
        raise ValueError(f"unknown init {init!r}")
    return Phi, Phi_hat


# ----------------------------------------------------------------------------- mutable state
@dataclass
class _SolverState:
    """Everything the outer loop carries from one step to the next (= a checkpoint)."""

    outer: int  # next outer step to run
    Phi: torch.Tensor
    Phi_hat: torch.Tensor
    samplers: list[Sampler]
    gen: torch.Generator
    eta: float  # outer step size (dimensionless)
    eta_hat: np.ndarray  # per-layer inner step sizes
    h2_last: list[float]  # last healthy sample scale ||h||²/P per layer (for `_healthy`)
    eps_ref: list[float]  # warm-up HMC step size per layer (collapse test; NaN for importance)
    ess_ref: list[float]  # ESS fraction of the last accepted point per layer (NaN for HMC)
    # MC error per transition (`_mc_err_per_transition`) of the last accepted point per layer;
    # NaN when it has none that is usable (`_usable_mc_reference`; the warm-up collects none)
    mc_ref: list[float]
    history: History
    mse_net: float | None
    net_Phi: torch.Tensor | None
    elapsed: float  # seconds spent in solve before this state, for history["time"]
    # warnings raised during the outer step being run, logged at its end (not checkpointed)
    notes: list[str] = field(default_factory=list)


def _empty_history(with_net: bool) -> History:
    return {k: [] for k in HISTORY_KEYS if with_net or k not in NET_KEYS}


def _fresh_state(prob: _Problem, net: MLP | None, gen, log: Log) -> _SolverState:
    """Initial kernels, samplers and their warm-up: the state before outer step 0."""
    net_Phi = net_H = mse_net = None
    if net is not None:
        # The net runs in its own dtype; the theory works in float64.
        X_net = prob.X.to(net.dtype)
        net_Phi, net_H = empirical_kernels(net, X_net)
        net_Phi, net_H = net_Phi.to(F64), net_H.to(F64)
        with torch.no_grad():
            _, Z = net(X_net)
            mse_net = ((prob.Y - Z.to(F64)) ** 2).mean().item()
    Phi, Phi_hat = _init_kernels(prob, gen, net_Phi, net_H, log)
    samplers = _make_samplers(prob, Phi, Phi_hat, gen)
    warm_diag = [s.run(_warmup_trans(prob.solver), collect=False)[1] for s in samplers]
    if prob.solver.sampler == "importance":
        summary = [f"l={l} {_quality(d, 'importance')}" for l, d in enumerate(warm_diag)]
    else:
        summary = [
            f"l={l} acc={d['accept']:.2f} eps={d['eps']:.3g} div={d['n_divergent']} "
            f"rho1={d['rho1']:.2f}"
            for l, d in enumerate(warm_diag)
        ]
    log("warm-up: " + " | ".join(summary))
    st = _SolverState(
        outer=0,
        Phi=Phi,
        Phi_hat=Phi_hat,
        samplers=samplers,
        gen=gen,
        eta=float(prob.solver.eta_phi),
        eta_hat=np.full(prob.L, float(prob.solver.eta_phihat)),
        h2_last=[d["h2_mean"] for d in warm_diag],
        eps_ref=[d["eps"] for d in warm_diag],
        ess_ref=[float("nan")] * prob.L,
        mc_ref=[float("nan")] * prob.L,
        history=_empty_history(net is not None),
        mse_net=mse_net,
        net_Phi=net_Phi,
        elapsed=0.0,
    )
    for l, d in enumerate(warm_diag):
        _accept_point(prob, st, l, d, _warmup_trans(prob.solver), "the initial point")
    return st


# ----------------------------------------------------------------------------- small pieces
def _c2(Phi_l: torch.Tensor) -> float:
    """c_l² with c_l = tr(Φ_l)/P: the scale that makes the step sizes dimensionless."""
    return (Phi_l.diagonal().mean().item()) ** 2


def _reg_inv(A: torch.Tensor, inv_floor_rel: float) -> torch.Tensor:
    """A⁻¹ with eigenvalues floored at inv_floor_rel · λ_max: Φ0 = XXᵀ/D_in is rank-deficient
    when D_in < P, and the Monte Carlo noise in ⟨u hᵀ⟩ would otherwise be amplified by the
    condition number."""
    w, V = torch.linalg.eigh(sym(A))
    w = torch.clamp(w, min=inv_floor_rel * w.max().clamp_min(1e-300))
    return (V / w) @ V.T


def _quality(d: dict, sampler: str) -> str:
    """The sampler's own quality figures for a log line: HMC acceptance and autocorrelation, or
    the importance weights' ESS fraction and largest share."""
    if sampler == "importance":
        return f"ess={d['ess_frac']:.2f} max_w={d['max_weight']:.1e}"
    return f"acc={d['accept']:.2f} rho1={d['rho1']:.2f}"


def _accept_point(
    prob: _Problem, st: _SolverState, l: int, diag: dict, n_tr: int, where: str
) -> None:
    """Record the run `diag` (of n_tr transitions) as layer l's accepted point: its sample scale
    ||h||²/P, its MC error per transition and, under importance sampling, its ESS fraction, the
    references the next step is judged against.

    An accepted point whose ESS fraction is below min_ess_frac raises InadequateSamplerError:
    the ESS of the prior proposal is a property of the point (it falls with P and with the
    tilt), not of the step, so backtracking cannot cure it, and carrying on would only freeze
    the iteration at a point the sampler cannot represent."""
    st.h2_last[l] = diag["h2_mean"]
    mc = _mc_err_per_transition(diag, n_tr)
    st.mc_ref[l] = mc if _usable_mc_reference(mc) else float("nan")
    if "psi_psi_rel_mc_err" in diag and not math.isfinite(mc):
        st.notes.append(
            f"WARNING: layer {l}: the run accepted at {where} has MC error {mc:.3g}; the next "
            "step's MC error is not checked"
        )
    c = prob.solver
    if c.sampler != "importance":
        return
    ess = diag["ess_frac"]
    if not _ess_floor_ok(ess, c.min_ess_frac):
        raise InadequateSamplerError(
            f"importance sampling from the prior is inadequate for this problem: at {where}, "
            f"layer {l} has ESS fraction {ess:.2g} < min_ess_frac={c.min_ess_frac:g} (P={prob.P}; "
            "the prior proposal only suits small P and mild tilts). Use solver.sampler='hmc', "
            "reduce meanfield.n_points, or raise solver.n_importance_samples together with "
            "lowering solver.min_ess_frac (ESS = ess_frac x draws; a proposal scale other "
            "than 1 lowered the ESS fraction in every case measured)"
        )
    st.ess_ref[l] = ess


def _h2_prior_ratio(diag: dict) -> float:
    """The run's sample scale ||h||²/P over the prior's (history["hmc_h2_ratio"])."""
    return diag["h2_mean"] / diag["prior_h2"]


def _mc_err_per_transition(diag: dict, n_tr: int) -> float:
    """The run's relative MC error of ⟨ψψᵀ⟩ times √n_tr (NaN for a run without moments): at a
    fixed point the MC error falls as 1/√transitions (n_eff = draws × ESS fraction), so this
    compares runs of different length, an outer-gradient run with an inner one."""
    return diag.get("psi_psi_rel_mc_err", float("nan")) * math.sqrt(n_tr)


def _usable_mc_reference(mc: float) -> bool:
    """Whether an MC error per transition can be a reference: finite and above 0. It is exactly
    0 when ⟨ψψᵀ⟩ = 0 (a relu layer off in every chain), and any growth from 0 is infinite."""
    return math.isfinite(mc) and mc > 0


class _RunReference(NamedTuple):
    """What a run validating a step is judged against: layer l's accepted point before the step
    (sample scale ||h||²/P, importance ESS fraction, MC error per transition; NaN where there is
    none) and its warm-up HMC step size (NaN for importance sampling)."""

    h2: float
    ess: float
    mc: float
    eps: float


def _reference(st: _SolverState, l: int) -> _RunReference:
    return _RunReference(st.h2_last[l], st.ess_ref[l], st.mc_ref[l], st.eps_ref[l])


class _Failure(NamedTuple):
    """A failed check of `_healthy`: which one, and its value against its limit."""

    check: Literal[
        "h2_growth", "h2_prior", "ess_drop", "divergences", "resets", "eps_collapse", "mc_growth"
    ]
    message: str


# The checks a sample scale far above the prior's fails: chains escaped on a tilt whose density
# is not normalisable.
_ESCAPE_CHECKS = ("h2_growth", "h2_prior")


def _failure_text(failures: list[_Failure]) -> str:
    return "; ".join(f.message for f in failures)


def _mc_err_check(
    diag: dict, mc_before: float, n_tr: int, cfg: SolverConfig
) -> tuple[bool, str, str] | None:
    """(passed, check, message) of the MC-error check, or None when there is nothing to
    compare: a run without moments (an outer step's probe), or no usable reference."""
    if "psi_psi_rel_mc_err" not in diag or not _usable_mc_reference(mc_before):
        return None
    mc_err, limit = diag["psi_psi_rel_mc_err"], cfg.max_mc_err_growth * mc_before
    limit_here = limit / math.sqrt(n_tr)  # in this run's own terms, for the message
    return (
        _mc_err_per_transition(diag, n_tr) <= limit,
        "mc_growth",
        f"MC error {mc_err:.3g} > max_mc_err_growth x before = {limit_here:.3g}",
    )


def _health_failures(
    diag: dict, before: _RunReference, n_tr: int, cfg: SolverConfig
) -> list[_Failure]:
    """The checks of `_healthy` the run (of n_tr transitions) fails, each with its value and
    limit (a NaN value fails its check)."""
    growth, ratio = diag["h2_mean"] / max(before.h2, 1e-300), _h2_prior_ratio(diag)
    checks = [
        (
            growth <= cfg.max_h2_growth,
            "h2_growth",
            f"h2 growth {growth:.3g} > max_h2_growth={cfg.max_h2_growth:g}",
        ),
        (
            _h2_ok(ratio, cfg.max_h2_prior_ratio),
            "h2_prior",
            f"h2/prior {ratio:.3g} > max_h2_prior_ratio={cfg.max_h2_prior_ratio:g}",
        ),
    ]
    if cfg.sampler == "importance":
        ess, floor = diag["ess_frac"], cfg.min_ess_drop * before.ess
        message = f"ESS fraction {ess:.3g} < min_ess_drop x before = {floor:.3g}"
        checks.append((ess >= floor, "ess_drop", message))
    else:
        div_frac = _div_frac(diag["n_divergent"], cfg.n_chains, n_tr)
        eps_min = cfg.eps_collapse * before.eps
        checks += [
            (
                _div_ok(div_frac, cfg.max_div_frac),
                "divergences",
                f"divergent fraction {div_frac:.3g} > max_div_frac={cfg.max_div_frac:g}",
            ),
            (_reset_ok(diag["n_reset"]), "resets", f"{diag['n_reset']} chain resets"),
            (
                diag["eps"] >= eps_min,
                "eps_collapse",
                f"HMC step size {diag['eps']:.3g} < eps_collapse x warm-up = {eps_min:.3g}",
            ),
        ]
    mc_check = _mc_err_check(diag, before.mc, n_tr, cfg)
    if mc_check is not None:
        checks.append(mc_check)
    return [_Failure(check, message) for ok, check, message in checks if not ok]


def _healthy(diag: dict, before: _RunReference, n_tr: int, cfg: SolverConfig) -> bool:
    """The step before a run (validated by an inner run or the outer-gradient run, or an outer
    step probed) left the sampler healthy: the sample scale ||h||²/P has not blown up (grown
    more than max_h2_growth-fold since the accepted point before, or reached
    max_h2_prior_ratio times the prior's); for HMC, the run has few divergences, no resets and
    no step-size collapse; for importance sampling, its ESS fraction has not dropped below
    min_ess_drop times that of the accepted point before (the MC error cannot see a weight
    collapse, see fct.importance); and, if it collected moments, its MC error per transition
    has not grown beyond max_mc_err_growth times that of the accepted point before (a
    backstop: the other checks normally fire first). All are relative to the point before but
    the h2/prior bound: the size of the MC error, of the ESS, is a property of the sample size
    and the point, which no revert of a step cures."""
    return not _health_failures(diag, before, n_tr, cfg)


def _tilt_step(
    prob: _Problem, st: _SolverState, l, hat0, grad0, eta_l
) -> tuple[torch.Tensor, float]:
    """Φ̂_l ← Π(Φ̂_l + η̂_l ∂S/∂Φ̂_l / c_l²), Π the projection onto normalisable tilts, and
    ||Π(x) - x|| / ||x||, how much the projection changed the step's result x."""
    new = sym(hat0 + eta_l * grad0 / _c2(st.Phi[l]))
    c = prob.solver
    if not c.project_tilt:
        return new, 0.0
    projected = st.samplers[l].project_tilt(new, c.tilt_floor)
    return projected, relative_fro(projected, new) if new.norm().item() > 0 else 0.0


def _last_stein_target(prob: _Problem, A: torch.Tensor) -> torch.Tensor:
    """-2c A Y Yᵀ A + γ A, the last layer's Stein target, for A = (αI + Φ_L)⁻¹ (Eq. 31c with
    the readout determinant term)."""
    return -2.0 * prob.lp * A @ prob.Y @ prob.Y.T @ A + prob.gamma * A


def _learning_pieces(prob: _Problem, Phi_last: torch.Tensor):
    """A = (αI + Φ_L)⁻¹, AY, the learning term c Tr[Yᵀ A Y] and the train MSE of the
    theory's kernel predictor f = Φ_L A Y."""
    A = torch.linalg.solve(prob.alpha * prob.eye + Phi_last, prob.eye)
    AY = A @ prob.Y
    learning = prob.lp * (prob.Y * AY).sum().item()
    f = Phi_last @ AY
    mse = ((prob.Y - f) ** 2).mean().item()
    return A, AY, learning, mse


# ----------------------------------------------------------------------------- inner ascent
@dataclass
class _InnerResult:
    residual: np.ndarray  # ||⟨ψψᵀ⟩ - Φ|| / ||Φ|| per layer, at the last accepted point
    first_residual: np.ndarray  # the same at the ascent's starting tilt, per layer
    grad_rel: np.ndarray  # ||∂S/∂Φ̂|| / ||Φ|| per layer
    n_backtrack: np.ndarray  # steps reverted because they broke the sampler, per layer
    # of those, the reverts since the layer's last accepted point (the give-up's count)
    n_unhealthy: np.ndarray
    n_accepted: np.ndarray  # steps validated and kept, per layer
    n_rejected: np.ndarray  # steps reverted because they raised the residual, per layer
    best_residual: np.ndarray  # smallest residual accepted so far in this ascent, per layer
    projected_rel: np.ndarray  # largest relative change by the tilt projection, per layer
    converged: bool
    n_steps: int
    # per layer, the ascent's trailing step: taken, and validated only by the outer-gradient run
    pending: list["_PendingStep | None"]


class _PendingStep(NamedTuple):
    """An inner step taken on one layer and not yet validated, with the point it left."""

    state: Any  # sampler state before the step
    hat: torch.Tensor  # Φ̂_l before the step
    grad: torch.Tensor  # ∂S/∂Φ̂_l measured there
    tol: float  # the convergence tolerance there (`_inner_tol`)


# Under inner_step_control="progress", the Monte Carlo part of the inner tolerance is capped at
# this: a kernel off by half its size is not converged however noisy its estimate, and a run
# whose MC error is that large cannot resolve the residual, so the ascent runs on and reports
# the layer unconverged instead of calling a pure-noise layer converged.
INNER_TOL_MC_CAP = 0.5


def _inner_tol(cfg: SolverConfig, diag: dict) -> float:
    """The inner residual below which a layer counts as converged: below
    inner_tol_mc × its own Monte Carlo error the residual is noise (that part capped at
    INNER_TOL_MC_CAP under inner_step_control="progress")."""
    mc = cfg.inner_tol_mc * diag["psi_psi_rel_mc_err"]
    if cfg.inner_step_control == "progress":
        mc = min(mc, INNER_TOL_MC_CAP)
    return max(cfg.inner_tol, mc)


def _eta_hat_floor(cfg: SolverConfig) -> float:
    """The smallest inner step size inner_step_control="progress" halves down to."""
    return cfg.eta_min_rel * cfg.eta_phihat


def _no_progress(
    cfg: SolverConfig, residual: float, best: float, step: _PendingStep, eta: float
) -> bool:
    """Whether inner_step_control="progress" rejects a step after which the residual is
    `residual`: it exceeds `best`, the smallest residual accepted so far in this ascent, by
    more than the convergence tolerance of the point before the step. Against the smallest,
    not the last, so a run of small accepted rises cannot let the residual creep up. The
    tolerance is the margin because the residuals are Monte Carlo estimates (and `best` a
    lucky low one), so a strict "did not rise" would reject sound steps on noise alone. A step
    already at the floor `_eta_hat_floor` is never rejected, so noise cannot stall the ascent."""
    rose = residual > best + step.tol
    return cfg.inner_step_control == "progress" and rose and eta > _eta_hat_floor(cfg)


def _retry_half_step(prob: _Problem, st: _SolverState, l: int, step: _PendingStep, res) -> None:
    """Revert layer l's pending inner step (tilt and chain state) and take it again from the
    same point with half the step size. Under inner_step_control="progress" the halving stops
    at `_eta_hat_floor`, for a step reverted for sampler health as for one reverted for lack
    of progress: a step that still breaks the sampler at the floor is retried there until
    max_backtrack raises (`_inner_layer_step`)."""
    cfg, s = prob.solver, st.samplers[l]
    floor = _eta_hat_floor(cfg) if cfg.inner_step_control == "progress" else 0.0
    st.eta_hat[l] = max(st.eta_hat[l] * 0.5, floor)
    st.Phi_hat[l], rel = _tilt_step(prob, st, l, step.hat, step.grad, st.eta_hat[l])
    res.projected_rel[l] = max(res.projected_rel[l], rel)
    s.set_tilt(st.Phi_hat[l])
    s.set_state(step.state)


def _inner_layer_step(prob, st: _SolverState, l, inner, pending, res: _InnerResult) -> dict:
    """One ascent step on Φ̂_l.  The sampler run at its top also validates the pending step
    (retrospective backtracking): if that step broke the sampler (`_healthy`), or
    (inner_step_control "progress", `_no_progress`) raised the residual
    ||⟨ψψᵀ⟩ - Φ_l|| / ||Φ_l||, it is reverted and retried with half the step size; the step
    size grows only after an accepted step. A step that breaks the sampler more than
    max_backtrack times since the last accepted point raises UnhealthySolveError.
    Updates `pending[l]` and `res` in place; returns the run's diagnostics."""
    cfg, s = prob.solver, st.samplers[l]
    moments, diag = s.run(cfg.n_trans)
    residual = relative_fro(moments["psi_psi"], st.Phi[l])
    if inner == 0:
        res.first_residual[l] = residual
    step = pending[l]
    if step is not None:
        failures = _health_failures(diag, _reference(st, l), cfg.n_trans, cfg)
        if failures:
            # Counted per step, not per inner index: the ascent runs each layer once per index.
            if res.n_unhealthy[l] == cfg.max_backtrack:
                raise UnhealthySolveError(
                    f"layer {l}: the inner step keeps breaking the sampler at outer step "
                    f"{st.outer}, inner step {inner} ({res.n_unhealthy[l]} reverts since the "
                    f"last accepted point, max_backtrack={cfg.max_backtrack}, "
                    f"eta_phihat={st.eta_hat[l]:.2e}); last run: " + _failure_text(failures)
                )
            res.n_backtrack[l] += 1
            res.n_unhealthy[l] += 1
            _retry_half_step(prob, st, l, step, res)
            return diag
        if _no_progress(cfg, residual, res.best_residual[l], step, st.eta_hat[l]):
            res.n_rejected[l] += 1
            _retry_half_step(prob, st, l, step, res)
            return diag
    _accept_point(prob, st, l, diag, cfg.n_trans, f"outer step {st.outer}, inner step {inner}")
    res.n_unhealthy[l] = 0
    if step is not None:
        res.n_accepted[l] += 1
        st.eta_hat[l] = min(st.eta_hat[l] * cfg.eta_grow, cfg.eta_max_phihat)
    grad_hat = 0.5 * (moments["psi_psi"] - st.Phi[l])
    res.residual[l] = residual
    res.best_residual[l] = min(res.best_residual[l], residual)
    res.grad_rel[l] = grad_hat.norm().item() / max(st.Phi[l].norm().item(), 1e-300)
    pending[l] = _PendingStep(s.get_state(), st.Phi_hat[l].clone(), grad_hat, _inner_tol(cfg, diag))
    st.Phi_hat[l], rel = _tilt_step(prob, st, l, st.Phi_hat[l], grad_hat, st.eta_hat[l])
    res.projected_rel[l] = max(res.projected_rel[l], rel)
    s.set_tilt(st.Phi_hat[l])
    return diag


def _new_inner_result(L: int) -> _InnerResult:
    """The record of an inner ascent before its first step."""
    return _InnerResult(
        residual=np.full(L, np.nan),
        first_residual=np.full(L, np.nan),
        grad_rel=np.full(L, np.nan),
        n_backtrack=np.zeros(L, dtype=int),
        n_unhealthy=np.zeros(L, dtype=int),
        n_accepted=np.zeros(L, dtype=int),
        n_rejected=np.zeros(L, dtype=int),
        best_residual=np.full(L, np.inf),
        projected_rel=np.zeros(L),
        converged=False,
        n_steps=0,
        pending=[None] * L,
    )


def _inner_ascent(prob: _Problem, st: _SolverState) -> _InnerResult:
    """Gradient ascent on Φ̂ at fixed Φ, ∂S/∂Φ̂_l = ½(⟨ψψᵀ⟩_l - Φ_l), until every layer's
    residual is below max(inner_tol, inner_tol_mc × its own MC error) or n_inner_max steps."""
    cfg, L = prob.solver, prob.L
    res = _new_inner_result(L)
    for inner in range(cfg.n_inner_max):
        diags = [_inner_layer_step(prob, st, l, inner, res.pending, res) for l in range(L)]
        res.n_steps = inner + 1
        tol = np.array([_inner_tol(cfg, d) for d in diags])
        if np.isfinite(res.residual).all() and (res.residual < tol).all():
            res.converged = True
            break
    return res


# ----------------------------------------------------------------------------- outer step
@dataclass
class _OuterGradients:
    grads: list[torch.Tensor]  # ∂S/∂Φ_l
    fp_stein: list[float]  # ||Φ̂_l - Φ̂_l^Stein|| / ||Φ̂_l^Stein||
    fp_direct: list[float]  # same for the direct form (nan for the last layer)
    stein_vs_direct: list[float]  # disagreement of the two forms (equilibration check)
    learning: float
    mse_theory: float
    hmc_diag: list[dict]  # sampler diagnostics of the fresh n_trans_outer run
    n_retry: list[int]  # per layer, unsound runs before the accepted one (`_outer_run`)
    dropped: list[bool]  # per layer, whether the trailing inner step was dropped


def _retries(n: int) -> str:
    return f"{n} {'retry' if n == 1 else 'retries'}"


def _drop_trailing_step(st: _SolverState, l: int, step: _PendingStep) -> None:
    """Revert layer l's trailing inner step (tilt and chain state) to the validated point
    before it, without retaking it."""
    st.Phi_hat[l] = step.hat.clone()
    st.samplers[l].set_tilt(st.Phi_hat[l])
    st.samplers[l].set_state(step.state)


class _OuterRun(NamedTuple):
    moments: dict
    diag: dict
    n_retry: int  # unsound runs before this one
    dropped: bool  # the trailing inner step was dropped (the run is at the point before it)


def _unhealthy_outer_run_message(
    l: int, outer: int, n_retry: int, at: str, failures: list[_Failure]
) -> str:
    """UnhealthySolveError's message for layer l's outer-gradient run: the failed checks, and
    a hint on escaped chains when an h2 check is among them."""
    message = (
        f"layer {l}: the outer-gradient run of outer step {outer} is unhealthy after "
        f"{_retries(n_retry)}; the failing run was at {at}: " + _failure_text(failures)
    )
    if any(f.check in _ESCAPE_CHECKS for f in failures):
        message += (
            ". Chains far above the prior's scale mean a tilt whose density is not "
            "normalisable; lower solver.eta_max / eta_max_phihat, or see docs/design.md on the "
            "tilt projection"
        )
    return message


def _outer_run(prob: _Problem, st: _SolverState, l: int, inner: _InnerResult) -> _OuterRun:
    """Layer l's outer-gradient run, held to `_healthy` like every inner run: it is the run
    that validates the inner ascent's trailing step, which the ascent took and never measured.
    An unhealthy run reverts that step (tilt and chain state) and retakes it at half the step
    size (`_retry_half_step`). Under inner_step_control="progress" halving stops at
    `_eta_hat_floor`; a step that still fails there is dropped, back to the validated point
    before it. UnhealthySolveError when a run fails with nothing left to try: after
    max_backtrack retries, at that validated point, or at once with no trailing step.
    A healthy first run draws no extra random numbers."""
    cfg, s = prob.solver, st.samplers[l]
    step = inner.pending[l]
    at = "the inner ascent's trailing step" if step is not None else "the ascent's last point"
    dropped = False
    for n_retry in range(cfg.max_backtrack + 1):
        moments, diag = s.run(cfg.n_trans_outer)
        failures = _health_failures(diag, _reference(st, l), cfg.n_trans_outer, cfg)
        if not failures:
            where = f"outer step {st.outer} (outer-gradient run)"
            _accept_point(prob, st, l, diag, cfg.n_trans_outer, where)
            return _OuterRun(moments, diag, n_retry, dropped)
        if step is None or n_retry == cfg.max_backtrack:
            break
        if cfg.inner_step_control == "progress" and st.eta_hat[l] <= _eta_hat_floor(cfg):
            _drop_trailing_step(st, l, step)
            step, dropped = None, True
            at = (
                "the validated point before the trailing step (dropped at the step-size floor "
                f"eta_phihat={st.eta_hat[l]:.2e})"
            )
        else:
            _retry_half_step(prob, st, l, step, inner)
            at = f"the trailing step retaken at eta_phihat={st.eta_hat[l]:.2e}"
    raise UnhealthySolveError(_unhealthy_outer_run_message(l, st.outer, n_retry, at, failures))


def _outer_gradients(prob: _Problem, st: _SolverState, inner: _InnerResult) -> _OuterGradients:
    """∂S/∂Φ_l from a fresh, longer run under the final Φ̂ (`_outer_run`, which may retake the
    inner ascent's trailing step):
    l < L: -½Φ̂_l + ½ sym(⟨u hᵀ⟩_{l+1} Φ_l⁻¹)  (Eq. 31b, Stein form);
           the direct form s(Σ⁻¹ - Σ⁻¹⟨hhᵀ⟩_{l+1}Σ⁻¹), s = prior_scale g², is a diagnostic;
    l = L: -½Φ̂_L - c A Y Yᵀ A + (γ/2) A       (Eq. 31c)."""
    cfg, L = prob.solver, prob.L
    runs = [_outer_run(prob, st, l, inner) for l in range(L)]
    moments, hmc_diag = [r.moments for r in runs], [r.diag for r in runs]
    A, _, learning, mse_theory = _learning_pieces(prob, st.Phi[-1])
    scale = prob.prior_scale * prob.g**2
    out = _OuterGradients(
        [], [], [], [], learning, mse_theory, hmc_diag,
        [r.n_retry for r in runs], [r.dropped for r in runs],
    )  # fmt: skip
    for l in range(L):
        if l < L - 1:
            Phi_inv = _reg_inv(st.Phi[l], cfg.inv_floor_rel)
            hat_stein = sym(moments[l + 1]["h_u"].T @ Phi_inv)
            Sig_inv = Phi_inv / scale
            hat_direct = sym(scale * (Sig_inv - Sig_inv @ moments[l + 1]["h_h"] @ Sig_inv))
            out.stein_vs_direct.append(relative_fro(hat_stein, hat_direct))
            out.fp_direct.append(relative_fro(st.Phi_hat[l], hat_direct))
        else:
            hat_stein = _last_stein_target(prob, A)
            out.stein_vs_direct.append(float("nan"))
            out.fp_direct.append(float("nan"))
        out.fp_stein.append(relative_fro(st.Phi_hat[l], hat_stein))
        out.grads.append(-0.5 * st.Phi_hat[l] + 0.5 * hat_stein)
    return out


@dataclass
class _OuterStep:
    n_clamped: list[int]
    lam_min: list[float]
    clipped: list[bool]
    n_backtrack: int


def _phi_step(
    cfg: SolverConfig, eta: float, grad: torch.Tensor, Phi_at: torch.Tensor, Phi_now: torch.Tensor
) -> torch.Tensor:
    """The descent step of Φ_l, before clipping, from ∂S/∂Φ_l (units of Φ̂, i.e. 1/Φ) at Φ_at.
    "kernel": η Φ_at ∂S/∂Φ_l Φ_at, the Newton direction of a Gaussian layer (its tilt follows
    the kernel as dΦ̂ = -Φ⁻¹ dΦ Φ⁻¹, so η = 2 is a full Newton step), which moves every
    eigendirection of Φ at its own rate; "trace": η ∂S/∂Φ_l c_l² with c_l = tr(Φ_now)/P, the
    same step when Φ = c I, and far too small along the top eigenvectors of a low-rank kernel.
    Φ_now is the current Φ_l (the last attempted step when backtracking), which "trace" reads."""
    if cfg.phi_step_scale == "trace":
        return eta * grad * _c2(Phi_now)
    return eta * sym(Phi_at @ grad @ Phi_at)


def _phi_step_rel(
    cfg: SolverConfig, grad: torch.Tensor, Phi_prev: torch.Tensor, Phi_now: torch.Tensor
) -> float:
    """||ΔΦ_l|| / ||Φ_l|| per unit η before clipping (history["outer_grad_rel"])."""
    if cfg.phi_step_scale == "trace":
        size = grad.norm().item() * _c2(Phi_now)
    else:
        size = _phi_step(cfg, 1.0, grad, Phi_prev, Phi_now).norm().item()
    return size / max(Phi_prev.norm().item(), 1e-300)


def _trust_region_step(
    prob: _Problem, st: _SolverState, grads: list[torch.Tensor], Phi_prev: torch.Tensor
) -> tuple[list[int], list[float], list[bool]]:
    """Φ_l ← Π_PD(Φ_l^prev - ΔΦ_l) with ΔΦ_l = `_phi_step` at Φ_l^prev, clipped to
    max_rel_step ||Φ_l^prev||."""
    cfg = prob.solver
    n_clamped, lam_min, clipped = [], [], []
    for l in range(prob.L):
        step = _phi_step(cfg, st.eta, grads[l], Phi_prev[l], st.Phi[l])
        cap = cfg.max_rel_step * Phi_prev[l].norm().item()
        sn = step.norm().item()
        clipped.append(sn > cap)
        if sn > cap:
            step = step * (cap / sn)
        Phi_l, nc, lm = project_pd(Phi_prev[l] - step, cfg.pd_floor_rel)
        st.Phi[l] = Phi_l
        n_clamped.append(nc)
        lam_min.append(lm)
    return n_clamped, lam_min, clipped


def _probe_samplers(prob, st: _SolverState) -> bool:
    """Move the priors of layers 1..L-1 to the new Φ and check every chain stays healthy (the
    probe runs collect no moments, so their MC error is not checked)."""
    ok, c = True, prob.solver
    for l in range(1, prob.L):
        st.samplers[l].set_prior(_prior_cov(prob, l, st.Phi))
        _, d = st.samplers[l].run(c.n_trans, collect=False)
        ok = ok and _healthy(d, _reference(st, l), c.n_trans, c)
    return ok


def _outer_descent(prob, st: _SolverState, grads, Phi_prev, outer, log: Log) -> _OuterStep:
    """One trust-region descent step on Φ.  If it breaks a sampler, revert (priors and chain
    states) and halve η, up to max_backtrack times or until η = eta_min_rel · eta_phi; an
    accepted first try grows η by eta_grow up to eta_max."""
    cfg = prob.solver
    states0 = [s.get_state() for s in st.samplers]
    n_bt = 0
    while True:
        n_clamped, lam_min, clipped = _trust_region_step(prob, st, grads, Phi_prev)
        ok = _probe_samplers(prob, st)
        if ok or n_bt >= cfg.max_backtrack or st.eta <= cfg.eta_min_rel * cfg.eta_phi:
            if not ok:
                log(
                    f"[{outer:04d}] WARNING: outer step still unhealthy after {n_bt} halvings "
                    f"(eta_phi={st.eta:.2e})"
                )
            elif n_bt == 0:
                st.eta = min(st.eta * cfg.eta_grow, cfg.eta_max)
            return _OuterStep(n_clamped, lam_min, clipped, n_bt)
        n_bt += 1
        st.eta = max(st.eta * 0.5, cfg.eta_min_rel * cfg.eta_phi)
        for l in range(1, prob.L):
            st.samplers[l].set_prior(_prior_cov(prob, l, Phi_prev))
            st.samplers[l].set_state(states0[l])


# ----------------------------------------------------------------------------- diagnostics
def _record(
    prob: _Problem,
    st: _SolverState,
    outer: int,
    elapsed: float,
    inner: _InnerResult,
    og: _OuterGradients,
    step: _OuterStep,
    Phi_prev: torch.Tensor,
    Phi_hat_prev: torch.Tensor,
) -> dict:
    """The history entry of one outer step (per-layer quantities as numpy arrays)."""
    L, Phi, Phi_hat, diags = prob.L, st.Phi, st.Phi_hat, og.hmc_diag

    def per_layer(key):
        return np.array([d[key] for d in diags])

    rec = {
        "outer_step": outer,
        "time": elapsed,
        "inner_steps": inner.n_steps,
        "inner_residual": inner.residual.copy(),
        "inner_grad_rel": inner.grad_rel.copy(),
        "inner_converged": inner.converged,
        "step_clipped": np.array(step.clipped),
        "eta_phi": st.eta,
        "eta_phihat": st.eta_hat.copy(),
        "n_backtrack_inner": inner.n_backtrack.copy(),
        "n_backtrack_outer": step.n_backtrack,
        "n_retry_outer_run": np.array(og.n_retry),
        "outer_run_dropped": np.array(og.dropped),
        "n_accepted_inner": inner.n_accepted.copy(),
        "n_rejected_inner": inner.n_rejected.copy(),
        "outer_grad_rel": np.array(
            [_phi_step_rel(prob.solver, og.grads[l], Phi_prev[l], Phi[l]) for l in range(L)]
        ),
        "phihat_fp_resid_stein": np.array(og.fp_stein),
        "phihat_fp_resid_direct": np.array(og.fp_direct),
        "stein_vs_direct": np.array(og.stein_vs_direct),
        "picard_resid": (
            float(inner.first_residual[-1]) if prob.solver.inner_start == "target" else float("nan")
        ),
        "trace_term": -0.5 * sum((Phi[l] * Phi_hat[l]).sum().item() for l in range(L)),
        "learning_term": og.learning,
        # at the Φ_L the outer gradients were measured at, as the learning term is
        "s_det": lin.determinant_term(prob.gamma, prob.alpha, Phi_prev[-1]),
        "train_mse_theory": og.mse_theory,
        "train_mse_net": st.mse_net,
        "phi_lambda_min": np.array(step.lam_min),
        "n_pd_clamped": np.array(step.n_clamped),
        "norm_margin": np.array([s.normalisability_margin() for s in st.samplers]),
        "hmc_accept": per_layer("accept"),
        "hmc_eps": per_layer("eps"),
        "hmc_div": per_layer("n_divergent"),
        "hmc_reset": per_layer("n_reset"),
        "hmc_max_abs_dH": per_layer("max_abs_dH"),
        "hmc_rho1": per_layer("rho1"),
        "hmc_ess_frac": per_layer("ess_frac"),
        "hmc_mc_err": per_layer("psi_psi_rel_mc_err"),
        "hmc_stein_mismatch": per_layer("stein_mismatch"),
        "hmc_h2_ratio": np.array([d["h2_mean"] / d["prior_h2"] for d in diags]),
        "is_max_weight": np.array([d.get("max_weight", np.nan) for d in diags]),
        "phi_change_rel": np.array([relative_fro(Phi[l], Phi_prev[l]) for l in range(L)]),
        # nan, not a ratio against 1e-300, when the tilt was 0 before the step (lazy init)
        "phihat_change_rel": np.array(
            [
                relative_fro(Phi_hat[l], Phi_hat_prev[l])
                if Phi_hat_prev[l].norm().item() > 0
                else float("nan")
                for l in range(L)
            ]
        ),
        "tilt_projected_rel": inner.projected_rel.copy(),
    }
    if st.net_Phi is not None:
        rec["align_net"] = np.array([kernel_alignment(Phi[l], st.net_Phi[l]) for l in range(L)])
        rec["dist_net"] = np.array([relative_fro(Phi[l], st.net_Phi[l]) for l in range(L)])
    return rec


def _format_step(
    rec: dict, inner: _InnerResult, step: _OuterStep, st: _SolverState, prob: _Problem
) -> str:
    sampler = prob.solver.sampler
    # A bounded phi is normalisable for any tilt: its margin is only lambda_min(Sigma^-1).
    margin = "n/a" if known_tilt_class(prob.phi) == "bounded" else None

    def fmt(a):
        return "[" + " ".join(f"{v:.2e}" for v in a) + "]"

    mse_net = rec["train_mse_net"]
    msg = (
        f"[{rec['outer_step']:04d}] t={rec['time']:.0f}s "
        f"inner={inner.n_steps:3d}{'' if inner.converged else '*'} "
        f"res_in={fmt(inner.residual)} grad_out={fmt(rec['outer_grad_rel'])} "
        f"fp(Φ̂)={fmt(rec['phihat_fp_resid_stein'])} "
        + (f"picard={rec['picard_resid']:.2e} " if prob.solver.inner_start == "target" else "")
        + f"mse={rec['train_mse_theory']:.3e}"
        + (f" (net {mse_net:.3e})" if mse_net is not None else "")
        + f" | eta={st.eta:.1e}/{fmt(st.eta_hat)} bt={inner.n_backtrack.tolist()}/{step.n_backtrack}"
        + f" rej={inner.n_rejected.tolist()}"
        + (
            f" | IS ess={fmt(rec['hmc_ess_frac'])} max_w={fmt(rec['is_max_weight'])} "
            if sampler == "importance"
            else f" | HMC acc={fmt(rec['hmc_accept'])} eps={fmt(rec['hmc_eps'])} "
            f"div={rec['hmc_div']} rho1={fmt(rec['hmc_rho1'])} "
        )
        + f"mcerr={fmt(rec['hmc_mc_err'])} "
        f"stein={fmt(rec['hmc_stein_mismatch'])} h2/prior={fmt(rec['hmc_h2_ratio'])} "
        f"margin={margin or fmt(rec['norm_margin'])} projected={fmt(rec['tilt_projected_rel'])}"
    )
    if "align_net" in rec:
        msg += f" | align={fmt(rec['align_net'])}"
    if sum(step.n_clamped):
        msg += f" | PD-clamped={step.n_clamped}"
    if any(step.clipped):
        msg += f" | step-clipped={[int(c) for c in step.clipped]}"
    if prob.solver.inner_step_control == "progress":
        at_floor = [l for l, e in enumerate(st.eta_hat) if e <= _eta_hat_floor(prob.solver)]
        if at_floor:
            msg += f" | eta_phihat at its floor in layers {at_floor}"
    return msg


def _start_last_tilt_at_target(prob: _Problem, st: _SolverState) -> float:
    """Φ̂_L ← Π(T), T = -2c A Y Yᵀ A + γ A the last layer's Stein target at the current Φ_L (exact,
    a function of Φ_L only; Π the tilt projection), as the start of the inner ascent; returns
    ||Π(T) - T|| / ||T||.

    The inner residual pins Φ̂_L only along directions the kernel responds to. Along the others
    (most of them, for a low-rank kernel or a saturating φ) every inner step adds Monte Carlo
    noise that nothing removes, and continued from step to step it piles up. Restarted at T,
    it cannot. What the iteration then is: the ascent validates each step at the next run, so
    it ends with at least one step past its last measurement, and the outer gradient run sees
    Φ̂_L = T + Δ, Δ = the inner steps from T (one step, η̂ (⟨ψψᵀ⟩_T - Φ_L) / (2 c²), whenever
    the residual at T is already below tolerance). The outer step ΔΦ_L = (η/2) Φ_L Δ Φ_L is a
    damped stochastic Picard step towards ⟨ψψᵀ⟩ under T, and the recorded fixed-point residual
    ||Φ̂_L - T|| / ||T|| measures Δ, which scales with η̂: it is not a convergence measure for
    this layer. history["picard_resid"], the residual ||⟨ψψᵀ⟩_T - Φ_L|| / ||Φ_L|| of the
    ascent's first run, is."""
    A, _, _, _ = _learning_pieces(prob, st.Phi[-1])
    target = sym(_last_stein_target(prob, A))
    rel = 0.0
    if prob.solver.project_tilt:
        projected = st.samplers[-1].project_tilt(target, prob.solver.tilt_floor)
        rel = relative_fro(projected, target) if target.norm().item() > 0 else 0.0
        target = projected
    st.Phi_hat[-1] = target
    st.samplers[-1].set_tilt(target)
    return rel


def _outer_run_warning(outer: int, og: _OuterGradients) -> str:
    layers = [
        f"layer {l}: {_retries(n)}" + (", trailing step dropped" if dropped else "")
        for l, (n, dropped) in enumerate(zip(og.n_retry, og.dropped))
        if n
    ]
    return (
        f"[{outer:04d}] WARNING: outer-gradient run unsound, inner ascent's trailing step "
        "retaken (" + "; ".join(layers) + ")"
    )


def _outer_step(prob: _Problem, st: _SolverState, t_start: float, log: Log) -> None:
    """One iteration of Algorithm 1: inner ascent on Φ̂, one descent step on Φ, diagnostics.
    Advances st.outer by one."""
    outer = st.outer
    Phi_prev, Phi_hat_prev = st.Phi.clone(), st.Phi_hat.clone()
    start_projected = 0.0
    if prob.solver.inner_start == "target":
        start_projected = _start_last_tilt_at_target(prob, st)
    inner = _inner_ascent(prob, st)
    inner.projected_rel[-1] = max(inner.projected_rel[-1], start_projected)
    og = _outer_gradients(prob, st, inner)
    if any(og.n_retry):
        log(_outer_run_warning(outer, og))
    for note in st.notes:
        log(f"[{outer:04d}] {note}")
    st.notes.clear()
    step = _outer_descent(prob, st, og.grads, Phi_prev, outer, log)
    rec = _record(prob, st, outer, time.time() - t_start, inner, og, step, Phi_prev, Phi_hat_prev)
    for k in st.history:
        st.history[k].append(rec[k])
    if outer % prob.solver.log_int == 0:
        log(_format_step(rec, inner, step, st, prob))
    st.outer = outer + 1


# ----------------------------------------------------------------------------- (de)serialisation
def _snapshot(st: _SolverState) -> OuterSnapshot:
    """The state after the outer step just run, copied (see `OuterSnapshot`)."""
    history = {k: list(v) for k, v in st.history.items()}
    return OuterSnapshot(st.outer - 1, history, st.Phi.clone(), st.Phi_hat.clone())


def _history_to_lists(history: History) -> History:
    """numpy entries -> nested lists of Python scalars, so the payload is weights_only-loadable."""
    return {
        k: [v.tolist() for v in vs] if k in _ARRAY_KEYS else list(vs) for k, vs in history.items()
    }


def history_from_lists(history: History) -> History:
    """The inverse of `_history_to_lists`: per-layer entries are numpy arrays again."""
    return {
        k: [np.asarray(v) for v in vs] if k in _ARRAY_KEYS else list(vs)
        for k, vs in history.items()
    }


def _payload_history(payload: dict, path: Path) -> History:
    """The history of a saved solve as numpy entries; MalformedHistoryError if it has none."""
    if payload.get("history") is None:
        raise MalformedHistoryError(f"{path} holds no history, so it cannot be audited or read")
    return history_from_lists(payload["history"])


def complete_history(history: History, L: int) -> History:
    """`history` with NaN (per layer for the per-layer columns, a scalar otherwise) in every
    column of a sampled solve that it lacks, for every step. A checkpoint saved before a
    column existed would otherwise stay without it, since a step appends only the keys the
    history has. Left out: the net columns, which exist only when a net was given, and the
    columns the audit reads (`AUDITED_COLUMNS`), whose absence the audit reports and whose NaN it
    would read as a failure."""
    n_steps = len(history["outer_step"])
    skipped = set(NET_KEYS) | set(AUDITED_COLUMNS)
    missing = [k for k in HISTORY_KEYS if k not in history and k not in skipped]
    return history | {
        k: [np.full(L, np.nan) if k in _ARRAY_KEYS else float("nan") for _ in range(n_steps)]
        for k in missing
    }


def _to_payload(st: _SolverState, prob: _Problem) -> dict:
    """The checkpoint of `st`.  `meanfield_config` records the full section (every solver
    field, also those the cache hash leaves out) for provenance; nothing reads it back. The
    record (`_provenance`) is checked when the checkpoint is restored."""
    return {
        "meanfield_config": prob.cfg.model_dump(),
        **_provenance(prob),
        "outer": st.outer,
        "Phi": st.Phi,
        "Phi_hat": st.Phi_hat,
        "history": _history_to_lists(st.history),
        "eta": st.eta,
        "eta_hat": st.eta_hat.tolist(),
        "h2_last": list(st.h2_last),
        "eps_ref": list(st.eps_ref),
        "ess_ref": list(st.ess_ref),
        "mc_ref": list(st.mc_ref),
        "samplers": [s.state_dict() for s in st.samplers],
        "generator": st.gen.get_state(),
        "mse_net": st.mse_net,
        "net_Phi": st.net_Phi,
        "elapsed": st.elapsed,
    }


def _restore_state(
    prob: _Problem, payload: dict, gen: torch.Generator, path: Path, with_net: bool
) -> _SolverState:
    """Rebuild the samplers at the saved (Φ, Φ̂), load their states and the generator state.
    No warm-up: saved HMC chains are already equilibrated (importance draws need none)."""
    Phi, Phi_hat = payload["Phi"].to(F64), payload["Phi_hat"].to(F64)
    expected = (prob.L, prob.P, prob.P)
    if tuple(Phi.shape) != expected or tuple(Phi_hat.shape) != expected:
        raise ValueError(f"{path} holds kernels of shape {tuple(Phi.shape)}, expected {expected}")
    # The net diagnostics are fixed when a solve starts; continuing with a different net
    # setting would silently drop them or leave history columns of different lengths.
    if (payload["net_Phi"] is not None) != with_net:
        written, given = (
            ("with", "without") if payload["net_Phi"] is not None else ("without", "with")
        )
        raise ValueError(
            f"{path} was written {written} a net but solve was called {given} one; "
            "pass the same net (or none) as the original run, or delete the checkpoint"
        )
    samplers = _make_samplers(prob, Phi, Phi_hat, gen)
    for s, state in zip(samplers, payload["samplers"], strict=True):
        s.load_state_dict(state)
    # After the samplers: their construction draws from gen, the saved state must win.
    gen.set_state(payload["generator"].cpu())
    return _SolverState(
        outer=payload["outer"],
        Phi=Phi,
        Phi_hat=Phi_hat,
        samplers=samplers,
        gen=gen,
        eta=payload["eta"],
        eta_hat=np.array(payload["eta_hat"], dtype=float),
        h2_last=list(payload["h2_last"]),
        eps_ref=list(payload["eps_ref"]),
        # HMC checkpoints written before the importance sampler existed have no ess_ref, and
        # HMC never reads it.
        ess_ref=list(payload.get("ess_ref", [float("nan")] * prob.L)),
        # Older checkpoints have no mc_ref. The next inner ascent's first run sets it before
        # any step is judged against it, so it is saved for completeness only.
        mc_ref=list(payload.get("mc_ref", [float("nan")] * prob.L)),
        history=complete_history(history_from_lists(payload["history"]), prob.L),
        mse_net=payload["mse_net"],
        net_Phi=payload["net_Phi"],
        elapsed=payload["elapsed"],
    )


def _saved_state_path(checkpoint_dir: Path | None) -> Path | None:
    """final.pt if present, else the latest ckpt_*.pt, else None."""
    if checkpoint_dir is None:
        return None
    final = Path(checkpoint_dir) / FINAL_NAME
    if final.exists():
        return final
    return latest_checkpoint(checkpoint_dir, CKPT_PREFIX) if Path(checkpoint_dir).exists() else None


# ----------------------------------------------------------------------------- entry points
def solve(
    X: torch.Tensor,
    Y: torch.Tensor,
    L: int,
    lambda_w: float,
    lambda_r: float,
    phi: Activation,
    g: float,
    cfg: MeanFieldConfig,
    net: MLP | None = None,
    log: Log = print,
    checkpoint_dir: Path | None = None,
    config_hash: str = "",
    on_outer: OnOuter | None = None,
    readout_gain: float = 1.0,
    allow_unhealthy: bool = False,
    *,
    gamma: float,
    spatial: SpatialMeanfieldInputs | None = None,
    retry_no_saddle: bool = False,
) -> SolveResult:
    """Solve the saddle point of S(Φ, Φ̂) for a linear network, exactly.

    Only phi = `fct.activations.identity` with cfg.linear_single_site = "exact" is solved:
    NonlinearMeanFieldDeferred for any other phi and SampledLinearSingleSiteDisabled for
    "sampled", both before anything else happens (`require_exact_linear`).

    The single site is Gaussian, so the saddle-point equations are closed-form and are iterated
    by the damped Picard iteration of `fct.linear_meanfield` from the prior, with no sampling
    and no randomness; the settings are cfg.solver's linear_* fields. UnconvergedSolveError
    when it cannot converge (damping floor, sweep cap, a prior that is not normalisable, or
    tilts that keep failing to be normalisable: `fct.linear_meanfield._check_infinite_residuals`).
    The result is a SolveResult with no samplers and a history of EXACT_HISTORY_KEYS, one
    entry per sweep (NET_KEYS only when `net` is given, and train_mse_net None without one).

    With checkpoint_dir (requires config_hash): return its final.pt if present, else solve and
    write final.pt (the solve is short, so there are no intermediate checkpoints). Without
    checkpoint_dir nothing touches disk. `on_outer` is called with an `OuterSnapshot` after
    every sweep run in this call, including the sweeps of a spatial attempt that fails and is
    retried at a smaller damping (the history it is given restarts with each attempt). `net` is a
    single network (TypeError for an ensemble, BiasUnsupportedError for a net with biases, which
    the action does not describe), used only to compare: its kernels and train MSE enter the
    history.

    `readout_gain` is the c_r of the network's output c_r Vᵀφ/N (`network_constants`); it changes
    the constants the cfg leaves to follow the network, and so the result. `gamma` = D_out / N
    (keyword, required) weighs the readout determinant term (γ/2) ln det(αI + Φ_L); 0 drops it,
    the N → ∞ limit at fixed D_out (`run_meanfield` passes the network's, `solve_settings`).
    ValueError unless it is finite and >= 0. All P rows of X and Y are solved on, and alpha is
    computed from that P.

    Convergence: γ A feeds Φ_L back into the last tilt with a gain of about γ (Φ_L / (α + Φ_L))²
    per sweep. Where α is comparable with the kernels this is harmless; at γ near 1 with α far
    below them the damped Picard iteration's contraction per sweep tends to 1, and alone
    (cfg.solver.linear_accel "none") it can run to linear_max_sweeps, the Y = 0 reference solve
    first and then the data solve, before raising UnconvergedSolveError. (The per-mode saddle
    point itself is unique for every γ at L = 1.) The default, linear_accel "anderson",
    extrapolates over the last linear_anderson_depth sweeps (`fct.linear_meanfield._iterate`)
    and converges there in tens to hundreds of sweeps instead of thousands; the history's
    exact_accel says which sweeps were extrapolated.

    final.pt records the action version, the number of points, gamma and the effective constants
    (and the gain while the cfg leaves alpha or learning_prefactor to it, `_provenance`). A
    final.pt found is checked in this order: its config hash (`load_artefact`), its record (a
    record that differs or is missing, an earlier action, raises StaleCacheError), then the
    health audit (`audit_history`: UnhealthyCacheError if it fails the current health checks,
    unless `allow_unhealthy` logs the findings instead; MalformedHistoryError if it holds no
    history). The record covers what config_hash may not: here it is whatever the caller passes,
    so it need not cover the inputs, the readout or gamma at all (`run_meanfield` passes
    `meanfield_hash`, which covers the config, but not the dataset's values; it checks the
    dataset's sizes against the config).

    `spatial` (keyword, `fct.spatial_meanfield.spatial_meanfield_inputs` of the config on these
    points) solves the network of a spatial weight prior: Phi0 is its input kernel X K_in Xᵀ/D_in
    and the hidden spectra and the output kernel enter the action (`fct.linear_meanfield`). The
    result's Phi is then the plain kernel (1/N)<φᵀφ>, comparable with the net's, Phi_hat the tilt
    conjugate to the K-weighted C, and `result.spatial` holds C, the spectra and the dampings
    used (`SpatialRecord`, saved in final.pt). Its damping backs off: a failure is retried at
    linear_eta halved, down to linear_eta / 16 (`_solve_spatial`). StaleCacheError for a final.pt
    solved with spatial kernels when `spatial` is None, or the other way round.

    No saddle reached: a spatial solve that fails at every damping of the back-off with one of
    NO_SADDLE_REASONS, after accepting some sweeps, raises NoSaddleError, its `record` the finding
    with its key and provenance (`_no_saddle_record`). With checkpoint_dir that record is the
    solve's result, written to NO_SADDLE_FILE beside where final.pt would be: a later call with
    the same config_hash and record raises NoSaddleError from it without solving
    (StaleCacheError for a record of another hash or record), unless `retry_no_saddle`; a
    record of another reach version (`fct.no_saddle.NO_SADDLE_REACH_VERSION`) is solved again
    too. A solve that starts removes the record, so whatever it ends in, no old record outlives
    it; a final.pt found removes a record left beside it.
    """
    require_exact_linear(phi, cfg)
    _check_single_net(net)
    if checkpoint_dir is not None and not config_hash:
        raise ValueError("checkpoint_dir needs a non-empty config_hash to guard against reuse")
    prob = _make_problem(
        X, Y, L, lambda_w, lambda_r, phi, g, cfg, readout_gain, gamma=gamma, spatial=spatial
    )
    final = None if checkpoint_dir is None else Path(checkpoint_dir) / FINAL_NAME
    if final is not None and final.exists():
        payload = load_artefact(final, config_hash, prob.dev)
        _check_provenance(payload, prob, final)
        _check_spatial_matches(payload, spatial is not None, final)
        history = _payload_history(payload, final)
        check_cache_health(history, cfg.solver, final, allow_unhealthy, log)
        log(f"loaded finished solve from {final} ({len(history['outer_step'])} sweeps)")
        saved = payload.get("spatial")
        record = None if saved is None else SpatialRecord.from_payload(saved)
        Phi, Phi_hat = payload["Phi"].to(F64), payload["Phi_hat"].to(F64)
        # the solve never leaves a record beside its final.pt (it removes the record before it
        # solves); one here comes from older code, a hand-made file or a concurrent writer, and
        # the final.pt is the result
        (final.parent / NO_SADDLE_FILE).unlink(missing_ok=True)
        return SolveResult(Phi, Phi_hat, history, [], spatial=record)
    if final is not None:
        _clear_no_saddle(final.parent / NO_SADDLE_FILE, config_hash, prob, retry_no_saddle, log)
    try:
        result, net_Phi = _solve_exact(prob, net, log, on_outer)
    except NoSaddleError as err:
        err.record = _no_saddle_record(err.record, prob, config_hash or None)
        if final is not None:
            ns.write_record(final.parent / NO_SADDLE_FILE, err.record)
            log(f"wrote {final.parent / NO_SADDLE_FILE}")
        raise
    if final is not None:
        save_artefact(final, _exact_payload(result, net_Phi, prob), config_hash)
    return result


def _clear_no_saddle(path: Path, config_hash: str, prob: _Problem, retry: bool, log: Log) -> None:
    """Before a solve with a checkpoint_dir: NoSaddleError from a current record at `path` unless
    `retry`, StaleCacheError for a record of another config or record (unless `retry`), and
    otherwise (`retry`, or a record of another reach version) remove the record."""
    if not path.exists():
        return
    if not retry:
        record = _readable_no_saddle(path)
        reason = ns.stale_reason(record, {config_hash}, _provenance(prob), check_reach=False)
        if reason is not None:
            raise StaleCacheError(f"{path} {reason}; delete this file to solve again.")
        if not ns.outdated(record):
            raise NoSaddleError(_recorded_message(path, record), record)
        log(
            f"{path} was written by reach version {record['reach_version']} of the solver, this "
            f"is version {ns.NO_SADDLE_REACH_VERSION}: solving again"
        )
    path.unlink()


def _check_spatial_matches(payload: dict, spatial: bool, path: Path) -> None:
    """StaleCacheError unless the saved solve at `path` was solved with spatial kernels exactly
    when this call has them: its Phi would otherwise be read as the other kind of kernel."""
    if ("spatial" in payload) != spatial:
        solved = "with" if "spatial" in payload else "without"
        raise StaleCacheError(
            f"{path} was solved {solved} spatial kernels, but this call "
            f"{'has spatial kernels' if spatial else 'has none'}; use a fresh cache directory "
            "or delete this file."
        )


def _check_single_net(net: MLP | None) -> None:
    if isinstance(net, EnsembleMLP):
        raise TypeError(
            f"the solver compares with one network, got an ensemble of B={net.B}; "
            "pass one member (net.member(b))"
        )
    if net is not None and net.has_bias:
        raise BiasUnsupportedError(
            "the mean-field action describes the network without biases, but the net to "
            "compare with has them (net.bias)"
        )


def _net_reference(prob: _Problem, net: MLP | None) -> tuple[torch.Tensor | None, float | None]:
    """The net's kernels at the solver's inputs (float64) and its train MSE, or (None, None)."""
    if net is None:
        return None, None
    X_net = prob.X.to(net.dtype)
    net_Phi, _ = empirical_kernels(net, X_net)
    with torch.no_grad():
        _, Z = net(X_net)
    return net_Phi.to(F64), ((prob.Y - Z.to(F64)) ** 2).mean().item()


def _linear_problem(prob: _Problem) -> lin.LinearProblem:
    return lin.LinearProblem(
        Phi0=prob.Phi0,
        Y=prob.Y,
        L=prob.L,
        prior_scale=prob.prior_scale,
        g=prob.g,
        alpha=prob.alpha,
        rate_tilt=prob.rate_tilt,
        learning_prefactor=prob.lp,
        gamma=prob.gamma,
        spatial=prob.spatial,
    )


def _iteration_settings(c: SolverConfig) -> lin.IterationSettings:
    return lin.IterationSettings(
        tol=c.linear_tol,
        eta=c.linear_eta,
        eta_min=c.linear_eta_min,
        max_sweeps=c.linear_max_sweeps,
        accel=c.linear_accel,
        depth=c.linear_anderson_depth,
    )


@dataclass(frozen=True)
class _ExactSolve:
    """What one exact solve reads besides the sweeps: the problem (`_Problem` and its
    `LinearProblem`), the iteration settings, the net's kernels and train MSE (None without a
    net), and the callbacks."""

    prob: _Problem
    problem: lin.LinearProblem
    settings: lin.IterationSettings
    net_Phi: torch.Tensor | None
    mse_net: float | None
    log: Log
    on_outer: OnOuter | None

    @property
    def needs_plain(self) -> bool:
        """Whether a sweep's plain kernels are used: with spatial kernels they cost a pass over
        the modes, so they are formed only for the comparison with the net or a snapshot."""
        return self.net_Phi is not None or self.on_outer is not None


def _theory_mse(solve: _ExactSolve, C_last: torch.Tensor) -> float:
    """The train MSE of the theory's predictor at the last layer's order parameter: the kernel
    predictor Φ_L A Y (`_learning_pieces`), or with spatial kernels the readout of covariance
    K_out ⊗ C_L (`fct.linear_meanfield.readout_predictor`)."""
    if solve.problem.spatial is None:
        return _learning_pieces(solve.prob, C_last)[3]
    return ((solve.prob.Y - lin.readout_predictor(solve.problem, C_last)) ** 2).mean().item()


def _plain_kernels(problem: lin.LinearProblem, point: lin.Point) -> torch.Tensor:
    """The plain kernels (1/N)<φᵀφ> at `point`, the ones the net's kernels estimate: point.Phi
    itself without spatial kernels (C = Φ), else `spatial_solution`'s Phi."""
    if problem.spatial is None:
        return point.Phi
    return lin.spatial_solution(problem, point).Phi


def _exact_record(
    solve: _ExactSolve, k: int, elapsed: float, sweep: lin.Sweep, plain: torch.Tensor | None
) -> dict:
    """The history entry of sweep k (per-layer quantities as numpy arrays). The residual, step,
    error estimate and learned part are those of the iterated order parameter (C with spatial
    kernels); the comparison with the net is of the plain kernels `plain` (given with a net)."""
    rec = {
        "outer_step": k,
        "time": elapsed,
        "exact_resid": sweep.point.resid.copy(),
        "exact_step": sweep.step.copy(),
        "exact_error_estimate": sweep.error_estimate,
        "exact_learned": sweep.learned.copy(),
        "exact_learned_resolved": sweep.learned_resolved.copy(),
        "exact_prior_converged": sweep.prior_converged,
        "exact_eta": sweep.eta,
        "exact_n_halved": sweep.n_halved,
        "exact_accel": sweep.accelerated,
        "s_det": sweep.s_det,
        "train_mse_theory": _theory_mse(solve, sweep.point.Phi[-1]),
        "train_mse_net": solve.mse_net,
    }
    net_Phi, L = solve.net_Phi, solve.prob.L
    if net_Phi is not None:
        rec["align_net"] = np.array([kernel_alignment(plain[l], net_Phi[l]) for l in range(L)])
        rec["dist_net"] = np.array([relative_fro(plain[l], net_Phi[l]) for l in range(L)])
    return rec


def _recorder(solve: _ExactSolve) -> tuple[History, Callable[[int, lin.Sweep], None]]:
    """An empty history and the `on_sweep` callback of one solve attempt that fills it, logs
    and calls `on_outer` (whose snapshot holds the plain kernels and the tilts G(Φ));
    history["time"] counts from this call."""
    keys = [k for k in EXACT_HISTORY_KEYS if solve.net_Phi is not None or k not in NET_KEYS]
    history: History = {k: [] for k in keys}
    t_start = time.time()

    def on_sweep(k: int, sweep: lin.Sweep) -> None:
        plain = _plain_kernels(solve.problem, sweep.point) if solve.needs_plain else None
        rec = _exact_record(solve, k, time.time() - t_start, sweep, plain)
        for key in keys:
            history[key].append(rec[key])
        if k % solve.prob.solver.log_int == 0:
            solve.log(
                f"sweep {k}: residual {sweep.point.resid.max():.3g}, kernel change per unit "
                f"damping {sweep.step.max():.3g}, eta {sweep.eta:g}"
                + (" (Anderson)" if sweep.accelerated else "")
            )
        if solve.on_outer is not None:
            snapshot = {key: list(v) for key, v in history.items()}
            new_tilts = sweep.point.Phi_hat_new.clone()
            spatial = solve.problem.spatial is not None
            solve.on_outer(OuterSnapshot(k, snapshot, plain.clone(), new_tilts, spatial))

    return history, on_sweep


def _solve_exact(
    prob: _Problem, net: MLP | None, log: Log, on_outer: OnOuter | None
) -> tuple[SolveResult, torch.Tensor | None]:
    """Run the exact linear iteration, recording the history; also returns the net's kernels
    (None without a net) for the payload. The Y = 0 reference solve runs first and is logged;
    history["time"] counts from its end, so it times the data solve alone. With spatial kernels
    the solve backs off its damping (`_solve_spatial`)."""
    net_Phi, mse_net = _net_reference(prob, net)
    problem, settings = _linear_problem(prob), _iteration_settings(prob.solver)
    solve = _ExactSolve(prob, problem, settings, net_Phi, mse_net, log, on_outer)
    if problem.spatial is not None:
        return _solve_spatial(solve), net_Phi
    reference = lin.reference_saddle(problem, settings, log)
    history, on_sweep = _recorder(solve)
    try:
        last = lin.solve_linear(problem, settings, on_sweep, reference)
    except lin.LinearIterationError as err:
        raise UnconvergedSolveError(str(err)) from err
    log(f"exact linear solve converged in {len(history['outer_step'])} sweeps")
    return SolveResult(last.Phi, last.Phi_hat_new, history, []), net_Phi


# A spatial solve that fails for one of `SPATIAL_RETRY_REASONS` is retried with linear_eta
# halved, at most this many times (down to eta / 16): where a larger first step leads the
# iteration into tilts it cannot recover from, a smaller one can take another path.
SPATIAL_ETA_HALVINGS = 4
# The failures a smaller starting damping can cure: the non-normalisable and rising-residual
# kinds. The non-normalisable window is the one a wide (penalty-floored) spectrum gives at eta = 1
# although a smaller eta converges (tests/test_linear_spatial.py pins one, where eta = 1/8 does);
# the damping floor is reached on non-normalisable trial tilts or on a rising residual. Not
# retried: the sweep cap (a smaller damping only converges more slowly), a prior that is not
# normalisable (it does not depend on the damping) and a non-finite residual. Where no saddle
# point is reachable the retries cost about five times the sweeps of one failed attempt (50
# sweeps each for the window).
SPATIAL_RETRY_REASONS = frozenset(
    {
        lin.IterationFailure.NOT_NORMALISABLE_WINDOW,
        lin.IterationFailure.DAMPING_FLOOR,
        lin.IterationFailure.RESIDUAL_ROSE,
    }
)
# The failures that, once every damping of the back-off has failed after accepting some sweeps,
# mean the iteration reached no saddle point from the prior: the retried kinds, since the back-off
# has already given each the smaller steps that cure a mere overshoot. Recorded as the solve's
# result (`NoSaddleError`, NO_SADDLE_FILE), which says no more than that: a warm start or a
# continuation may still reach a saddle. Not recorded (UnconvergedSolveError): the sweep cap (a
# slow iteration), a non-finite residual (a numerical fault), a prior that is not normalisable (a
# configuration error), a back-off cut short by linear_eta_min (not every damping was tried), an
# attempt that accepted no sweep (nothing was reached to measure), and any failure of the
# isotropic solve, which does not back off.
NO_SADDLE_REASONS = SPATIAL_RETRY_REASONS
NO_SADDLE_FILE = ns.NO_SADDLE_FILE


def spatial_dampings(settings: lin.IterationSettings) -> list[float]:
    """The dampings a spatial solve tries, in order: linear_eta and its halvings down to
    linear_eta / 2**SPATIAL_ETA_HALVINGS, leaving out those below linear_eta_min (linear_eta
    itself is always tried)."""
    etas = [settings.eta / 2**k for k in range(SPATIAL_ETA_HALVINGS + 1)]
    return [etas[0]] + [eta for eta in etas[1:] if eta >= settings.eta_min]


def backed_off[T](
    settings: lin.IterationSettings,
    attempt: Callable[[lin.IterationSettings], T],
    log: Log,
    what: str = "exact linear solve",
) -> tuple[T, float]:
    """`attempt(settings)` at each damping of `spatial_dampings` in turn, and the first result
    with the damping it was reached at. An attempt that raises LinearIterationError for one of
    SPATIAL_RETRY_REASONS (the non-normalisable window, the damping floor on non-normalisable
    tilts, and the damping floor on a rising residual: the failures a smaller starting damping
    can cure) is logged ("`what` failed at linear_eta=...; halving linear_eta") and retried at
    the next damping. A failure of another kind (the sweep cap, a prior that is not normalisable,
    a non-finite residual), or at the last damping, is raised with the dampings tried in
    `dampings` and a note naming its kind and them."""
    etas = spatial_dampings(settings)
    for i, eta in enumerate(etas):
        try:
            return attempt(replace(settings, eta=eta)), eta
        except lin.LinearIterationError as err:
            if i == len(etas) - 1 or err.reason not in SPATIAL_RETRY_REASONS:
                err.dampings = tuple(etas[: i + 1])
                tried = ", ".join(f"{e:g}" for e in err.dampings)
                err.add_note(f"{err.reason.value}; tried linear_eta {tried}")
                raise
            log(
                f"{what} failed at linear_eta={eta:g} ({err.reason.value}: {err}); halving "
                f"linear_eta to {etas[i + 1]:g}"
            )
    raise AssertionError("spatial_dampings is never empty")


def spatial_reference(
    problem: lin.LinearProblem, settings: lin.IterationSettings, log: Log
) -> tuple[lin.Reference, float | None]:
    """The Y = 0 reference solve, its damping backed off (`backed_off`), and the damping it
    converged at. If it does not converge, the last failed reference, its failure naming the
    kind and the dampings tried and its sweeps those of the last attempt
    (ReferenceSolveFailedWarning once, the learned part undefined), and None."""
    failed: list[lin.Reference] = []

    def attempt(damped: lin.IterationSettings) -> lin.Reference:
        with warnings.catch_warnings():  # warned about once, below, if the back-off fails
            warnings.simplefilter("ignore", lin.ReferenceSolveFailedWarning)
            reference = lin.reference_saddle(problem, damped, log)
        if reference.Phi is None:
            failed.append(reference)
            raise lin.LinearIterationError(reference.failure, reference.reason)
        return reference

    try:
        return backed_off(settings, attempt, log, "Y = 0 reference solve")
    except lin.LinearIterationError as err:
        failure = f"{err} ({err.__notes__[-1]})"
        warnings.warn(
            f"the Y = 0 reference solve did not converge ({failure}); the learned part is "
            "undefined",
            lin.ReferenceSolveFailedWarning,
            stacklevel=2,
        )
        return lin.Reference(None, failed[-1].n_sweeps, failure, reason=err.reason), None


def _solve_spatial(solve: _ExactSolve) -> SolveResult:
    """The exact solve with spatial kernels, its damping backed off (`backed_off`): the history
    is that of the attempt that converged; UnconvergedSolveError, naming the failure's kind and
    the dampings tried, if none does, and its NoSaddleError for a kind of NO_SADDLE_REASONS
    (record: `_no_saddle_finding`). The Y = 0 reference backs off on its own
    (`spatial_reference`). The result's Phi is the plain kernel; its `spatial` record holds C,
    the spectra and the dampings used."""
    reference, reference_eta = spatial_reference(solve.problem, solve.settings, solve.log)
    histories: list[History] = []
    last_point: list[lin.Point] = []  # of the last accepted sweep of the latest attempt

    def attempt(settings: lin.IterationSettings) -> lin.Point:
        history, on_sweep = _recorder(solve)
        histories.append(history)
        last_point.clear()

        def keep_last(k: int, sweep: lin.Sweep) -> None:
            last_point[:] = [sweep.point]
            on_sweep(k, sweep)

        return lin.solve_linear(solve.problem, settings, keep_last, reference)

    try:
        last, eta = backed_off(solve.settings, attempt, solve.log)
    except lin.LinearIterationError as err:
        message = f"{err} ({err.__notes__[-1]})"
        if err.reason not in NO_SADDLE_REASONS:
            raise UnconvergedSolveError(message) from err
        unrecorded = _not_a_finding(err, last_point, solve.settings.eta_min)
        if unrecorded is not None:
            raise UnconvergedSolveError(f"{message}; {unrecorded}") from err
        sweeps = len(histories[-1]["outer_step"])
        finding = _no_saddle_finding(solve.problem, err, last_point[0], sweeps)
        raise NoSaddleError(f"{ns.NO_SADDLE_OUTCOME}: {message}", finding) from err
    history = histories[-1]
    n_sweeps = len(history["outer_step"])
    solve.log(f"exact linear solve converged in {n_sweeps} sweeps at linear_eta={eta:g}")
    solution = lin.spatial_solution(solve.problem, last)
    record = SpatialRecord(
        C=solution.C,
        hidden=solve.problem.spatial.hidden,
        output_eigvals=solve.problem.spatial.output.eigvals,
        eta=eta,
        reference_eta=reference_eta,
    )
    return SolveResult(solution.Phi, last.Phi_hat_new, history, [], spatial=record)


def _not_a_finding(
    err: lin.LinearIterationError, last_point: list[lin.Point], eta_min: float
) -> str | None:
    """Why a failure of a NO_SADDLE_REASONS kind is not recorded as no saddle reached, or None
    when it is: the back-off must have tried all of its SPATIAL_ETA_HALVINGS + 1 dampings
    (linear_eta_min can cut it short), the last of them must lie above linear_eta_min (at
    eta_min itself an attempt cannot halve its damping once, so the full back-off would be only
    nominal), and the last attempt must have accepted a sweep, the point whose margins the record
    reports."""
    full = SPATIAL_ETA_HALVINGS + 1
    if len(err.dampings) < full:
        return (
            f"not recorded as no saddle reached: the back-off tried {len(err.dampings)} of its "
            f"{full} dampings (linear_eta_min cuts it short)"
        )
    if err.dampings[-1] <= eta_min:
        return (
            f"not recorded as no saddle reached: its last damping {err.dampings[-1]:g} is not "
            f"above linear_eta_min={eta_min:g}, so it could not be halved"
        )
    if not last_point:
        return "not recorded as no saddle reached: the last attempt accepted no sweep"
    return None


def _no_saddle_finding(
    problem: lin.LinearProblem, err: lin.LinearIterationError, last: lin.Point, sweeps: int
) -> dict:
    """What a spatial solve that reached no saddle point learned, as JSON-ready values: the kind
    (`IterationFailure` name), the message, the dampings tried, the per-layer margins
    min_q λ_min(I + λ_q S T S) at `last`, the last accepted sweep of the last attempt
    (`lin.saddle_margins`; a non-finite margin as None, `ns.finite_margins`), the smallest
    finite one, and that attempt's accepted sweeps."""
    margins, smallest = ns.finite_margins(lin.saddle_margins(problem, last).tolist())
    return {
        "outcome": ns.NO_SADDLE_OUTCOME,
        "kind": err.reason.name,
        "message": str(err),
        "dampings": list(err.dampings),
        "margins": margins,
        "min_margin": smallest,
        "sweeps": sweeps,
    }


def _no_saddle_record(finding: dict, prob: _Problem, config_hash: str | None) -> dict:
    """The contents of no_saddle.json: the finding (`_no_saddle_finding`), the key it is valid
    under (the solve's config hash), the record a final.pt of the same solve would carry
    (`_provenance`: the action version, points, gamma, constants), how the saddle was looked for
    (the reach version, the cold start from the prior and the solver settings the exact solve
    reads, EXACT_LINEAR_FIELDS: the sampler's fields mean nothing here and may be infinite, which
    strict JSON refuses), the spatial solve version and the code version
    (`fct.no_saddle.code_version`)."""
    return {
        **finding,
        "config_hash": config_hash,
        **_provenance(prob),
        "reach_version": ns.NO_SADDLE_REACH_VERSION,
        "start": ns.START_COLD,
        "solver": prob.cfg.solver.model_dump(mode="json", include=set(EXACT_LINEAR_FIELDS)),
        "spatial_version": SPATIAL_MEANFIELD_VERSION,
        "code_version": ns.code_version(),
    }


no_saddle_summary = ns.summary


def _solve_record(
    constants: dict[str, float],
    cfg: MeanFieldConfig,
    readout_gain: float,
    gamma: float,
    n_points: int,
) -> dict[str, float | int]:
    """What a saved solve is matched on besides its config hash: the action version, the number
    of points solved on, gamma and the effective constants (`_effective_constants`), which with
    the inputs define the problem; and the readout gain while cfg leaves alpha or
    learning_prefactor to it (with both set the gain changes nothing)."""
    record: dict[str, float | int] = {
        "action_version": MEANFIELD_ACTION_VERSION,
        "n_points": n_points,
        "gamma": gamma,
    }
    if cfg.alpha is None or cfg.learning_prefactor is None:
        record["readout_gain"] = float(readout_gain)  # before the constants it sets: the cause
    return record | constants


def _provenance(prob: _Problem) -> dict[str, float | int]:
    """`_solve_record` of the problem `prob` solves."""
    constants = {
        "prior_scale": prob.prior_scale,
        "alpha": prob.alpha,
        "rate_tilt": prob.rate_tilt,
        "learning_prefactor": prob.lp,
    }
    return _solve_record(constants, prob.cfg, prob.readout_gain, prob.gamma, prob.P)


class SolveSettings(NamedTuple):
    """What `run_meanfield` derives from the config besides the inputs: the meanfield section
    with beta resolved (`resolve_beta`), the readout gain of the action, gamma = D_out / net.N
    and the number of points solved on."""

    meanfield: MeanFieldConfig
    readout_gain: float
    gamma: float
    n_points: int


def solve_settings(cfg: Config, P: int, d_out: int) -> SolveSettings:
    """`SolveSettings` of `cfg` for a dataset of P points and d_out outputs: the one place both
    `run_meanfield` and `_config_provenance` derive them, so the record a loader expects is the
    record the solve writes. ReadoutUnsupportedError for a readout the action does not describe,
    ValueError when n_points exceeds P, and when the config has a negativity penalty
    (`require_no_negativity_penalty`)."""
    require_no_negativity_penalty(cfg)
    return SolveSettings(
        meanfield=cfg.meanfield.model_copy(update={"beta": resolve_beta(cfg)}),
        readout_gain=action_readout_gain(cfg.net.readout, d_out),
        gamma=d_out / cfg.net.N,
        n_points=cfg.meanfield.points(P, cfg.net.phi),
    )


def _config_provenance(cfg: Config) -> dict[str, float | int]:
    """`_solve_record` of the solve `run_meanfield` makes of `cfg`, from the config alone (the
    sizes of its dataset are those of cfg.data, which `run_meanfield` checks)."""
    _, d_out = task_dims(cfg.data)
    s = solve_settings(cfg, cfg.data.P, d_out)
    lambdas = (cfg.train.weight_lambda, cfg.train.rate_lambda)
    constants = _effective_constants(s.meanfield, *lambdas, s.n_points, d_out, s.readout_gain)
    return _solve_record(constants, s.meanfield, s.readout_gain, s.gamma, s.n_points)


def _check_provenance(payload: dict, prob: _Problem, path: Path) -> None:
    """`_check_record` against the record of `prob`."""
    _check_record(payload, _provenance(prob), path)


def _check_record(payload: dict, wanted: dict[str, float | int], path: Path) -> None:
    """StaleCacheError if the saved solve at `path` lacks an entry of the record `wanted` (it was
    written by an earlier action, which recorded less) or holds another value for one."""
    mismatch = _record_mismatch(payload, wanted)
    if mismatch is not None:
        raise StaleCacheError(
            f"{path} {mismatch}; use a fresh cache directory or delete this file."
        )


def _record_mismatch(payload: dict, wanted: dict[str, float | int]) -> str | None:
    """Why the payload's record is not `wanted` (the first entry that differs or is missing), or
    None when it is."""
    for key, value in wanted.items():
        if key not in payload:
            return (
                f"has no {key} recorded: it was solved under an earlier mean-field action (this "
                f"one is version {MEANFIELD_ACTION_VERSION})"
            )
        if payload[key] != value:
            return f"was solved with {key}={payload[key]!r} but this call has {key}={value!r}"
    return None


def record_matches(payload: dict, cfg: Config) -> bool:
    """Whether a saved solve's record is the one `run_meanfield` writes for cfg
    (`_config_provenance`): what `load_meanfield` checks after the hash, for listings that must
    agree with it. False also for a config whose record cannot be formed (n_points above P, a
    readout the action does not describe), which no saved solve can match."""
    try:
        wanted = _config_provenance(cfg)
    except ValueError:
        return False
    return _record_mismatch(payload, wanted) is None


def _exact_payload(result: SolveResult, net_Phi: torch.Tensor | None, prob: _Problem) -> dict:
    """final.pt of an exact solve. `net_Phi` is what `fct.exp` reads to tell a solve made
    without the net; `meanfield_config` records the full section for provenance and
    `_provenance` the record (action version, points, gamma, constants), which `solve` and
    `load_meanfield` check on loading. A spatial solve adds "spatial" (`SpatialRecord`, read by
    `load_spatial_meanfield`); its "Phi" is the plain kernel."""
    payload = {
        "single_site": "exact",
        "meanfield_config": prob.cfg.model_dump(),
        **_provenance(prob),
        "Phi": result.Phi,
        "Phi_hat": result.Phi_hat,
        "history": _history_to_lists(result.history),
        "net_Phi": net_Phi,
    }
    if result.spatial is not None:
        payload["spatial"] = result.spatial.to_payload()
    return payload


def _solve_sampled(
    X: torch.Tensor,
    Y: torch.Tensor,
    L: int,
    lambda_w: float,
    lambda_r: float,
    phi: Activation,
    g: float,
    cfg: MeanFieldConfig,
    net: MLP | None = None,
    log: Log = print,
    checkpoint_dir: Path | None = None,
    config_hash: str = "",
    on_outer: OnOuter | None = None,
    allow_unhealthy: bool = False,
    *,
    gamma: float,
) -> SolveResult:
    """The sampled solve: not reachable from the public API (`solve` raises for every case it
    would serve: a nonlinear phi, or a linear one with linear_single_site="sampled"), and kept
    with its tests so that it is in working order once those cases are enabled.

    Solve  min_Φ max_Φ̂ S(Φ, Φ̂)  by Algorithm 1 of arXiv:2502.07998 with the
    single-site expectations estimated by persistent HMC (cfg.solver.sampler="hmc") or by
    importance sampling from the prior ("importance").

    Step sizes are dimensionless: with c_l = tr(Φ_l)/P,
        Φ̂_l += eta_phihat_l · ∂S/∂Φ̂_l / c_l²      (Φ̂ has units of 1/Φ)
        Φ_l  -= eta_phi      · Φ_l ∂S/∂Φ_l Φ_l      (clipped to ||ΔΦ_l|| ≤ max_rel_step ||Φ_l||)
    (solver.phi_step_scale="trace": Φ_l -= eta_phi · ∂S/∂Φ_l · c_l², the same step when
    Φ_l = c_l I), and are adapted: every sampler run also validates the step taken before it.
    If the HMC chains show divergences (> max_div_frac of transitions) or resets, the
    importance ESS fraction drops below min_ess_drop times that of the point before, the MC
    error per transition grows beyond max_mc_err_growth times that of the point before, or the
    sample scale ||h||²/P jumps by more than max_h2_growth or exceeds max_h2_prior_ratio times
    the prior's, the step is reverted (kernel and chain state) and its step size halved; so is
    an inner step that raised the layer's inner residual by more than the convergence
    tolerance of the point before it (inner_step_control="progress"; not below
    eta_min_rel · eta_phihat). Otherwise the step size grows by eta_grow up to eta_max (outer)
    or eta_max_phihat (inner).  The outer-gradient run validates the inner ascent's last step
    in the same way; at the step-size floor of inner_step_control="progress" the step is
    dropped, back to the validated point before it. UnhealthySolveError when backtracking
    cannot cure a run (inner or outer). This keeps the iteration on the normalisable side of
    the tilt.  With inner_start="target" every inner ascent of the last layer starts from its
    Stein target -2c A Y Yᵀ A + γ A at the current Φ_L, which makes the last layer's outer step a
    damped stochastic Picard step; its convergence measure is then history["picard_resid"]
    (`_start_last_tilt_at_target`).
    The settings are cfg.solver's.
    Under importance sampling every accepted point (the initial one, each validated inner
    step, each outer-gradient run) must have ESS fraction >= min_ess_frac, else
    InadequateSamplerError: the prior proposal does not suit the problem.
    The inner loop stops when every layer's residual ||⟨ψψᵀ⟩-Φ||/||Φ|| is below
    max(inner_tol, inner_tol_mc × its own Monte Carlo error): below that it is noise.

    phi is a callable: any elementwise activation without tilt projection; with it (the
    default) one whose normalisability rule is known (`fct.hmc.tilt_rule`: tanh, sigmoid,
    relu, `fct.activations.identity`), else ValueError. The tilt tripwire: a solve whose Φ̂
    fixed-point residual stays >= cfg.solver.tilt_tripwire_resid over the last
    cfg.solver.tilt_tripwire_steps outer steps (in some layer, at their largest) raises
    UnconvergedSolveError; it catches a lost tilt and is not a convergence test.  All
    randomness comes from one torch.Generator seeded with cfg.solver.seed on X's device.

    With checkpoint_dir (requires config_hash): return its final.pt if present, else resume
    from its latest ckpt_*.pt if present; write ckpt_<outer:05d>.pt every cfg.solver.save_int
    outer steps, and final.pt at the end (which then replaces the checkpoints); each holds
    cfg in full for provenance.  A saved state must have been written with a net iff `net`
    is given.  Without checkpoint_dir, nothing touches disk.

    `on_outer`, if given, is called with an `OuterSnapshot` after every outer step run in this
    call (not for steps restored from a checkpoint, and not at all for a loaded final.pt), for
    live plots.  It only observes: it receives copies, draws nothing from the generator, and
    runs after the step's history entry and before its checkpoint is written, so results are
    identical with and without it, except that the time it takes is charged to history["time"] of
    the following steps.  An exception it raises stops the solve.

    `net` is a single network: TypeError for an ensemble (`fct.model.EnsembleMLP`); pass
    one of its members (`net.member(b)`). `gamma` weighs the readout determinant term, as in
    `solve`; checkpoints and final.pt carry and check the record of `solve` (`_provenance`).
    """
    _check_single_net(net)
    if checkpoint_dir is not None and not config_hash:
        raise ValueError("checkpoint_dir needs a non-empty config_hash to guard against reuse")
    t_call = time.time()
    prob = _make_problem(X, Y, L, lambda_w, lambda_r, phi, g, cfg, gamma=gamma)
    gen = torch.Generator(device=prob.dev).manual_seed(cfg.solver.seed)

    saved = _saved_state_path(checkpoint_dir)
    if saved is None:
        st = _fresh_state(prob, net, gen, log)
    else:
        payload = load_artefact(saved, config_hash, prob.dev)
        _check_provenance(payload, prob, saved)
        if saved.name == FINAL_NAME:
            history = _payload_history(payload, saved)
            check_cache_health(history, cfg.solver, saved, allow_unhealthy, log)
        st = _restore_state(prob, payload, gen, saved, with_net=net is not None)
        if saved.name == FINAL_NAME:
            log(f"loaded finished solve from {saved} ({st.outer} outer steps)")
            return SolveResult(st.Phi, st.Phi_hat, st.history, st.samplers)
        log(f"resumed from {saved} at outer step {st.outer}")

    t_start = t_call - st.elapsed
    while st.outer < cfg.solver.n_outer:
        _outer_step(prob, st, t_start, log)
        st.elapsed = time.time() - t_start
        if on_outer is not None:
            on_outer(_snapshot(st))
        if checkpoint_dir is not None and st.outer % cfg.solver.save_int == 0:
            write_checkpoint(
                checkpoint_dir,
                CKPT_PREFIX,
                st.outer,
                _to_payload(st, prob),
                config_hash,
                CKPT_WIDTH,
            )
    _check_tilt_tripwire(st.history, cfg.solver.tilt_tripwire_resid, cfg.solver.tilt_tripwire_steps)
    if checkpoint_dir is not None:
        _save_final(Path(checkpoint_dir), _to_payload(st, prob), config_hash)
    return SolveResult(st.Phi, st.Phi_hat, st.history, st.samplers)


def _check_tilt_tripwire(history: History, resid_max: float, n_steps: int) -> None:
    """UnconvergedSolveError if, in some layer, the largest Stein fixed-point residual of Φ̂
    over the last n_steps outer steps is >= resid_max: a tilt lost (near 0, residual near 1) or
    far off its fixed point, which must not stand in for a saddle point (no final.pt is written;
    the checkpoints stay for inspection). The largest, so a residual oscillating around the
    tripwire trips it. Passing is not evidence of convergence."""
    last = np.asarray(history["phihat_fp_resid_stein"][-n_steps:], dtype=float)  # (k, L)
    resid = last.max(axis=0)
    if not (resid < resid_max).all():
        projected = history.get("tilt_projected_rel", [None])[-1]
        raise UnconvergedSolveError(
            f"tilt tripwire: the largest Stein fixed-point residual of Phi_hat over the last "
            f"{len(last)} outer steps is {np.array2string(resid, precision=3)} per layer "
            f"(tilt_tripwire_resid={resid_max:g}), so Phi_hat has lost its tilt or is far from "
            f"its fixed point; the tilt projection changed Phi_hat by {projected} (relative, per "
            "layer) in the last step. Check the sampler and step-size diagnostics, run more "
            "outer steps, or raise solver.tilt_tripwire_resid to accept the result"
        )


def _save_final(checkpoint_dir: Path, payload: dict, config_hash: str) -> None:
    """Write final.pt, then delete the checkpoints: final.pt supersedes them (the last one
    holds the same payload, which is large at production size)."""
    save_artefact(checkpoint_dir / FINAL_NAME, payload, config_hash)
    for ckpt in checkpoint_dir.glob(f"{CKPT_PREFIX}*.pt"):
        ckpt.unlink()


def meanfield_hash(cfg: Config) -> str:
    return cfg.section_hash("data", "net", "train", "meanfield")


def _as_one_network(cfg: Config) -> Config:
    """cfg with net.B = 1: the config of one member of its ensemble. The same as
    `fct.train.with_ensemble_size(cfg, 1)`, written out because fct.train is a heavy import
    this module does not otherwise need."""
    return cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 1})})


def theory_hash(cfg: Config) -> str:
    """The key of cfg's theory-only solve (`run_theory_meanfield`): `meanfield_hash` of cfg as one
    network (net.B = 1). The theory depends on no member and not on the ensemble size, while B
    enters the net section's hash whenever it is not 1; at B = 1 the key does not change when an
    ensemble grows. The other sections stay in it. For B = 1 it is `meanfield_hash`, so a single
    network's solve and its theory share one cache entry."""
    return meanfield_hash(_as_one_network(cfg))


def run_meanfield(
    cfg: Config,
    dataset: Dataset,
    net: MLP,
    cache_dir: Path,
    log: Log = print,
    on_outer: OnOuter | None = None,
    allow_unhealthy: bool = False,
    retry_no_saddle: bool = False,
) -> SolveResult:
    """Solve on every training point (or the first cfg.meanfield.n_points of them, a subset
    problem whose alpha is that of those points, which is logged), caching under
    CACHE_DIR/meanfield (returns final.pt if present, once its hash, record and health audit
    pass: `solve` raises StaleCacheError, then UnhealthyCacheError, unless `allow_unhealthy`
    logs the findings instead).
    The constants of the action follow the network (`network_constants`, beta from
    `resolve_beta`) unless `meanfield` sets them; the readout determinant term has
    gamma = D_out / net.N. `on_outer` is passed to `solve`. A config with a spatial prior is
    solved with its spatial kernels (`spatial_meanfield_inputs` on the points solved), so the
    result's Phi is the plain kernel and `result.spatial` holds C and the spectra (`solve`).
    Raises, before any file access: BiasUnsupportedError for a net with biases (net.bias),
    OnlineUnsupportedError for an online run (train.batch_size),
    NonlinearMeanFieldDeferred unless cfg.net.phi is "id", SampledLinearSingleSiteDisabled for a linear one solved "sampled"
    (`require_exact_linear`), ValueError if the dataset's P or D_out is not the config's (the
    cache hash describes the config), NegativityPenaltyUnsupportedError if
    cfg.train.neg_lambda > 0, ReadoutUnsupportedError if cfg.net.readout is neither "N"
    nor "sqrt_D_over_N" (the gain enters the constants, `network_constants`), ValueError if
    n_points exceeds P, and SpatialPriorUnsupportedError for a spatial prior on a solve that is
    not the exact linear one (`_run_settings`).
    A spatial solve that reaches no saddle point by its back-off raises NoSaddleError and
    records it in CACHE_DIR/meanfield/no_saddle.json, which a later call raises from without
    solving unless `retry_no_saddle` (`solve`)."""
    return _run_config(
        cfg,
        dataset,
        net=net,
        cache_dir=cache_dir,
        config_hash=meanfield_hash(cfg),
        log=log,
        on_outer=on_outer,
        allow_unhealthy=allow_unhealthy,
        retry_no_saddle=retry_no_saddle,
    )


def run_theory_meanfield(
    cfg: Config,
    dataset: Dataset,
    cache_dir: Path,
    log: Log = print,
    allow_unhealthy: bool = False,
    retry_no_saddle: bool = False,
) -> SolveResult:
    """The theory alone: `run_meanfield` with no net, cached under `theory_hash` (the solve of cfg
    as one network) in CACHE_DIR/meanfield/final.pt, so one solve serves every member of an
    ensemble and does not move when the ensemble grows. Its history has no comparison with a
    net (no NET_KEYS, train_mse_net None). A final.pt found under that key is reused, also one
    written by a single network's solve with its net (the same theory, plus the comparison).
    The refusals, errors and the no-saddle record are `run_meanfield`'s; read the result with
    `load_theory_meanfield`."""
    return _run_config(
        cfg,
        dataset,
        net=None,
        cache_dir=cache_dir,
        config_hash=theory_hash(cfg),
        log=log,
        on_outer=None,
        allow_unhealthy=allow_unhealthy,
        retry_no_saddle=retry_no_saddle,
    )


def _run_config(
    cfg: Config,
    dataset: Dataset,
    *,
    net: MLP | None,
    cache_dir: Path,
    config_hash: str,
    log: Log,
    on_outer: OnOuter | None,
    allow_unhealthy: bool,
    retry_no_saddle: bool,
) -> SolveResult:
    """`solve` of cfg on its dataset (its first n_points points), cached under
    CACHE_DIR/meanfield with `config_hash`."""
    settings = _run_settings(cfg, dataset)
    P, n = dataset.x.shape[0], settings.n_points
    if n < P:
        log(
            f"meanfield.n_points={n} of the P={P} training points: a subset problem, its alpha "
            f"from those {n} points, not the network's"
        )
    return solve(
        dataset.x[:n],
        dataset.y[:n],
        cfg.net.L,
        cfg.train.weight_lambda,
        cfg.train.rate_lambda,
        get_phi(cfg.net.phi),
        cfg.net.g,
        settings.meanfield,
        net=net,
        log=log,
        checkpoint_dir=cache_paths(cache_dir).meanfield,
        config_hash=config_hash,
        on_outer=on_outer,
        readout_gain=settings.readout_gain,
        allow_unhealthy=allow_unhealthy,
        gamma=settings.gamma,
        spatial=_spatial_inputs(cfg, dataset, n),
        retry_no_saddle=retry_no_saddle,
    )


def _run_settings(cfg: Config, dataset: Dataset) -> SolveSettings:
    """`solve_settings` of cfg for its own dataset, after the refusals `run_meanfield` makes
    before any file access, in its order: a phi or single site that is not solved exactly
    (`require_exact_linear`), a dataset of other sizes than the config's, a readout the action
    does not describe or n_points above P (`solve_settings`), and a spatial prior on a solve
    that is not the exact linear one. That last refusal is not reached while
    `require_exact_linear` refuses every other solve; it keeps the sampled solver, which knows
    only the iid prior, from a spatial config once nonlinear solves are enabled. A net with
    biases (net.bias) is refused first, BiasUnsupportedError: the action has none, and an
    online run (train.batch_size) next, OnlineUnsupportedError: the action is that of one fixed
    dataset."""
    refuse_bias(cfg.net, "the mean-field theory")
    refuse_online(cfg.train, "the mean-field theory (train.batch_size)")
    require_exact_linear(cfg.net.phi, cfg.meanfield)
    D_out = check_dataset_sizes(cfg, dataset)
    settings = solve_settings(cfg, dataset.x.shape[0], D_out)
    if cfg.spatial is not None and not cfg.meanfield.is_exact_linear(cfg.net.phi):
        raise SpatialPriorUnsupportedError(
            "the spatial prior is solved by the exact linear solve only (net.phi = 'id', "
            "meanfield.linear_single_site = 'exact'); the sampled solver has the iid prior alone"
        )
    return settings


def _spatial_inputs(cfg: Config, dataset: Dataset, n_points: int) -> SpatialMeanfieldInputs | None:
    """`spatial_meanfield_inputs` of cfg on its first n_points points, None without a spatial
    prior. Built on the CPU, where the populations' kernels are (`_make_problem` moves them to
    the solve's device)."""
    if cfg.spatial is None:
        return None
    on_cpu = replace(dataset, x=dataset.x.cpu(), y=dataset.y.cpu())
    return spatial_meanfield_inputs(cfg, on_cpu, n_points)


def linear_problem(
    X: torch.Tensor,
    Y: torch.Tensor,
    L: int,
    lambda_w: float,
    lambda_r: float,
    g: float,
    cfg: MeanFieldConfig,
    readout_gain: float = 1.0,
    *,
    gamma: float,
    spatial: SpatialMeanfieldInputs | None = None,
) -> lin.LinearProblem:
    """The `fct.linear_meanfield.LinearProblem` that `solve` iterates for these arguments (phi =
    id): the same constants, built by the same code, for solvers of the same action that are not
    `solve` (`fct.ansatz_meanfield`). Its arguments are `solve`'s; `require_exact_linear` refuses
    a cfg that is not solved exactly (linear_single_site "sampled") first."""
    require_exact_linear(identity, cfg)
    return _linear_problem(
        _make_problem(
            X, Y, L, lambda_w, lambda_r, identity, g, cfg, readout_gain, gamma=gamma,
            spatial=spatial,
        )
    )  # fmt: skip


def config_linear_problem(
    cfg: Config, dataset: Dataset
) -> tuple[lin.LinearProblem, lin.IterationSettings]:
    """The problem `run_meanfield` solves for cfg and its dataset (on its first n_points
    points), with the iteration settings of cfg.meanfield.solver, after the same refusals
    (`_run_settings`). With a spatial prior it carries the spatial kernels and Phi0 is the
    input kernel X K_in Xᵀ / D_in (`spatial_meanfield_inputs`); `solve_linear` of it gives the
    K-weighted C as Point.Phi (`spatial_solution` gives the plain kernel), and it iterates at
    linear_eta alone (the back-off is `run_meanfield`'s, `spatial_dampings`). No file access."""
    settings = _run_settings(cfg, dataset)
    n = settings.n_points
    problem = linear_problem(
        dataset.x[:n],
        dataset.y[:n],
        cfg.net.L,
        cfg.train.weight_lambda,
        cfg.train.rate_lambda,
        cfg.net.g,
        settings.meanfield,
        settings.readout_gain,
        gamma=settings.gamma,
        spatial=_spatial_inputs(cfg, dataset, n),
    )
    return problem, _iteration_settings(settings.meanfield.solver)


class TheoryOnlySolveError(ValueError):
    """A loader of one network's solve was given an ensemble's theory-only solve."""


def solve_path(cache_dir: Path) -> Path:
    """Where a solve of the cache directory is saved: CACHE_DIR/meanfield/final.pt."""
    return cache_paths(cache_dir).meanfield / FINAL_NAME


def _refuse_theory_only(path: Path, cfg: Config) -> None:
    """TheoryOnlySolveError if final.pt at `path` is the theory-only solve of an ensemble
    (stamped with `theory_hash`, net.B > 1), which `load_meanfield` would otherwise call stale."""
    theory = theory_hash(cfg)
    if theory != meanfield_hash(cfg) and read_config_hash(path) == theory:
        raise TheoryOnlySolveError(
            f"{path} is the theory-only solve of an ensemble (net.B={cfg.net.B}), made without a "
            "network; read it with fct.meanfield.load_theory_meanfield"
        )


def no_saddle_path(cache_dir: Path) -> Path:
    """Where a solve of the cache directory records that it reached no saddle point:
    CACHE_DIR/meanfield/no_saddle.json (`NoSaddleError`, `fct.no_saddle`)."""
    return cache_paths(cache_dir).meanfield / NO_SADDLE_FILE


def _readable_no_saddle(path: Path) -> dict:
    """`ns.read_record`, a record that cannot be read being a StaleCacheError: it cannot stand
    for any solve."""
    try:
        return ns.read_record(path)
    except ValueError as err:
        raise StaleCacheError(f"{err}; delete it to solve again") from err


def _recorded_message(path: Path, record: dict) -> str:
    return (
        f"{ns.NO_SADDLE_OUTCOME} ({ns.summary(record)}): the recorded result of this solve, "
        f"{path}; solve again with retry_no_saddle (`--retry-no-saddle`)"
    )


NoSaddleState = Literal["absent", "current", "outdated", "stale"]


def no_saddle_state(cache_dir: Path, cfg: Config) -> NoSaddleState:
    """What the no-saddle record of the cache directory is for cfg's solve (under `theory_hash`,
    the key of every exact solve the solve stage makes, and cfg's record): "absent" without one,
    "current", "outdated" when only its reach version is another (the solve stage solves it
    again), else "stale" (another config or record, or unreadable)."""
    path = no_saddle_path(cache_dir)
    if not path.exists():
        return "absent"
    try:
        record = ns.read_record(path)
    except ValueError:
        return "stale"
    keys, wanted = {theory_hash(cfg)}, _config_provenance(cfg)
    if ns.stale_reason(record, keys, wanted, check_reach=False) is not None:
        return "stale"
    return "outdated" if ns.outdated(record) else "current"


def current_no_saddle(cache_dir: Path, cfg: Config) -> dict | None:
    """The no-saddle record of cfg's solve in the cache directory if it is current
    (`no_saddle_state`), None without one. StaleCacheError for any other record, an outdated one
    included."""
    keys, wanted = {theory_hash(cfg)}, _config_provenance(cfg)
    return ns.current_record(no_saddle_path(cache_dir), keys, wanted)


def _checked_payload(
    cache_dir: Path,
    cfg: Config,
    device: torch.device | str,
    config_hash: str | None = None,
    missing: str = "run `python -m fct solve` first",
) -> tuple[dict, History, Path]:
    """final.pt of cfg's solve, its history and its path, after the checks of `load_meanfield`
    before the health audit, against `config_hash` (default `meanfield_hash(cfg)`, and then
    TheoryOnlySolveError for an ensemble's theory-only solve). Without a final.pt: NoSaddleError
    if the solve recorded that it reached no saddle point (under `config_hash` or `theory_hash`,
    the theory being what has none reached; StaleCacheError for a record of another config or
    reach version), else
    FileNotFoundError, its message ending in the caller's advice `missing`. The loaders run the
    audit themselves (`check_cache_health`), so that its warnings point at their caller's line
    (its stacklevel counts their frame)."""
    path = solve_path(cache_dir)
    wanted = meanfield_hash(cfg) if config_hash is None else config_hash
    if not path.exists():
        recorded = no_saddle_path(cache_dir)
        keys = {wanted, theory_hash(cfg)}
        found = ns.current_record(recorded, keys, _config_provenance(cfg))
        if found is not None:
            raise NoSaddleError(_recorded_message(recorded, found), found)
        raise FileNotFoundError(f"{path} does not exist; {missing}")
    if config_hash is None:
        _refuse_theory_only(path, cfg)
    payload = load_artefact(path, wanted, device)
    _check_record(payload, _config_provenance(cfg), path)
    _check_spatial_matches(payload, cfg.spatial is not None, path)
    return payload, _payload_history(payload, path), path


def load_meanfield(
    cache_dir: Path,
    cfg: Config,
    device: torch.device | str,
    allow_unhealthy: bool = False,
    log: Log = print,
) -> tuple[torch.Tensor, torch.Tensor, History]:
    """(Φ, Φ̂, history) of a finished solve; history entries are numpy arrays again. With a
    spatial prior Φ is the plain kernel (`solve`; C and the spectra: `load_spatial_meanfield`).
    Raises FileNotFoundError if there is no result, NoSaddleError (with the record) if the solve
    recorded that it reached no saddle point, TheoryOnlySolveError for the theory-only
    solve of an ensemble (read it with `load_theory_meanfield`), StaleCacheError if the config
    changed or the solve's record is not the one `run_meanfield` writes for cfg (`_config_provenance`),
    UnhealthyCacheError (a StaleCacheError) if `audit_history` finds the solve fails the
    current health checks; `allow_unhealthy` returns it anyway, logging the findings. A sampled
    history lacking columns gets NaN in them (`complete_history`). The checks run in that
    order: hash, record, audit, then the completion."""
    payload, history, path = _checked_payload(cache_dir, cfg, device)
    check_cache_health(history, cfg.meanfield.solver, path, allow_unhealthy, log)
    if _is_sampled(history):  # the same columns as a restored checkpoint has
        history = complete_history(history, payload["Phi"].shape[0])
    return payload["Phi"], payload["Phi_hat"], history


def load_spatial_meanfield(
    cache_dir: Path,
    cfg: Config,
    device: torch.device | str,
    allow_unhealthy: bool = False,
    log: Log = print,
) -> SpatialRecord:
    """The `SpatialRecord` of a finished spatial solve (C, the spectra, the dampings used), after
    the checks of `load_meanfield` (TheoryOnlySolveError for an ensemble's theory-only solve,
    whose record `load_theory_meanfield` gives). ValueError for a config without a spatial prior."""
    if cfg.spatial is None:
        raise ValueError("a solve without a spatial prior has no spatial record (cfg.spatial)")
    payload, history, path = _checked_payload(cache_dir, cfg, device)
    check_cache_health(history, cfg.meanfield.solver, path, allow_unhealthy, log)
    return SpatialRecord.from_payload(payload["spatial"])


@dataclass(frozen=True)
class TheorySolve:
    """A theory-only solve as a view reads it (`load_theory_meanfield`):
    - `Phi`, the plain kernels (1/N)<phi^T phi> (L, P, P) on the points solved, comparable with a
      member's measured kernels;
    - `C`, the K-weighted kernels the iteration solves for (C = Phi without a spatial prior);
    - `Phi_hat`, the tilts G(Φ) the last sweep formed from its kernels (`Point.Phi_hat_new`),
      not an iterate of the solve;
    - `spatial`, the `SpatialRecord` (C, each hidden layer's spectrum, K_out's eigenvalues and the
      dampings), None without a spatial prior. The per-mode second moments are not saved;
      rebuilding them needs the problem, `config_linear_problem(cfg, dataset)`, and
      `fct.linear_meanfield.spatial_solution` at the saved point;
    - `eta`, the linear_eta the solve converged from: the spatial record's (after any back-off),
      else the config's (an isotropic solve does not back off);
    - `n_points`, the number of training points solved on (the first n_points; P x P kernels);
    - `history`, the solve's history without a comparison with any network: no NET_KEYS, and
      train_mse_net None in every sweep, also when the file is a single network's solve made
      with its net (`load_theory_meanfield`)."""

    Phi: torch.Tensor
    C: torch.Tensor
    Phi_hat: torch.Tensor
    spatial: SpatialRecord | None
    eta: float
    n_points: int
    history: History


def _theory_history(history: History) -> History:
    """`history` with the comparison with a network taken out: NET_KEYS dropped and
    train_mse_net None in every sweep, as a solve made without a net records it."""
    kept = {key: values for key, values in history.items() if key not in NET_KEYS}
    if "train_mse_net" in kept:
        kept["train_mse_net"] = [None] * len(kept["train_mse_net"])
    return kept


def load_theory_meanfield(
    cache_dir: Path,
    cfg: Config,
    device: torch.device | str,
    allow_unhealthy: bool = False,
    log: Log = print,
) -> TheorySolve:
    """The theory-only solve of cfg (`run_theory_meanfield`) as a `TheorySolve`, for any net.B:
    final.pt checked as `load_meanfield` checks it, but against `theory_hash`. A single
    network's solve made with its net (the same key) is read too, without its comparison with
    that net (`_theory_history`), so it cannot pose as a comparison with an ensemble.
    FileNotFoundError without a final.pt, NoSaddleError (with the record) if the solve recorded
    that it reached no saddle point, StaleCacheError for one of another config or record,
    UnhealthyCacheError as `load_meanfield`."""
    missing = "solve the theory first (the exp solve stage, or run_theory_meanfield)"
    payload, history, path = _checked_payload(cache_dir, cfg, device, theory_hash(cfg), missing)
    check_cache_health(history, cfg.meanfield.solver, path, allow_unhealthy, log)
    Phi = payload["Phi"].to(F64)
    saved = payload.get("spatial")
    spatial = None if saved is None else SpatialRecord.from_payload(saved)
    return TheorySolve(
        Phi=Phi,
        C=Phi if spatial is None else spatial.C,
        Phi_hat=payload["Phi_hat"].to(F64),
        spatial=spatial,
        eta=cfg.meanfield.solver.linear_eta if spatial is None else spatial.eta,
        n_points=int(payload["n_points"]),
        history=_theory_history(history),
    )
