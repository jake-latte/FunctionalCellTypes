"""Continuation of the exact linear mean-field saddle point along a one-parameter path, and where
it stops existing. Pure computation: no file access.

`continue_saddle` follows the saddle point of `make_problem(p)` (a `LinearProblem` per parameter
value p, e.g. β ↦ problem or λ_max ↦ problem; `config_problem_maker` builds one from a config) from
a solvable start towards a stop. Each solve is warm-started (`solve_linear(start=...)`) from the
secant prediction of the tilts from the last two accepted points (or from the last one's), the
step adapts (shrunk on a failure, grown after an easy success), and every attempted step is
recorded (`PathStep`): the parameter, whether it converged, the smallest per-mode margin
λ_min(I + λ_q S T_{l,q} S) over the layers (`saddle_margins`; ≤ 0: not normalisable), tr C and
tr Φ per layer (the K-weighted and the plain kernel, `spatial_solution`), the sweeps, the
relative change of the plain kernels and their change per unit parameter against the previous
accepted step (dΦ/dp, a finite difference), and the iteration's amplification
error_estimate / residual (about ||(I - J)⁻¹||, J the Jacobian of the Picard map at the point;
it diverges where the branch turns back).

Two guards keep the path on one branch. While continuing, a converged step whose plain kernels
moved by more than `ParamPath.max_change` (relative) is refused and the step shrunk: a step
across a fold that lands on another branch moves them by a finite amount however small the
step, so it is never accepted, and nothing is leapt over. Near a normalisability boundary Φ
diverges, so the same cap stalls the path there (its steps shrink with the distance), which
is why it is not used while bracketing; there a converged step must instead retrace
(`retrace_distance`): solved back at the last point from the new one, the kernels must return.

When the path stops short of its stop, `locate_boundary` brackets the endpoint between the last
accepted step and the nearest failed one (searching outward first if the path ended on refused
steps alone), bisects to a relative tolerance, and `classify_endpoint` reads the accepted points
near the end:

- "normalisability boundary": the margin goes to 0 and tr Φ diverges (power laws in the distance
  d to the endpoint: margin ~ d, tr Φ ~ 1/d);
- "fold": the margin stays bounded away from 0 (its exponent in d near 0) while dΦ/dp diverges
  (like d^(-1/2) at a simple fold) and the solution stops existing;
- "undetermined": neither, or too little of the approach is resolved, with the evidence. This
  includes a solve that stops converging with a positive margin while dΦ/dp stays finite: the
  branch goes on and the iteration failed (warm-started solves of a smooth branch can hit the
  sweep cap at isolated parameters), so that is not called a fold.

Where a branch can end (proposition, proof sketch). Take γ ≥ 0, λ_r ≥ 0 and μ_o ≥ 0. At a
saddle point let ε_{l,q} = λ_min(I + λ_q S T_{l,q} S) be the margin of mode q (weight w_q) of
layer l, v its unit eigenvector and u = S v. Since M_q⁻¹ ⪰ v vᵀ / ε, (a_K) gives
C_l ⪰ (w_q λ_q² / ε) u uᵀ. With λ_r ≥ 0, ε = vᵀ M_q v ≥ 1 + λ_q² uᵀ Ĉ_l u.
- Top layer: the γ term of (c_K) is PSD, and by Cauchy-Schwarz in A_o with
  uᵀ A_o u ≤ |u|² / (α + μ_o κ |u|²), κ = w_q λ_q² / ε, uᵀ Ĉ_L u ≥ -(2c/α) ‖Y‖²_F ε / (w_q λ_q²).
  With 2c/α = β / (P D_out): ε_{L,q} ≥ 1 / (1 + β ‖Y‖²_F / (P D_out w_q)).
- Inner layers: (b_K) is Σ_{q'} w_{q'} s λ_{q'} Σ'^{-½}(I - M'_{q'}⁻¹)Σ'^{-½}, Σ' = s λ_{q'} C_l,
  so uᵀ Ĉ_l u ≥ -Σ_{q'} w_{q'} s λ_{q'} max(0, 1/ε_{l+1,q'} - 1) uᵀ Σ'⁻¹ u, and
  uᵀ Σ'⁻¹ u ≤ ε / (s λ_{q'} w_q λ_q²) by the bound on C_l. Hence
  ε_{l,q} ≥ 1 / (1 + Σ_{q'} w_{q'} max(0, 1/ε_{l+1,q'} - 1) / w_q).
By induction from the top every per-mode margin at every saddle point is bounded below by a
finite function of β, ‖Y‖ and the weights, so no branch reaches the normalisability boundary at
finite parameters, at any L: it can end only at a fold (or run to infinity). Checked
numerically on phase_transition setting 6 (docs/issues/spatial-mf-continuation.md). With
λ_r < 0 the boundary is reachable, but only where the prior itself loses normalisability
(tests/test_continuation.py uses that as a test construct). The classification reads the
numbers and does not assume any of this.

Bisection assumes that the warm-started solve converges (and retraces) below the endpoint and
fails above it; an iteration failure below it (a solve that a smaller damping or step would have
finished, or a back-solve of the retrace that fails) moves the bracket down. `dampings` retries
each solve at smaller dampings before calling it failed (`fct.meanfield.spatial_dampings`
provides them): near a fold a warm start at η = 1 can fail on a rising residual where η = 1/2
converges.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch

import fct.linear_meanfield as lin
from fct.config import Config, refuse_online
from fct.meanfield import config_linear_problem, resolve_beta
from fct.tasks import Dataset

ProblemMaker = Callable[[float], lin.LinearProblem]
Scale = Literal["log", "linear"]

# The learned part needs a Y = 0 solve per step, which continuation does not use: a Reference
# without kernels makes `solve_linear` skip it (the learned part is then NaN, and not warned of).
NO_REFERENCE = lin.Reference(None, 0, "not solved: continuation does not use the learned part")

# Why a step failed (`PathStep.failure_kind`): no damping converged (or the start was not
# normalisable here); the step converged but, solved back from it, the last point was not
# recovered (a jump to another branch); the solve back itself failed, which says nothing about
# a jump.
UNSOLVED = "unsolved"
JUMP = "jump"
RETRACE_FAILED = "retrace solve failed"

# The classification's thresholds on the exponents of the margin, of tr Φ and of dΦ/dp in the
# distance to the endpoint (see `classify_endpoint`).
BOUNDARY_MARGIN_EXPONENT = 0.5
FOLD_MARGIN_EXPONENT = 0.25
DIVERGING_TRACE_EXPONENT = -0.5
DIVERGING_SLOPE_EXPONENT = -0.25
# A fold also needs the amplification ≈ ||(I - J)⁻¹|| to diverge (exponent ≤
# DIVERGING_SLOPE_EXPONENT) and to have reached at least this at the end: I - J is singular there.
FOLD_AMPLIFICATION = 10.0


@dataclass(frozen=True)
class ParamPath:
    """A path from `start` to `stop` in the path coordinate t = ln p ("log", p > 0) or t = p
    ("linear"): the first step in t, its bounds, and the factors it is grown by (after an easy
    step: at most `easy_sweeps` sweeps and a change of at most max_change / 2) and shrunk by
    (after a failed or refused step). A converged step is refused while continuing if
    ||Φ - Φ_prev|| > max_change ||Φ_prev|| (plain kernels, all layers), and must also retrace
    (`retrace_distance` ≤ `retrace_rtol`) when the last accepted step's amplification is at
    least `retrace_above`; while bracketing it must always retrace. The cap alone does not
    catch a jump to a branch less than max_change away: the retrace near a large
    amplification (a fold) and in the bracketing is what does. The path ends when a step below
    `min_step` fails or is refused. With
    `predictor` each step starts from the secant extrapolation of the last two accepted
    steps' tilts (`_predicted`), and if that solve fails, again from the last accepted step's
    tilts (`_starts`); without it, from those alone."""

    start: float
    stop: float
    scale: Scale = "log"
    step: float = 0.1
    min_step: float = 1e-4
    max_step: float = 0.5
    grow: float = 1.5
    shrink: float = 0.5
    easy_sweeps: int = 50
    max_change: float = 0.1
    retrace_rtol: float = 1e-5
    retrace_above: float = 100.0
    predictor: bool = True

    def __post_init__(self) -> None:
        if self.scale not in ("log", "linear"):
            raise ValueError(f"scale must be 'log' or 'linear', got {self.scale!r}")
        if not (math.isfinite(self.start) and math.isfinite(self.stop)) or self.start == self.stop:
            raise ValueError(
                f"start and stop must be finite and differ, got {self.start}, {self.stop}"
            )
        if self.scale == "log" and min(self.start, self.stop) <= 0:
            raise ValueError("a log path needs positive start and stop")
        if not 0 < self.min_step <= self.step <= self.max_step:
            raise ValueError("the steps must satisfy 0 < min_step <= step <= max_step")
        if not (self.grow >= 1 and 0 < self.shrink < 1):
            raise ValueError("grow must be >= 1 and shrink in (0, 1)")
        if not (self.max_change > 0 and self.retrace_rtol > 0):
            raise ValueError("max_change and retrace_rtol must be positive")

    def coord(self, p: float) -> float:
        return math.log(p) if self.scale == "log" else p

    def param(self, t: float) -> float:
        return math.exp(t) if self.scale == "log" else t

    def distance(self, p: float, q: float) -> float:
        """|t(p) - t(q)| in the path coordinate."""
        return abs(self.coord(p) - self.coord(q))


@dataclass(frozen=True)
class PathStep:
    """One attempted solve at `param`. Unconverged: `failure` says why, the numbers are NaN and
    the sweeps 0 (a step that did not retrace keeps its sweeps). Converged but refused by the
    change cap: `refused` says why, and the numbers are kept. `change` is ||Φ - Φ_prev||_F /
    ||Φ_prev||_F over all layers of the plain kernels against the previous step it was
    warm-started from, and `dPhi_dparam` is ||Φ - Φ_prev||_F / |p - p_prev| (both NaN for the
    first). `point` (the converged point, for warm starts) and `Phi` (the plain kernels) are not
    compared or printed."""

    param: float
    converged: bool
    sweeps: int
    min_margin: float = math.nan
    trace_C: tuple[float, ...] = ()
    trace_Phi: tuple[float, ...] = ()
    change: float = math.nan
    dPhi_dparam: float = math.nan
    amplification: float = math.nan
    failure: str = ""
    failure_kind: str = ""
    refused: str = ""
    point: lin.Point | None = field(default=None, repr=False, compare=False)
    Phi: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def row(self) -> dict[str, float | int | str]:
        """The step as a flat record (per-layer traces as trace_C_l, trace_Phi_l)."""
        out: dict[str, float | int | str] = {
            "param": self.param,
            "converged": int(self.converged),
            "sweeps": self.sweeps,
            "min_margin": self.min_margin,
            "change": self.change,
            "dPhi_dparam": self.dPhi_dparam,
            "amplification": self.amplification,
            "failure": self.failure,
            "failure_kind": self.failure_kind,
            "refused": self.refused,
        }
        out |= {f"trace_C_{l}": v for l, v in enumerate(self.trace_C)}
        out |= {f"trace_Phi_{l}": v for l, v in enumerate(self.trace_Phi)}
        return out

    @property
    def accepted(self) -> bool:
        return self.converged and not self.refused


@dataclass(frozen=True)
class Path:
    """The attempted steps in order, the path's definition, and whether it reached its stop."""

    steps: tuple[PathStep, ...]
    path: ParamPath
    reached_stop: bool

    @property
    def accepted(self) -> tuple[PathStep, ...]:
        return tuple(s for s in self.steps if s.accepted)

    def bracket(self) -> tuple[PathStep, PathStep | None]:
        """The last accepted step and the closest failed (unconverged) step beyond it, None if
        every step beyond it converged and was refused. ValueError if the path reached its stop
        (there is nothing to bracket)."""
        if self.reached_stop:
            raise ValueError("the path reached its stop: no endpoint to bracket")
        last = self.accepted[-1]
        failed = [s for s in self.steps if not s.converged and _beyond(self.path, s, last)]
        if not failed:
            return last, None
        return last, min(failed, key=lambda s: self.path.distance(s.param, last.param))


def _beyond(path: ParamPath, step: PathStep, last: PathStep) -> bool:
    """Whether `step` lies past `last` in the direction of the path."""
    direction = math.copysign(1.0, path.coord(path.stop) - path.coord(path.start))
    return direction * (path.coord(step.param) - path.coord(last.param)) > 0


def _amplification(sweep: lin.Sweep) -> float:
    """error_estimate / residual of the last sweep: 1 / (1 - ρ̂) under "none", the
    `picard_amplification` under "anderson"; NaN where it is not defined."""
    resid = float(sweep.point.resid.max())
    if not (resid > 0 and math.isfinite(resid)):
        return math.nan
    return float(sweep.error_estimate) / resid


def _normalisable(prob: lin.LinearProblem, start: torch.Tensor | None) -> bool:
    """Whether the problem's prior carries the starting tilts (always for a cold start)."""
    if start is None:
        return True
    try:
        lin.kernels(prob, start.to(prob.Phi0))
    except lin.NotNormalisable:
        return False
    return True


class _Unsolved(Exception):
    """No damping reached the saddle point (the message lists each damping's failure)."""


def _solve_damped(
    prob: lin.LinearProblem,
    settings: lin.IterationSettings,
    start: torch.Tensor | None,
    dampings: Sequence[float] | None,
) -> tuple[lin.Point, list[lin.Sweep]]:
    """`_solve` at each damping of `dampings` (default: settings.eta alone) until one converges;
    _Unsolved if the start is not normalisable here or every damping raised
    `LinearIterationError`."""
    if not _normalisable(prob, start):
        raise _Unsolved("the warm start is not normalisable here")
    failures = []
    for eta in dampings if dampings is not None else (settings.eta,):
        try:
            return _solve(prob, dataclasses.replace(settings, eta=eta), start)
        except lin.LinearIterationError as err:
            failures.append(f"eta {eta:g}: {err.reason.value}")
    raise _Unsolved("; ".join(failures))


def solve_at(
    make_problem: ProblemMaker,
    param: float,
    settings: lin.IterationSettings,
    start: torch.Tensor | None = None,
    previous: PathStep | None = None,
    dampings: Sequence[float] | None = None,
    retrace_rtol: float | None = None,
) -> PathStep:
    """The saddle point of make_problem(param) from the tilts `start` (None: the prior), tried at
    each damping of `dampings` (default: settings.eta alone) until one converges. A failed step
    if every damping raises `LinearIterationError`, if the start is not normalisable here, or
    (with `retrace_rtol` and a `previous` step) if the step does not retrace (`retrace_distance`;
    `failure_kind` JUMP, or RETRACE_FAILED if the solve back failed); any other error
    propagates."""
    try:
        prob = make_problem(param)
        point, seen = _solve_damped(prob, settings, start, dampings)
    except _Unsolved as err:
        return PathStep(param, False, 0, failure=str(err), failure_kind=UNSOLVED)
    step = _converged_step(prob, param, point, seen, previous)
    if retrace_rtol is None or previous is None:
        return step
    off = retrace_distance(make_problem, step, previous, settings, dampings)
    if off is not None and off <= retrace_rtol:
        return step
    if off is None:
        kind, failure = RETRACE_FAILED, f"the solve back at {previous.param:.10g} failed"
    else:
        kind = JUMP
        failure = (
            f"jump: solved back at {previous.param:.10g} from here, the kernels are {off:.3g} "
            f"(relative) from that step's (margin here {step.min_margin:.3g}, tr Phi "
            f"{sum(step.trace_Phi):.4g})"
        )
    return PathStep(param, False, step.sweeps, failure=failure, failure_kind=kind)


def retrace_distance(
    make_problem: ProblemMaker,
    step: PathStep,
    previous: PathStep,
    settings: lin.IterationSettings,
    dampings: Sequence[float] | None = None,
) -> float | None:
    """||Φ_back - Φ_prev||_F / ||Φ_prev||_F for Φ_back the plain kernels of the solve at
    previous.param warm-started from `step`'s point (None if that solve fails). Small on one
    branch: going back retraces the step. A step that crossed a fold onto another branch
    stays on that branch going back, a finite distance away however small the step."""
    prob = make_problem(previous.param)
    try:
        point, _ = _solve_damped(prob, settings, step.point.Phi_hat, dampings)
    except _Unsolved:
        return None
    back = lin.spatial_solution(prob, point).Phi
    return (torch.linalg.norm(back - previous.Phi) / torch.linalg.norm(previous.Phi)).item()


def _solve(
    prob: lin.LinearProblem, settings: lin.IterationSettings, start: torch.Tensor | None
) -> tuple[lin.Point, list[lin.Sweep]]:
    """`solve_linear` without the Y = 0 reference, and its accepted sweeps."""
    seen: list[lin.Sweep] = []
    point = lin.solve_linear(prob, settings, lambda _k, s: seen.append(s), NO_REFERENCE, start)
    return point, seen


def _converged_step(
    prob: lin.LinearProblem,
    param: float,
    point: lin.Point,
    sweeps: list[lin.Sweep],
    previous: PathStep | None,
) -> PathStep:
    solution = lin.spatial_solution(prob, point)
    traces = partial_traces(solution.C), partial_traces(solution.Phi)
    change = slope = math.nan
    if previous is not None and previous.Phi is not None:
        moved = torch.linalg.norm(solution.Phi - previous.Phi).item()
        change = moved / torch.linalg.norm(previous.Phi).item()
        slope = moved / abs(param - previous.param)
    return PathStep(
        param=param,
        converged=True,
        sweeps=len(sweeps),
        min_margin=float(lin.saddle_margins(prob, point).min()),
        trace_C=traces[0],
        trace_Phi=traces[1],
        change=change,
        dPhi_dparam=slope,
        amplification=_amplification(sweeps[-1]),
        point=point,
        Phi=solution.Phi,
    )


def partial_traces(K: torch.Tensor) -> tuple[float, ...]:
    """tr K_l per layer of an (L, P, P) stack."""
    return tuple(torch.diagonal(K, dim1=-2, dim2=-1).sum(-1).tolist())


def continue_saddle(
    make_problem: ProblemMaker,
    path: ParamPath,
    settings: lin.IterationSettings,
    *,
    dampings: Sequence[float] | None = None,
    start: torch.Tensor | None = None,
    on_step: Callable[[PathStep], object] | None = None,
) -> Path:
    """Follow the saddle point from path.start towards path.stop (see the module docstring),
    calling `on_step` with every step as it is made (progress for long paths). ValueError if
    the first solve (from `start`, default the prior) does not converge: the path must start
    where the saddle point is reachable."""
    report = on_step if on_step is not None else (lambda _step: None)
    first = solve_at(make_problem, path.start, settings, start, None, dampings)
    report(first)
    if not first.converged:
        raise ValueError(
            f"the saddle point at the path's start {path.start:g} was not reached "
            f"({first.failure}); start where the solve converges"
        )
    steps, last, before = [first], first, None
    t, t_stop, h = path.coord(path.start), path.coord(path.stop), path.step
    direction = math.copysign(1.0, t_stop - t)
    while t != t_stop:
        t_try = t + direction * min(h, abs(t_stop - t))
        p_try = path.stop if t_try == t_stop else path.param(t_try)
        retrace = path.retrace_rtol if last.amplification >= path.retrace_above else None
        for guess in _starts(path, before, last, t_try):
            step = _capped(
                solve_at(make_problem, p_try, settings, guess, last, dampings, retrace),
                path.max_change,
            )
            steps.append(step)
            report(step)
            if step.converged:
                break
        if step.accepted:
            t, last, before = t_try, step, last
            if step.sweeps <= path.easy_sweeps and step.change <= path.max_change / 2:
                h = min(h * path.grow, path.max_step)
            continue
        h *= path.shrink
        if h < path.min_step:
            return Path(tuple(steps), path, reached_stop=False)
    return Path(tuple(steps), path, reached_stop=True)


def _starts(
    path: ParamPath, before: PathStep | None, last: PathStep, t_try: float
) -> list[torch.Tensor]:
    """The starts a step tries in turn until one converges: the secant prediction (with
    `predictor` and two accepted steps), then the last accepted step's tilts. In a stiff
    stretch either can fail where the other converges."""
    plain = last.point.Phi_hat
    if not path.predictor or before is None:
        return [plain]
    return [_predicted(path, before, last, t_try), plain]


def _predicted(path: ParamPath, before: PathStep, last: PathStep, t_try: float) -> torch.Tensor:
    """The secant prediction of the tilts at t_try from the last two accepted steps, linear in
    the path coordinate."""
    t_last, t_before = path.coord(last.param), path.coord(before.param)
    ratio = (t_try - t_last) / (t_last - t_before)
    return last.point.Phi_hat + ratio * (last.point.Phi_hat - before.point.Phi_hat)


def _capped(step: PathStep, max_change: float) -> PathStep:
    """`step`, refused if its plain kernels moved by more than max_change (`PathStep.change`)."""
    if not step.converged or step.change <= max_change:
        return step
    why = f"the kernels moved by {step.change:.3g} > {max_change:g}"
    return dataclasses.replace(step, refused=why)


@dataclass(frozen=True)
class Boundary:
    """The bracket of the endpoint: `lo` the last converged step, `hi` the first failed one,
    every solve the bisection made (in order), the path, the relative tolerance asked for and
    whether the bracket reached it."""

    lo: PathStep
    hi: PathStep
    steps: tuple[PathStep, ...]
    path: ParamPath
    rtol: float
    resolved: bool

    @property
    def estimate(self) -> float:
        """The midpoint of the bracket (geometric on a log path)."""
        return self.path.param(
            0.5 * (self.path.coord(self.lo.param) + self.path.coord(self.hi.param))
        )

    @property
    def width(self) -> float:
        """|hi - lo| / |lo|."""
        return abs(self.hi.param - self.lo.param) / abs(self.lo.param)


def locate_boundary(
    make_problem: ProblemMaker,
    path: Path,
    settings: lin.IterationSettings,
    *,
    rtol: float = 1e-6,
    max_bisections: int = 60,
    dampings: Sequence[float] | None = None,
    on_step: Callable[[PathStep], object] | None = None,
) -> Boundary:
    """Bracket the endpoint of `path` and bisect it (in the path coordinate) until
    |hi - lo| ≤ rtol |lo|; every solve is warm-started from the current `lo` and must retrace
    (`retrace_distance` ≤ path.retrace_rtol) to count as converged. The bracket starts from
    `Path.bracket`. Its upper end is solved again from the last accepted step first: a step
    the path failed (from a predicted start, say) may converge from there, and then the bracket
    moves on. If there is no upper end, or it converged, steps of min_step, 2 min_step,
    4 min_step, ... beyond the lower end are tried until one fails (`_outward`). So the upper
    end is always a solve made here from the lower end. `resolved` is True only if the bracket
    reached rtol and its upper end is a failed solve or a jump, not a failed solve back
    (RETRACE_FAILED, which says nothing about the branch). `on_step` sees every solve as it is
    made."""
    if not rtol > 0:
        raise ValueError(f"rtol must be positive, got {rtol}")
    lo, hi = path.bracket()
    steps: list[PathStep] = []

    def attempt(p: float, lo: PathStep) -> PathStep:
        step = solve_at(
            make_problem, p, settings, lo.point.Phi_hat, lo, dampings, path.path.retrace_rtol
        )
        steps.append(step)
        if on_step is not None:
            on_step(step)
        return step

    if hi is not None:
        hi = attempt(hi.param, lo)
        if hi.converged:
            lo, hi = hi, None
    if hi is None:
        lo, hi = _outward(path.path, lo, attempt, max_bisections)
    coord = path.path.coord
    for _ in range(max_bisections):
        if abs(hi.param - lo.param) <= rtol * abs(lo.param):
            break
        step = attempt(path.path.param(0.5 * (coord(lo.param) + coord(hi.param))), lo)
        lo, hi = (step, hi) if step.converged else (lo, step)
    narrow = abs(hi.param - lo.param) <= rtol * abs(lo.param)
    resolved = narrow and hi.failure_kind in (UNSOLVED, JUMP)
    return Boundary(lo, hi, tuple(steps), path.path, rtol, resolved)


def _outward(
    path: ParamPath,
    lo: PathStep,
    attempt: Callable[[float, PathStep], PathStep],
    max_tries: int,
) -> tuple[PathStep, PathStep]:
    """The first failed step of min_step · 2^k beyond the last converged one (k = 0, 1, ...),
    and the last converged one before it. ValueError if none fails before the path's stop or
    max_tries."""
    direction = math.copysign(1.0, path.coord(path.stop) - path.coord(path.start))
    h = path.min_step
    for _ in range(max_tries):
        t = path.coord(lo.param) + direction * h
        if direction * (t - path.coord(path.stop)) > 0:
            break
        step = attempt(path.param(t), lo)
        if not step.converged:
            return lo, step
        lo, h = step, 2 * h
    raise ValueError(
        f"no failed step beyond {lo.param:g} towards the stop {path.stop:g}: the path's failed "
        "or refused steps do not mark an endpoint"
    )


@dataclass(frozen=True)
class Classification:
    """What ended the branch ("normalisability boundary", "fold" or "undetermined") and the
    numbers that say so."""

    kind: str
    evidence: dict[str, float | str]


def _exponent(d: np.ndarray, values: np.ndarray) -> float:
    """The least-squares slope of ln |values| against ln d."""
    ok = np.isfinite(values) & (values != 0)
    if ok.sum() < 2:
        return math.nan
    return float(np.polyfit(np.log(d[ok]), np.log(np.abs(values[ok])), 1)[0])


def approach(path: Path, boundary: Boundary) -> list[PathStep]:
    """The accepted steps leading to the endpoint, in order: the path's, then the bracketing's."""
    return [*path.accepted, *(s for s in boundary.steps if s.accepted)]


def classify_endpoint(
    path: Path,
    boundary: Boundary,
    *,
    window: float = 1e-2,
    near: float = 4.0,
    min_decades: float = 1.0,
) -> Classification:
    """Classify the endpoint from the accepted steps (`approach`) whose distance d to it
    (|p - boundary.estimate|) lies between `near` bracket widths (closer, d is not resolved) and
    `window` |estimate|, by the power-law exponents in d of the smallest margin (ν_m), of
    Σ_l tr Φ_l (ν_t), of dΦ/dp (ν_s) and of the amplification ≈ ||(I - J)⁻¹|| (ν_a):

    - ν_m ≥ BOUNDARY_MARGIN_EXPONENT and ν_t ≤ DIVERGING_TRACE_EXPONENT: the margin goes to 0
      and tr Φ diverges, a "normalisability boundary" (ν_m = 1, ν_t = -1 at a simple one);
    - ν_m < FOLD_MARGIN_EXPONENT, the margin at the end positive, ν_s and ν_a ≤
      DIVERGING_SLOPE_EXPONENT, and the amplification at the end ≥ FOLD_AMPLIFICATION: the
      margin stays bounded away from 0 while dΦ/dp and ||(I - J)⁻¹|| diverge, a "fold"
      (ν_s = ν_a = -1/2 at a simple one). A steep but smooth crossover, where the solver gives
      up with I - J regular, is not one;
    - otherwise, or if the bracket is not resolved or the points are fewer than three or span
      fewer than `min_decades` decades of d: "undetermined".
    """
    estimate, width = boundary.estimate, abs(boundary.hi.param - boundary.lo.param)
    keep = [
        s
        for s in approach(path, boundary)
        if near * width <= abs(s.param - estimate) <= window * abs(estimate)
    ]
    d = np.array([abs(s.param - estimate) for s in keep])
    margins = np.array([s.min_margin for s in keep])
    traces = np.array([sum(s.trace_Phi) for s in keep])
    slopes = np.array([s.dPhi_dparam for s in keep])
    amplifications = np.array([s.amplification for s in keep])
    decades = float(np.log10(d.max() / d.min())) if len(d) >= 2 else 0.0
    evidence: dict[str, float | str] = {
        "estimate": estimate,
        "bracket_width": boundary.width,
        "resolved": str(boundary.resolved),
        "points": float(len(keep)),
        "decades": decades,
        "margin_end": boundary.lo.min_margin,
        "margin_start": path.steps[0].min_margin,
        "trace_Phi_end": sum(boundary.lo.trace_Phi),
        "trace_Phi_start": sum(path.steps[0].trace_Phi),
        "margin_exponent": _exponent(d, margins),
        "trace_exponent": _exponent(d, traces),
        "dPhi_exponent": _exponent(d, slopes),
        "amplification_exponent": _exponent(d, amplifications),
        "amplification_end": boundary.lo.amplification,
        "failure": boundary.hi.failure,
    }
    if not boundary.resolved:
        return Classification("undetermined", evidence | {"why": "the bracket was not resolved"})
    if len(keep) < 3 or decades < min_decades:
        why = (
            f"{len(keep)} points over {decades:.2g} decades of distance (need 3 over {min_decades})"
        )
        return Classification("undetermined", evidence | {"why": why})
    nu_m, nu_t, nu_s, nu_a = (
        evidence["margin_exponent"],
        evidence["trace_exponent"],
        evidence["dPhi_exponent"],
        evidence["amplification_exponent"],
    )
    if nu_m >= BOUNDARY_MARGIN_EXPONENT and nu_t <= DIVERGING_TRACE_EXPONENT:
        return Classification(
            "normalisability boundary", evidence | {"why": "margin -> 0, tr Phi diverges"}
        )
    if nu_m < FOLD_MARGIN_EXPONENT and boundary.lo.min_margin > 0:
        singular = (
            nu_a <= DIVERGING_SLOPE_EXPONENT and boundary.lo.amplification >= FOLD_AMPLIFICATION
        )
        if nu_s <= DIVERGING_SLOPE_EXPONENT and singular:
            why = "margin bounded away from 0, dPhi/dp and ||(I - J)^-1|| diverge"
            return Classification("fold", evidence | {"why": why})
        why = (
            "the solve stopped with a positive margin but dPhi/dp and ||(I - J)^-1|| do not "
            "both diverge"
        )
        return Classification("undetermined", evidence | {"why": why})
    return Classification("undetermined", evidence | {"why": "the exponents fit neither"})


# ----------------------------------------------------------------------------- from a config
PARAMETERS = ("beta", "lambda_max")


def with_parameter(cfg: Config, name: str, value: float) -> Config:
    """cfg with β (the action's: meanfield.beta if set, else train.beta) or spatial.lambda_max
    set to `value`, validated as a whole config. ValueError for another name, for a config
    without a spatial section (lambda_max), or where setting train.beta does not set the
    action's β (Adam, whose law has β = 1)."""
    data = cfg.model_dump()
    if name == "beta":
        section = "meanfield" if cfg.meanfield.beta is not None else "train"
        data[section]["beta"] = value
    elif name == "lambda_max":
        if cfg.spatial is None:
            raise ValueError("lambda_max is a spatial parameter; cfg.spatial is None")
        data["spatial"]["lambda_max"] = value
    else:
        raise ValueError(f"the parameter must be one of {PARAMETERS}, got {name!r}")
    new = Config.model_validate(data)
    if name == "beta" and resolve_beta(new) != value:
        raise ValueError(
            f"setting beta = {value:g} leaves the action's beta at {resolve_beta(new):g} "
            f"(train.optimizer {cfg.train.optimizer!r})"
        )
    return new


def config_problem_maker(cfg: Config, dataset: Dataset, name: str) -> ProblemMaker:
    """p ↦ the `LinearProblem` that `fct.meanfield.config_linear_problem` builds for cfg with the
    parameter `name` ("beta" or "lambda_max") set to p (`with_parameter`): β changes α through
    `network_constants`, λ_max rescales every population's kernel (the spectra, K_in in Φ0,
    K_out and the penalty floor). The dataset does not depend on either. OnlineUnsupportedError
    for an online run (train.batch_size), whose data are not one dataset."""
    refuse_online(cfg.train, "the continuation of the mean-field saddle point (train.batch_size)")
    with_parameter(cfg, name, 1.0)  # refuse a bad name or config now, not at the first step
    return lambda p: config_linear_problem(with_parameter(cfg, name, p), dataset)[0]
