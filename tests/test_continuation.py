"""Continuation of the spatial saddle point (`fct.continuation`) against problems whose endpoint
is known exactly.

The ground truth is the shared-basis problem of tests/test_linear_spatial.py: when Φ0 and the
rotated targets Y U_out share a basis, each data mode solves its own scalar equations
(`mode_equations`), so the endpoint of a path is a scalar root found here by scipy, not by the
code under test.

- A normalisability boundary (L = 1): a test construct, since a config cannot set a negative
  rate tilt and with λ_r ≥ 0 no boundary is reachable (`fct.continuation`'s proposition). It
  checks the bracketing and the classifier's arithmetic on the prior's own boundary. With a
  negative rate tilt λ_r and no readout determinant (γ = 0) the tilts are ĉ ≤ 0, so the saddle's top-mode margin is at most the prior's,
  1 + κ λ_top σ λ_r, and the saddle exists, unique, for every spectrum scale κ below the root of
  that margin, κ* = 1 / (λ_top σ_max |λ_r|), where it goes to 0 with C diverging.
- A fold (L = 2, β): the branch turns back at β_f, the root of F(v; β) = 0 together with
  det ∂F/∂v = 0, with the margin about 0.41.
- No endpoint in β at L = 1 with λ_r ≥ 0: the margins are bounded below at every saddle point
  (`fct.continuation`'s proposition), and in the shared basis the scalar equation of a data
  mode had exactly one root at each of 12150 parameter sets (scripts/l1_root_count_scan.py;
  evidence, not a proof): continuation runs to the stop and agrees with the scalar oracle.
- The bracketing and the classifier's guards: a failed step that converges when solved again
  from the last accepted one does not end the path; a failed solve back is not a jump; and a
  steep crossover where ||(I - J)⁻¹|| stays bounded is not a fold.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.continuation as ct
import fct.linear_meanfield as lin
from fct.config import Config
from fct.meanfield import config_linear_problem
from tests.test_linear_spatial import mode_equations, orthogonal
from tests.test_meanfield_spatial import dataset_of, ring, tight
from tests.test_spatial_meanfield_inputs import phase_config

F64 = {"device": "cpu", "dtype": torch.float64}
SETTINGS = lin.IterationSettings(tol=1e-12, eta=1.0, eta_min=1e-6, max_sweeps=2_000)
# Near the fold a warm start at η = 1 can fail on a rising residual where η = 1/2 converges.
DAMPINGS = (1.0, 0.5, 0.25, 0.125)


@dataclasses.dataclass(frozen=True)
class Shared:
    """A shared-basis problem: Φ0 = U diag(x) Uᵀ, Y U_out = U[:, :D_out] diag(y), K_out with
    eigenvalues μ, one hidden spectrum per layer (all N eigenvalues), and the constants."""

    x: np.ndarray
    y: np.ndarray
    mu: np.ndarray
    specs: tuple[np.ndarray, ...]
    prior_scale: float
    g: float
    rate_tilt: float
    learning_prefactor: float
    gamma: float

    @property
    def L(self) -> int:
        return len(self.specs)

    def problem(self, alpha: float, kappa: float = 1.0) -> lin.LinearProblem:
        """The problem at ridge α with every hidden spectrum scaled by κ."""
        P, D_out = len(self.x), len(self.y)
        U, U_out = orthogonal(P, 70), orthogonal(D_out, 71)
        Y = (U[:, :D_out] * torch.tensor(self.y, **F64)) @ U_out.T
        spatial = lin.SpatialKernels(
            hidden=tuple(lin.Spectrum.of(torch.tensor(kappa * q, **F64)) for q in self.specs),
            output=lin.OutputKernel.of((U_out * torch.tensor(self.mu, **F64)) @ U_out.T),
        )
        return lin.LinearProblem(
            Phi0=(U * torch.tensor(self.x, **F64)) @ U.T,
            Y=Y,
            L=self.L,
            prior_scale=self.prior_scale,
            g=self.g,
            alpha=alpha,
            rate_tilt=self.rate_tilt,
            learning_prefactor=self.learning_prefactor,
            gamma=self.gamma,
            spatial=spatial,
        )

    def mode_args(self, p: int, alpha: float, kappa: float = 1.0) -> tuple:
        """The arguments of `mode_equations` after v for data mode p."""
        y_o = np.array([self.y[p] if o == p else 0.0 for o in range(len(self.y))])
        specs = [kappa * q for q in self.specs]
        s = self.prior_scale * self.g**2
        return (self.x[p], y_o, self.mu, specs, self.L, self.prior_scale, s, alpha,
                self.learning_prefactor, self.rate_tilt, self.gamma)  # fmt: skip


def one_layer_oracle(x, y_o, mu, specs, L, s0, s, alpha, c, lam_r, gamma) -> float:
    """C of one data mode at L = 1 by bracketing: for a given ĉ, (a_K) gives c explicitly, and
    the readout equation (c_K) is then one scalar equation in ĉ on the normalisable interval
    (ĉ*, ∞), ĉ* where the top mode's 1 + λσ(λĉ + λ_r) vanishes. Its residual is positive at ĉ*
    (where c diverges) and negative at large ĉ (where c → 0); brentq finds the root."""
    assert L == 1
    lam, sigma = specs[0], s0 * x
    c_star = -(1 + lam.max() * sigma * lam_r) / (lam.max() ** 2 * sigma)

    def c_of(chat: float) -> float:
        return float(np.mean(lam**2 * sigma / (1 + lam * sigma * (lam * chat + lam_r))))

    def readout(chat: float) -> float:
        v = np.array([c_of(chat), chat])
        return -mode_equations(v, x, y_o, mu, specs, 1, s0, s, alpha, c, lam_r, gamma)[1]

    # the root's margin is far above 1e-9 on every path tested here
    lo, hi = c_star + 1e-9 * abs(c_star), abs(c_star) + 1.0
    assert readout(lo) > 0
    while readout(hi) > 0:
        hi *= 2
    return c_of(scipy.optimize.brentq(readout, lo, hi, xtol=1e-300, rtol=1e-15))


def spectrum(N: int, seed: int) -> np.ndarray:
    """N eigenvalues: one isolated top mode λ = 1 above N - 1 in [0, 0.2)."""
    return np.r_[0.2 * np.random.default_rng(seed).random(N - 1), 1.0]


# ----------------------------------------------------------------------------- the boundary
BOUNDARY = Shared(
    x=np.array([1.0, 0.5]),
    y=np.array([0.8, -0.4]),
    mu=np.array([1.0, 0.7]),
    specs=(spectrum(16, 1),),
    prior_scale=1.5,
    g=1.0,
    rate_tilt=-0.2,
    learning_prefactor=0.5,
    gamma=0.0,
)


def prior_margin(kappa: float) -> float:
    """The prior's smallest per-mode margin 1 + κ λ σ λ_r (top mode, largest σ = s0 x)."""
    sigma = BOUNDARY.prior_scale * BOUNDARY.x.max()
    lam = kappa * BOUNDARY.specs[0].max()
    return 1 + lam * sigma * BOUNDARY.rate_tilt


def test_the_normalisability_boundary_in_the_spectrum_scale_is_found_and_classified():
    """λ_r < 0 is a test construct (the config forbids it): it puts the boundary where the
    prior's own top mode loses normalisability, a root known in closed form, to check the
    bracketing and the classifier's arithmetic."""
    kappa_star = scipy.optimize.brentq(prior_margin, 0.1, 100.0, xtol=1e-15, rtol=1e-15)
    assert kappa_star == pytest.approx(1 / (1.5 * 1.0 * 0.2), rel=1e-14)

    def make(kappa: float) -> lin.LinearProblem:
        return BOUNDARY.problem(alpha=0.4, kappa=kappa)

    path = ct.continue_saddle(make, ct.ParamPath(0.5, 10.0), SETTINGS)
    assert not path.reached_stop
    assert all(s.min_margin <= prior_margin(s.param) + 1e-9 for s in path.accepted)
    boundary = ct.locate_boundary(make, path, SETTINGS, rtol=1e-7)
    assert boundary.resolved and boundary.width <= 1e-7
    assert boundary.lo.param <= kappa_star <= boundary.hi.param * (1 + 1e-9)
    assert abs(boundary.estimate - kappa_star) / kappa_star < 1e-7
    verdict = ct.classify_endpoint(path, boundary)
    assert verdict.kind == "normalisability boundary", verdict.evidence
    assert verdict.evidence["margin_exponent"] == pytest.approx(1.0, abs=0.15)
    assert verdict.evidence["trace_exponent"] == pytest.approx(-1.0, abs=0.15)


def test_the_continued_points_are_the_scalar_oracle_up_to_the_boundary():
    """Every converged step of the κ path, to within 1% of κ*, is the oracle's saddle point."""
    path = ct.continue_saddle(lambda k: BOUNDARY.problem(0.4, k), ct.ParamPath(0.5, 3.3), SETTINGS)
    assert path.reached_stop
    U = orthogonal(2, 70)
    for step in path.accepted[:: max(1, len(path.accepted) // 5)] + path.accepted[-1:]:
        C = U.T @ step.point.Phi[0] @ U
        expected = [one_layer_oracle(*BOUNDARY.mode_args(p, 0.4, step.param)) for p in range(2)]
        np.testing.assert_allclose(torch.diagonal(C).numpy(), expected, rtol=1e-9)


# ----------------------------------------------------------------------------- the fold
_FOLD_RNG = np.random.default_rng(1)
# two layers, each with one isolated top mode λ = 1 above 15 in [0, 0.2)
FOLD_SPECS = tuple(np.r_[0.2 * _FOLD_RNG.random(15), 1.0] for _ in range(2))
FOLD_D_OUT = 4  # α = P D_out / β with weight_lambda = 1 and P = 1


def fold_problem(beta: float) -> lin.LinearProblem:
    """The fold problem: one data mode and D_out = 4 outputs, the target on the first."""
    y = np.array([1.0, 0.0, 0.0, 0.0])
    U_out = torch.eye(FOLD_D_OUT, **F64)
    spatial = lin.SpatialKernels(
        hidden=tuple(lin.Spectrum.of(torch.tensor(q, **F64)) for q in FOLD_SPECS),
        output=lin.OutputKernel.of(U_out),
    )
    return lin.LinearProblem(
        Phi0=torch.ones(1, 1, **F64),
        Y=torch.tensor(y, **F64)[None],
        L=2,
        prior_scale=1.0,
        g=1.0,
        alpha=FOLD_D_OUT / beta,
        rate_tilt=0.0,
        learning_prefactor=0.5,
        gamma=FOLD_D_OUT / 16,
        spatial=spatial,
    )


def fold_equations(v: np.ndarray, beta: float) -> np.ndarray:
    args = (1.0, np.array([1.0, 0.0, 0.0, 0.0]), np.ones(FOLD_D_OUT), list(FOLD_SPECS), 2,
            1.0, 1.0, FOLD_D_OUT / beta, 0.5, 0.0, FOLD_D_OUT / 16)  # fmt: skip
    return mode_equations(v, *args)


def fold_jacobian(v: np.ndarray, beta: float, h: float = 1e-6) -> np.ndarray:
    """∂F/∂v by central differences (error O(h²))."""
    columns = [
        (fold_equations(v + h * e, beta) - fold_equations(v - h * e, beta)) / (2 * h)
        for e in np.eye(len(v))
    ]
    return np.stack(columns, axis=1)


def exact_fold() -> tuple[float, np.ndarray]:
    """β_f and v there: F(v; β) = 0 and det ∂F/∂v = 0, from a point near the turn."""

    def augmented(w: np.ndarray) -> np.ndarray:
        v, beta = w[:-1], math.exp(w[-1])
        return np.r_[fold_equations(v, beta), np.linalg.det(fold_jacobian(v, beta))]

    guess = np.r_[0.16, 0.027, -0.59, -3.57, math.log(8.5)]
    sol = scipy.optimize.root(augmented, guess, method="hybr", tol=1e-14)
    residual = augmented(sol.x)
    # the determinant is of a Jacobian with entries up to ~300, so 1e-9 is a relative 1e-14
    assert np.abs(residual[:-1]).max() < 1e-12 and abs(residual[-1]) < 1e-9
    return math.exp(sol.x[-1]), sol.x[:-1]


def test_the_fold_in_beta_at_two_layers_is_found_and_classified():
    beta_f, v_f = exact_fold()
    # the turn: two roots just below β_f, from either side of the null direction
    w, V = np.linalg.eig(fold_jacobian(v_f, beta_f))
    null = np.real(V[:, np.argmin(np.abs(w))])
    below = beta_f * (1 - 1e-3)
    roots = [
        scipy.optimize.root(fold_equations, v_f + sign * 0.02 * null, args=(below,), tol=1e-14).x
        for sign in (1, -1)
    ]
    assert np.abs(roots[0] - roots[1]).max() > 1e-3
    assert all(np.abs(fold_equations(r, below)).max() < 1e-12 for r in roots)

    path = ct.continue_saddle(fold_problem, ct.ParamPath(1.0, 100.0), SETTINGS, dampings=DAMPINGS)
    assert not path.reached_stop
    # the step across the fold that lands on the other branch is refused, not taken
    assert any(s.refused for s in path.steps)
    boundary = ct.locate_boundary(fold_problem, path, SETTINGS, rtol=1e-7, dampings=DAMPINGS)
    assert boundary.resolved
    assert abs(boundary.estimate - beta_f) / beta_f < 1e-6
    verdict = ct.classify_endpoint(path, boundary)
    assert verdict.kind == "fold", verdict.evidence
    assert verdict.evidence["margin_end"] == pytest.approx(0.414, abs=0.01)
    assert verdict.evidence["dPhi_exponent"] == pytest.approx(-0.5, abs=0.15)
    # the converged points are the oracle's stable branch (the one continued from the prior)
    last = boundary.lo
    assert last.point.Phi[1, 0, 0].item() == pytest.approx(v_f[1], rel=1e-2)


# ----------------------------------------------------------------------------- no endpoint
NO_END = dataclasses.replace(BOUNDARY, rate_tilt=0.2, gamma=0.25)


def test_at_one_layer_with_a_positive_rate_tilt_beta_has_no_endpoint_and_matches_the_oracle():
    """α = 1 / β: from β = 0.1 to 1e6 the path converges everywhere, and the margins stay
    positive; the steps match the scalar oracle."""
    path = ct.continue_saddle(
        lambda beta: NO_END.problem(alpha=1 / beta), ct.ParamPath(0.1, 1e6, max_step=1.0), SETTINGS
    )
    assert path.reached_stop and all(s.converged for s in path.steps)
    assert min(s.min_margin for s in path.steps) > 0
    U = orthogonal(2, 70)
    for step in path.steps[:: max(1, len(path.steps) // 4)] + path.steps[-1:]:
        C = U.T @ step.point.Phi[0] @ U
        expected = [one_layer_oracle(*NO_END.mode_args(p, 1 / step.param)) for p in range(2)]
        np.testing.assert_allclose(torch.diagonal(C).numpy(), expected, rtol=1e-8)


# ----------------------------------------------------------------------------- from a config
def test_beta_continuation_on_a_ring_config_agrees_with_cold_solves_and_is_smooth():
    cfg = tight(ring())
    ds = dataset_of(cfg)
    make = ct.config_problem_maker(cfg, ds, "beta")
    beta = cfg.train.beta
    path = ct.continue_saddle(make, ct.ParamPath(beta / 4, 4 * beta, step=0.3), SETTINGS)
    assert path.reached_stop and all(s.converged for s in path.steps)
    for step in path.steps:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
            cold = lin.solve_linear(make(step.param), SETTINGS)
        diff = torch.linalg.matrix_norm(step.point.Phi - cold.Phi) / torch.linalg.matrix_norm(
            cold.Phi
        )
        assert diff.max().item() < 1e-9
    # smooth: tr Φ changes by a bounded amount per unit ln β
    t = np.log([s.param for s in path.steps])
    tr = np.array([sum(s.trace_Phi) for s in path.steps])
    assert np.all(np.abs(np.diff(tr) / np.diff(t)) < 2 * tr.max())


def test_with_parameter_sets_the_actions_beta_or_lambda_max_and_refuses_the_rest():
    cfg = ring()
    assert ct.with_parameter(cfg, "beta", 3.0).train.beta == 3.0
    mf_beta = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"beta": 2.0})})
    changed = ct.with_parameter(mf_beta, "beta", 3.0)
    assert changed.meanfield.beta == 3.0 and changed.train.beta == cfg.train.beta
    adam = Config.model_validate(
        cfg.model_dump() | {"train": cfg.train.model_dump() | {"optimizer": "adam"}}
    )
    with pytest.raises(ValueError, match="action's beta"):
        ct.with_parameter(adam, "beta", 3.0)
    with pytest.raises(ValueError, match="one of"):
        ct.with_parameter(cfg, "alpha", 3.0)
    plain = cfg.model_copy(update={"spatial": None})
    with pytest.raises(ValueError, match="spatial"):
        ct.with_parameter(plain, "lambda_max", 0.5)


def test_the_config_maker_rebuilds_alpha_from_beta_and_the_spectra_from_lambda_max():
    cfg = single_phase()
    ds = dataset_of(cfg)
    by_beta = ct.config_problem_maker(cfg, ds, "beta")
    assert by_beta(200.0).alpha == pytest.approx(by_beta(100.0).alpha / 2, rel=1e-14)
    reference, _ = config_linear_problem(cfg, ds)
    assert by_beta(cfg.train.beta).alpha == reference.alpha
    by_lambda = ct.config_problem_maker(cfg, ds, "lambda_max")
    for lambda_max in (0.3, 0.9):
        prob = by_lambda(lambda_max)
        # the floor raises only the small eigenvalues: the top one is lambda_max
        top = max(spec.values.max().item() for spec in prob.spatial.hidden)
        assert top == pytest.approx(lambda_max, rel=1e-10)
        assert prob.spatial.output.eigvals.max().item() == pytest.approx(lambda_max, rel=1e-10)


def single_phase() -> Config:
    cfg = phase_config()
    return cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 1})})


# ----------------------------------------------------------------------------- the interface
def test_a_path_must_start_where_the_saddle_point_is_reached():
    """Above κ* the prior itself is not normalisable, so the cold solve fails."""
    with pytest.raises(ValueError, match="path's start"):
        ct.continue_saddle(lambda k: BOUNDARY.problem(0.4, k), ct.ParamPath(4.0, 10.0), SETTINGS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": 1.0, "stop": 1.0},
        {"start": -1.0, "stop": 1.0},
        {"start": 1.0, "stop": 2.0, "step": 1e-5},
        {"start": 1.0, "stop": 2.0, "shrink": 1.0},
        {"start": 1.0, "stop": 2.0, "scale": "cubic"},
    ],
)
def test_a_bad_path_is_refused(kwargs):
    with pytest.raises(ValueError):
        ct.ParamPath(**kwargs)


def test_a_path_that_reached_its_stop_has_no_bracket():
    path = ct.continue_saddle(fold_problem, ct.ParamPath(1.0, 2.0), SETTINGS)
    assert path.reached_stop
    with pytest.raises(ValueError, match="reached its stop"):
        ct.locate_boundary(fold_problem, path, SETTINGS)


def test_a_path_can_run_downwards():
    path = ct.continue_saddle(fold_problem, ct.ParamPath(8.0, 1.0), SETTINGS)
    assert path.reached_stop and path.steps[-1].param == 1.0
    assert all(a.param > b.param for a, b in zip(path.steps, path.steps[1:]))


def test_a_step_record_flattens_its_per_layer_traces():
    path = ct.continue_saddle(fold_problem, ct.ParamPath(1.0, 1.5), SETTINGS)
    row = path.steps[-1].row()
    assert {"param", "converged", "min_margin", "trace_C_0", "trace_C_1", "trace_Phi_1"} <= set(row)
    assert row["converged"] == 1 and np.isfinite(row["dPhi_dparam"])


# ----------------------------------------------------------------------------- the guards
def no_end_problem(beta: float) -> lin.LinearProblem:
    return NO_END.problem(alpha=1 / beta)


def test_a_failed_step_that_converges_from_the_last_accepted_one_does_not_end_the_path():
    """A path whose last step failed (here: made to fail) on a branch that goes on: the
    bracketing solves the failed step again from the last accepted one, finds no failure
    before the stop, and refuses to call it an endpoint."""
    full = ct.continue_saddle(no_end_problem, ct.ParamPath(1.0, 4.0), SETTINGS)
    assert full.reached_stop
    accepted = full.accepted[:3]
    beyond = accepted[-1].param * 1.05
    failed = ct.PathStep(beyond, False, 0, failure="made to fail", failure_kind=ct.UNSOLVED)
    stopped = ct.Path((*accepted, failed), full.path, reached_stop=False)
    with pytest.raises(ValueError, match="do not mark an endpoint"):
        ct.locate_boundary(no_end_problem, stopped, SETTINGS)


def test_a_failed_solve_back_is_labelled_as_such_and_not_as_a_jump():
    previous = ct.solve_at(no_end_problem, 2.0, SETTINGS)

    def make(beta: float) -> lin.LinearProblem:
        # at the previous β the prior cannot carry the new step's tilts: the solve back fails
        if beta == 2.0:
            return dataclasses.replace(no_end_problem(beta), rate_tilt=-1e6)
        return no_end_problem(beta)

    step = ct.solve_at(make, 2.1, SETTINGS, previous.point.Phi_hat, previous, retrace_rtol=1e-5)
    assert not step.converged and step.failure_kind == ct.RETRACE_FAILED
    assert "jump" not in step.failure
    kept = ct.solve_at(no_end_problem, 2.1, SETTINGS, previous.point.Phi_hat, previous, None, 1e-5)
    assert kept.converged


def synthetic_step(param, margin, slope, amplification, accepted=True) -> ct.PathStep:
    return ct.PathStep(
        param, accepted, 10, min_margin=margin, trace_C=(1.0,), trace_Phi=(1.0,),
        dPhi_dparam=slope, amplification=amplification,
        failure="" if accepted else "eta 1: sweep cap",
        failure_kind="" if accepted else ct.UNSOLVED,
    )  # fmt: skip


@pytest.mark.parametrize("amplification_diverges", [False, True])
def test_a_steep_crossover_with_a_regular_jacobian_is_not_a_fold(amplification_diverges):
    """Approaching p* = 2: the margin stays near 0.3 and dΦ/dp grows like d^(-1/2), as at a fold
    and as in a steep crossover. Only a diverging ||(I - J)⁻¹|| makes it a fold."""
    p_star = 2.0
    d = np.logspace(-2.5, -6, 12) * p_star

    def amp(dist):
        return 0.05 / math.sqrt(dist) if amplification_diverges else 1.0

    steps = [synthetic_step(p_star - x, 0.3 + 0.01 * math.sqrt(x), 1 / math.sqrt(x), amp(x))
             for x in d]  # fmt: skip
    hi = synthetic_step(p_star + 1e-7, math.nan, math.nan, math.nan, accepted=False)
    path = ct.Path(tuple(steps[:1]), ct.ParamPath(1.0, 3.0), reached_stop=False)
    boundary = ct.Boundary(steps[-1], hi, (*steps[1:], hi), path.path, 1e-6, resolved=True)
    verdict = ct.classify_endpoint(path, boundary)
    assert verdict.kind == ("fold" if amplification_diverges else "undetermined"), verdict.evidence
    assert verdict.evidence["dPhi_exponent"] == pytest.approx(-0.5, abs=0.05)
