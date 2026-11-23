"""Anderson acceleration of the exact linear mean-field solve (`fct.linear_meanfield`,
SolverConfig.linear_accel).

The references never come from the accelerated iteration itself: the damped Picard iteration
pinned sweep by sweep before the acceleration existed (tests/picard_reference.py), the same
problem solved with linear_accel = "none", the per-mode oracles of tests/test_linear_meanfield.py
and the ansatz solve (`fct.ansatz_meanfield`, never accelerated) where X Xᵀ and Y Yᵀ commute.
"""

import dataclasses
import math
import warnings
from collections import deque

import numpy as np
import pytest
import torch

import fct.ansatz_meanfield as am
import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct.activations import identity
from fct.config import (
    Config,
    DataConfig,
    NetConfig,
    SolverConfig,
    TrainConfig,
    resolve_dtype,
)
from fct.data import make_dataset
from fct.meanfield import meanfield_hash, solve
from tests import picard_reference as ref
from tests.test_linear_meanfield import (
    SLOW,
    X_EIG,
    Y_EIG,
    constants,
    kernel_error,
    oracle_kernels,
    orthonormal_teacher,
    seeded,
)

F64 = {"device": "cpu", "dtype": torch.float64}
PICARD = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10_000, accel="none")
ANDERSON = dataclasses.replace(PICARD, accel="anderson")


def silent(_msg):
    pass


def rel_per_layer(a: torch.Tensor, b: torch.Tensor) -> float:
    """The largest relative Frobenius distance over the layers."""
    return (torch.linalg.matrix_norm(a - b) / torch.linalg.matrix_norm(b)).max().item()


def gaussian(rows, cols, seed):
    return torch.randn(rows, cols, generator=seeded(seed), **F64)


def problem(X, Y, L, **constants_):
    base = {"prior_scale": 1.5, "g": 1.0, "alpha": 0.4, "rate_tilt": 0.2,
            "learning_prefactor": 0.5, "gamma": 0.0}  # fmt: skip
    return lin.LinearProblem(Phi0=X @ X.T / X.shape[1], Y=Y, L=L, **{**base, **constants_})


def sweeps_of(prob, settings):
    """The data solve's sweeps (the reference solve is run first, as `solve_linear` does)."""
    seen = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        point = lin.solve_linear(prob, settings, lambda _k, sweep: seen.append(sweep))
    return point, seen


# ----------------------------------------------------------------------------- the settings
def test_anderson_is_the_default_of_the_config_and_of_the_iteration_settings():
    assert SolverConfig().linear_accel == "anderson"
    assert SolverConfig().linear_anderson_depth == 5
    settings = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10_000)
    assert (settings.accel, settings.depth) == ("anderson", 5)
    assert mf._iteration_settings(SolverConfig()) == settings


@pytest.mark.parametrize("bad", [{"accel": "broyden"}, {"depth": 0}, {"depth": True},
                                 {"depth": 2.0}])  # fmt: skip
def test_unknown_accelerations_and_bad_depths_are_refused(bad):
    with pytest.raises(ValueError):
        dataclasses.replace(PICARD, **bad)


@pytest.mark.parametrize("bad", [{"linear_accel": "broyden"}, {"linear_anderson_depth": 0}])
def test_the_config_refuses_them_too(bad):
    with pytest.raises(ValueError):
        SolverConfig(**bad)


# ----------------------------------------------------------------------------- "none" is main
@pytest.mark.parametrize("name", sorted(ref.problems()))
def test_none_reproduces_the_pinned_picard_iteration_bit_for_bit(name):
    """Bit-for-bit equality holds on the machine and torch build that wrote the fixture; another
    BLAS or thread count may reorder float reductions, which this test would report."""
    pinned = torch.load(ref.FIXTURE)[name]
    now = ref.solve_with_history(ref.problems()[name], ref.settings())
    assert ref.settings().accel == "none"
    torch.testing.assert_close(now["Phi"], pinned["Phi"], rtol=0, atol=0)
    torch.testing.assert_close(now["Phi_hat"], pinned["Phi_hat"], rtol=0, atol=0)
    for key in ref.SWEEP_FIELDS:
        a, b = now["sweeps"][key], pinned["sweeps"][key]
        assert len(a) == len(b), key
        if key in ("resid", "step"):
            assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True)), key
        else:
            np.testing.assert_array_equal(np.array(a), np.array(b), err_msg=key)


def test_under_none_no_sweep_is_accelerated():
    _, sweeps = sweeps_of(ref.problems()["l3_slow"], PICARD)
    assert not any(s.accelerated for s in sweeps)


# ----------------------------------------------------------------------------- the slow regime
def slow_config(L: int) -> Config:
    """The tiny preset's sizes and constants on a linear network (N = D_out = 8, so gamma = 1;
    Adam, weight_lambda 2e-4, so the prior scale is 5000 and alpha = 0.05, far below the
    kernels; rate_lambda 1e-3): the determinant term feeds Φ_L back into the last tilt with a
    gain close to 1 per sweep, and the damped Picard iteration crawls (7472 sweeps at L = 2)."""
    return Config(
        data=DataConfig(task="linear_teacher", P=32, D_in=8, n_latents=3),
        net=NetConfig(N=8, L=L, phi="id"),
        train=TrainConfig(weight_lambda=2e-4, rate_lambda=1e-3, optimizer="adam"),
        device="cpu",
    )


def slow_regime(L: int = 2) -> tuple[lin.LinearProblem, lin.IterationSettings]:
    cfg = slow_config(L)
    return mf.config_linear_problem(cfg, make_dataset(cfg.data, torch.device("cpu"), torch.float64))


SLOW_CAP = 2000


def test_the_slow_regime_reaches_the_cap_without_acceleration_and_converges_with_it():
    prob, settings = slow_regime()
    assert prob.gamma == 1.0 and prob.alpha < 1e-3 * prob.prior_scale
    capped = dataclasses.replace(settings, max_sweeps=SLOW_CAP)
    reduced, _ = lin.reduce(prob)
    with pytest.raises(lin.LinearIterationError, match="linear_max_sweeps"):
        lin._iterate(reduced, dataclasses.replace(capped, accel="none"))
    n = []
    last = lin._iterate(reduced, capped, lambda k, _s: n.append(k))
    assert capped.accel == "anderson"  # the default
    assert lin.converged(last.point, capped.tol)
    assert len(n) < SLOW_CAP / 5


def test_the_slow_regime_through_run_meanfield_converges_and_records_the_extrapolations(
    tmp_path,
):
    cfg = slow_config(2)
    dataset = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    h = mf.run_meanfield(cfg, dataset, None, tmp_path, log=silent).history
    assert h["exact_accel"][0] is False  # the first sweep has no past step to extrapolate from
    assert any(h["exact_accel"])
    assert all(n == 0 for n, a in zip(h["exact_n_halved"], h["exact_accel"], strict=True) if a)
    assert max(h["exact_resid"][-1]) < cfg.meanfield.solver.linear_tol
    assert len(h["outer_step"]) < cfg.meanfield.solver.linear_max_sweeps / 5


# ----------------------------------------------------------------------------- agreement
def commuting(L, gamma):
    X, Y, _ = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    return problem(X, Y, L, g=1.3, gamma=gamma)


AGREEMENT = {
    "l1_gamma_half": lambda: problem(gaussian(6, 6, 130), gaussian(6, 2, 131), 1, gamma=0.5),
    "l1_gamma_one_alpha_1e-2": lambda: problem(
        gaussian(8, 5, 132), gaussian(8, 3, 133), 1, alpha=1e-2, rate_tilt=0.0, gamma=1.0
    ),
    "l2_no_det": lambda: problem(gaussian(6, 6, 134), 0.3 * gaussian(6, 2, 135), 2),
    "l2_det": lambda: problem(gaussian(8, 6, 136), 0.5 * gaussian(8, 3, 137), 2, gamma=1.0),
    "l3_slow": lambda: ref.problems()["l3_slow"],
    "l2_halving": lambda: ref.problems()["l2_halving"],
    "commuting_l2": lambda: commuting(2, 0.0),
    "commuting_l3_det": lambda: commuting(3, 0.5),
}


@pytest.mark.parametrize("name", sorted(AGREEMENT))
def test_anderson_and_none_agree_where_both_converge(name):
    prob = AGREEMENT[name]()
    tight = {"tol": 1e-12}
    picard, _ = sweeps_of(prob, dataclasses.replace(PICARD, max_sweeps=50_000, **tight))
    anderson, sweeps = sweeps_of(prob, dataclasses.replace(ANDERSON, **tight))
    assert rel_per_layer(anderson.Phi, picard.Phi) < 1e-8
    assert any(s.accelerated for s in sweeps)


@pytest.mark.parametrize("L", [2, 3])
def test_in_a_commuting_problem_anderson_lands_on_the_ansatz_solution(L):
    """Every Anderson iterate is a combination of iterates diagonal in the shared basis, so the
    accelerated general solve stays in the ansatz and must reach its (unaccelerated) solution."""
    prob = commuting(L, 0.5)
    U = am.ansatz_basis(prob, "xx")
    tight = dataclasses.replace(ANDERSON, tol=1e-13)
    general, _ = sweeps_of(prob, tight)
    ansatz = am.solve_ansatz(prob, U, dataclasses.replace(tight, max_sweeps=50_000))
    assert rel_per_layer(general.Phi, ansatz.Phi) < 1e-8


@pytest.mark.parametrize("L", [2, 3])
def test_the_accelerated_solve_and_its_learned_part_match_the_per_mode_oracle(L):
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        result = solve(X, Y, L, 1.0, 0.0, identity, 1.3, constants(), log=silent, gamma=0.0)
    oracle = oracle_kernels(U, X_EIG, Y_EIG, L, 1.5, 1.3, 0.4, 0.5, 0.2)
    oracle0 = oracle_kernels(U, X_EIG, [0.0] * 10, L, 1.5, 1.3, 0.4, 0.5, 0.2)
    assert kernel_error(result.Phi, oracle) < 1e-8
    learned = torch.linalg.matrix_norm(oracle - oracle0) / torch.linalg.matrix_norm(oracle)
    np.testing.assert_allclose(result.history["exact_learned"][-1], learned.numpy(), rtol=1e-6)


# ----------------------------------------------------------------------------- the safeguard
def _rejecting(bad):
    """An `anderson_extrapolate` whose every extrapolation must be refused."""

    def extrapolate(memory, _beta):
        x, _ = memory[-1]
        return bad(x)

    return extrapolate


@pytest.mark.parametrize("bad", [
    lambda x: torch.full_like(x, float("nan")),            # not finite
    lambda x: x - 1e6 * torch.eye(x.shape[-1], **F64),     # not normalisable
    lambda x: x + 0.0,                                     # no progress: the residual is not below
])  # fmt: skip
def test_a_refused_extrapolation_falls_back_to_the_damped_picard_sweep(bad, monkeypatch):
    """With every extrapolation refused, the memory restarts every sweep and the iteration is the
    Picard iteration, sweep for sweep."""
    prob = ref.problems()["l2_halving"]
    _, picard = sweeps_of(prob, PICARD)
    monkeypatch.setattr(lin, "anderson_extrapolate", _rejecting(bad))
    _, fallback = sweeps_of(prob, ANDERSON)
    assert not any(s.accelerated for s in fallback)
    assert [s.eta for s in fallback] == [s.eta for s in picard]
    assert [s.n_halved for s in fallback] == [s.n_halved for s in picard]
    for a, b in zip(fallback, picard, strict=True):
        np.testing.assert_array_equal(a.point.resid, b.point.resid)


def _point_with(Phi_hat: torch.Tensor, resid: float) -> lin.Point:
    return lin.Point(Phi_hat, Phi_hat, 2 * Phi_hat, np.array([resid]))


def test_a_restart_keeps_the_current_point_and_a_refused_point_with_a_finite_residual():
    here = _point_with(torch.ones(1, 2, 2, **F64), 0.1)
    old = deque([lin._step_of(_point_with(torch.zeros(1, 2, 2, **F64), 1.0))] * 3, maxlen=6)
    for refused, kept in [(None, 1), (_point_with(3 * here.Phi_hat, float("inf")), 1),
                          (_point_with(3 * here.Phi_hat, 0.2), 2)]:  # fmt: skip
        memory = deque(old, maxlen=6)
        lin.restart(memory, here, refused)
        assert len(memory) == kept
        torch.testing.assert_close(memory[-1][0], here.Phi_hat, rtol=0, atol=0)
        torch.testing.assert_close(memory[-1][1], here.Phi_hat, rtol=0, atol=0)  # G - x
        if kept == 2:
            torch.testing.assert_close(memory[0][0], refused.Phi_hat, rtol=0, atol=0)


def test_after_a_refused_extrapolation_the_memory_is_rebuilt_from_the_current_point(monkeypatch):
    """A refusal whose point does not exist (here: tilts that are not finite) leaves the current
    point and the damped sweep taken from it, one difference; the memory then grows again."""
    real, sizes = lin.anderson_extrapolate, []

    def refuse_the_third(memory, beta):
        sizes.append(len(memory))
        if len(sizes) == 3:
            x, _ = memory[-1]
            return torch.full_like(x, float("nan"))
        return real(memory, beta)

    monkeypatch.setattr(lin, "anderson_extrapolate", refuse_the_third)
    reduced, _ = lin.reduce(ref.problems()["l3_slow"])
    lin._iterate(reduced, ANDERSON)
    assert sizes[2] > 2  # a memory of real size before the refusal ...
    assert sizes[3] == 2 and sizes[4] == 3  # ... rebuilt from the current point afterwards


def _nan_tilts_from_the_third_sweep(monkeypatch):
    """A damped sweep whose point has non-finite tilts G(Φ) from its third call on (what an
    accepted point with an infinite residual and a broken solve would look like)."""
    real, calls = lin.damped_sweep, []

    def sweep(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(None)
        if len(calls) < 3:
            return out
        broken = dataclasses.replace(
            out.point, Phi_hat_new=torch.full_like(out.point.Phi_hat_new, float("nan"))
        )
        return dataclasses.replace(out, point=broken)

    monkeypatch.setattr(lin, "damped_sweep", sweep)


def test_a_non_finite_step_is_refused_as_a_linear_iteration_error(monkeypatch):
    """Not a LinAlgError from the SVD of a memory holding NaN."""
    _nan_tilts_from_the_third_sweep(monkeypatch)
    reduced, _ = lin.reduce(ref.problems()["l3_slow"])
    with pytest.raises(lin.LinearIterationError, match="not finite"):
        lin._iterate(reduced, ANDERSON)


def test_a_non_finite_step_in_the_reference_solve_is_warned_about_not_a_crash(monkeypatch):
    _nan_tilts_from_the_third_sweep(monkeypatch)
    with pytest.warns(lin.ReferenceSolveFailedWarning, match="not finite"):
        reference = lin.reference_saddle(ref.problems()["l3_slow"], ANDERSON)
    assert reference.Phi is None and "not finite" in reference.failure


def test_the_memory_holds_depth_steps():
    sizes = []
    real = lin.anderson_extrapolate

    def spy(memory, beta):
        sizes.append(len(memory))
        return real(memory, beta)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lin, "anderson_extrapolate", spy)
        sweeps_of(ref.problems()["l3_slow"], dataclasses.replace(ANDERSON, depth=2))
    assert max(sizes) == 3  # depth differences need depth + 1 steps


def test_the_extrapolation_with_no_usable_difference_is_the_damped_picard_step():
    x = torch.randn(2, 3, 3, generator=seeded(140), **F64)
    x = 0.5 * (x + x.mT)
    f = 0.1 * torch.eye(3, **F64).expand(2, 3, 3)
    same = lin.anderson_extrapolate([(x, f), (x, f)], 0.25)  # ΔF = 0: θ = 0
    torch.testing.assert_close(same, x + 0.25 * f, rtol=0, atol=1e-15)


def test_the_extrapolation_solves_a_linear_fixed_point_exactly():
    """For an affine map G(x) = A x + b, type-II Anderson with as many differences as unknowns
    lands on the fixed point (the secant equations determine A on the span)."""
    n = 3
    A = torch.tensor([[0.9, 0.05, 0.0], [0.0, 0.5, 0.1], [0.02, 0.0, -0.3]], **F64)
    b = torch.tensor([1.0, -2.0, 0.5], **F64)
    fixed = torch.linalg.solve(torch.eye(n, **F64) - A, b)
    xs = [torch.zeros(n, **F64)]
    for _ in range(n):
        xs.append(A @ xs[-1] + b)
    memory = [(x.reshape(1, 1, n), (A @ x + b - x).reshape(1, 1, n)) for x in xs]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lin, "_sym", lambda M: M)  # a vector, not a symmetric matrix
        new = lin.anderson_extrapolate(memory, 1.0)
    torch.testing.assert_close(new.reshape(n), fixed, rtol=1e-10, atol=1e-12)


# ----------------------------------------------------------------------------- the error estimate
def test_the_amplification_is_one_over_one_minus_rho_for_a_scalar_contraction():
    rho = 0.9
    xs = [torch.tensor(v, **F64).reshape(1, 1, 1) for v in (0.0, 1.0, 1.9)]
    memory = [(x, (rho * x + 1.0) - x) for x in xs]
    assert lin.picard_amplification(memory) == pytest.approx(1 / (1 - rho), rel=1e-12)
    with pytest.raises(ValueError, match="two steps"):
        lin.picard_amplification(memory[:1])
    same = [(xs[0], memory[0][1])] * 2  # no iterate difference: nothing to estimate from
    assert math.isnan(lin.picard_amplification(same))


def test_the_accelerated_error_estimate_follows_the_kernels_error_at_slow_contraction():
    """The kernels' error at the returned point against the per-mode oracle, at the contraction
    0.91 of tests/test_linear_meanfield.py: the estimate, residual / min |mu|, must not
    understate it by more than a factor of 3 nor overstate it by more than 5. Here it is 1.15
    times the error; across the agreement problems it is between 0.85 and 5.4 times, so 5 leaves
    a factor of 4 for another BLAS or thread count on this problem."""
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    result = solve(X, Y, 3, 1.0, 0.0, identity, 1.0, constants(**SLOW), log=silent, gamma=0.0)
    oracle = oracle_kernels(U, X_EIG, Y_EIG, 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    error, estimate = kernel_error(result.Phi, oracle), result.history["exact_error_estimate"][-1]
    assert error / 3 < estimate < 5 * error, (error, estimate)


def test_under_acceleration_a_weak_learned_part_is_still_far_more_accurate_than_the_kernels():
    """The weak-data problem of tests/test_linear_meanfield.py (learned part 1e-7 of the kernel):
    the cancellation of the two solves' errors needs them to stop at the same point of a common
    convergence, which extrapolation does not guarantee; with weak data the two accelerated
    solves still take nearly the same path, and the learned part stays far more accurate than
    the kernels: known here to a relative 1e-5 (absolute 1e-12) at a kernel error of 1e-11.
    The relative error moves with the BLAS thread count (the reduction order changes where the
    two solves stop) and with how the problem is assembled: about 2e-7 to 4.5e-6 over the cases
    measured. 1e-5 is the guarantee."""
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    weak = 1e-6
    result = solve(X, weak**0.5 * Y, 3, 1.0, 0.0, identity, 1.0, constants(**SLOW), log=silent,
                   gamma=0.0)  # fmt: skip
    ref_ = oracle_kernels(U, X_EIG, [weak * y for y in Y_EIG], 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    ref0 = oracle_kernels(U, X_EIG, [0.0] * 10, 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    learned = (torch.linalg.matrix_norm(ref_ - ref0) / torch.linalg.matrix_norm(ref_)).numpy()
    error = kernel_error(result.Phi, ref_)
    learned_error = np.abs(result.history["exact_learned"][-1] / learned - 1).max()
    assert learned_error < 1e-5 and learned_error * learned.max() < error, (learned_error, error)


def test_solver_noise_alone_is_not_called_a_resolved_learned_part():
    """Data so weak that the true learned part is about 1e-13: the two accelerated solves differ by
    their own errors (error estimate 4e-11), which comes out as a learned part of 2e-13 to 2e-12,
    far above the round-off floor of 2.2e-14 (a fixed floor of 100 eps would have called it
    resolved) and below LEARNED_ERROR_FACTOR times the estimates: flagged and warned about."""
    X, Y, _ = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):
        result = solve(X, 1e-6 * Y, 3, 1.0, 0.0, identity, 1.0, constants(**SLOW), log=silent,
                       gamma=0.0)  # fmt: skip
    h = result.history
    assert (h["exact_learned"][-1] > lin.learned_floor()).all()
    assert h["exact_error_estimate"][-1] > 1e-11
    assert not h["exact_learned_resolved"][-1].any()


def test_a_learned_part_well_above_the_solves_error_is_resolved_under_acceleration():
    X, Y, _ = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    h = solve(X, 1e-3 * Y, 3, 1.0, 0.0, identity, 1.0, constants(**SLOW), log=silent,
              gamma=0.0).history  # fmt: skip
    assert h["exact_learned_resolved"][-1].all()


# ----------------------------------------------------------------------------- hashes
def _with_solver(cfg: Config, **solver) -> Config:
    mfc = cfg.meanfield.model_copy(
        update={"solver": cfg.meanfield.solver.model_copy(update=solver)}
    )
    return cfg.model_copy(update={"meanfield": mfc})


def test_the_acceleration_and_its_depth_are_in_the_exact_hash():
    cfg = Config(net=NetConfig(phi="id"))
    h = meanfield_hash(cfg)
    none = _with_solver(cfg, linear_accel="none")
    assert meanfield_hash(none) != h
    assert meanfield_hash(_with_solver(cfg, linear_anderson_depth=3)) != h
    # the depth changes nothing without the acceleration, and so is not hashed there
    assert meanfield_hash(_with_solver(none, linear_anderson_depth=3)) == meanfield_hash(none)
    payload = cfg.meanfield.hash_payload("id")
    assert payload["linear_accel"] == "anderson" and payload["linear_anderson_depth"] == 5
    assert "linear_accel" not in cfg.meanfield.hash_payload("tanh")


def test_the_acceleration_moves_no_train_hash_and_no_sampled_solve_hash():
    for phi in ("id", "tanh"):
        cfg = Config(net=NetConfig(phi=phi))
        none = _with_solver(cfg, linear_accel="none", linear_anderson_depth=2)
        assert none.section_hash("data", "net", "train") == cfg.section_hash("data", "net", "train")
    tanh = Config(net=NetConfig(phi="tanh"))
    assert meanfield_hash(_with_solver(tanh, linear_accel="none")) == meanfield_hash(tanh)


# ----------------------------------------------------------------------------- the large-data case
def data_sweeps(reduced: lin.LinearProblem, settings: lin.IterationSettings) -> int:
    seen: list[int] = []
    lin._iterate(reduced, settings, lambda k, _sweep: seen.append(k))
    return len(seen)


def test_no_regression_on_a_large_data_setting():
    """The P = 512 setting of the large_data preset (gamma = 1, alpha comparable with the
    kernels), on the data its networks train on: no more sweeps than the damped iteration's.
    (Every preset setting, P = 2048 included, is measured by scripts/linear_accel_table.py; at
    P = 2048 a solve takes minutes, too long for the suite.)"""
    from fct.exp import expand, preset, setting_config

    exp = preset("large_data")
    cfg = next(c for c in (setting_config(exp, s) for s in expand(exp)) if c.data.P == 512)
    dataset = make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
    prob, settings = mf.config_linear_problem(cfg, dataset)
    reduced, _ = lin.reduce(prob)
    none = data_sweeps(reduced, dataclasses.replace(settings, accel="none"))
    anderson = data_sweeps(reduced, settings)
    assert anderson <= none, (anderson, none)
