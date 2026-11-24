"""The spatial exact linear mean-field solve from a config (`fct.meanfield.run_meanfield`,
`config_linear_problem`, `load_meanfield`, the exp solve stage) for net.phi = "id", B = 1.

What is saved (PI decision): the plain kernel Phi_l = (1/N)<phi^T phi> where an isotropic solve
saves its Phi, because it is what the net's measured kernel (`net_kernels`) estimates; and, in
the payload's "spatial" record, the K-weighted C_l (the order parameter, on which the residual,
the error estimate and the learned part are measured), each hidden layer's spectrum, the output
kernel's eigenvalues and the damping the solve used.

References, none of them the wiring under test:
- a direct `LinearProblem` built from `spatial_meanfield_inputs` and the network's constants
  (`network_constants`), solved by `solve_linear` and read by `spatial_solution`;
- `linear_theory.ansatz_free_kernel` on the ring at L = 1, gamma = 0, which gives C
  (C~ = C + delta I);
- the per-(data-mode, spatial-mode) scalar oracle of tests/test_linear_spatial.py on its
  six-decade spectrum, which the default damping cannot solve without backing off;
- a dense Gaussian-process predictor over the D_out x P outputs, for the theory's train MSE.
"""

import dataclasses
import json
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct import linear_theory as lt
from fct import spatial_meanfield as sm
from fct.activations import identity
from fct.ansatz_meanfield import ansatz_basis, compare_bases, predictor, solve_ansatz
from fct.cli import main
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import make_dataset
from fct.exemplar import final_figures, live_figures
from fct.exp import expand, load_exp, setting_config, setting_dir, setting_status
from fct.hmc import kernel_alignment
from fct.meanfield import (
    NonlinearMeanFieldDeferred,
    SampledLinearSingleSiteDisabled,
    SpatialPriorUnsupportedError,
    config_linear_problem,
    load_meanfield,
    load_spatial_meanfield,
    meanfield_hash,
    run_meanfield,
)
from fct.spatial import SpatialConfig
from fct.tasks import Dataset
from fct.train import make_net_from_config
from tests.test_linear_spatial import mode_oracle, wide_problem
from tests.test_spatial_meanfield_inputs import PENALTY, WHITENED, phase_config, tiny_ring

CPU64 = {"device": "cpu", "dtype": torch.float64}


def silent(_msg):
    pass


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def single(cfg: Config, **net) -> Config:
    """cfg as one network (B = 1), the solve's case, with `net` fields replaced."""
    return cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 1, **net})})


def ring(index: int = PENALTY, L: int = 1) -> Config:
    return single(tiny_ring(index), L=L)


def dataset_of(cfg: Config) -> Dataset:
    return make_dataset(cfg.data, torch.device("cpu"), torch.float64)


def net_of(cfg: Config, ds: Dataset):
    return make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], "cpu", torch.float64)


def direct(cfg: Config, ds: Dataset, n_points: int | None = None) -> lin.SpatialSolution:
    """The reference: the spectral problem built here from the inputs and the network's
    constants, solved and read without `fct.meanfield`'s wiring."""
    n = cfg.data.P if n_points is None else n_points
    D_out = ds.y.shape[1]
    inputs = sm.spatial_meanfield_inputs(cfg, ds, n)
    gain = mf.action_readout_gain(cfg.net.readout, D_out)
    train = cfg.train
    k = mf.network_constants(train.beta, train.weight_lambda, train.rate_lambda, n, D_out, gain)
    prob = lin.LinearProblem(
        Phi0=inputs.Phi0,
        Y=ds.y[:n].to(torch.float64),
        L=cfg.net.L,
        g=cfg.net.g,
        gamma=D_out / cfg.net.N,
        spatial=inputs.kernels,
        **k,
    )
    settings = lin.IterationSettings(tol=1e-12, eta=1.0, eta_min=1e-6, max_sweeps=10_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        return lin.spatial_solution(prob, lin.solve_linear(prob, settings))


def tight(cfg: Config) -> Config:
    """cfg with linear_tol 1e-12, so the wiring and the reference agree to well below 1e-8."""
    solver = cfg.meanfield.solver.model_copy(update={"linear_tol": 1e-12})
    return cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"solver": solver})})


def run(cfg: Config, ds: Dataset, cache, log=silent):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        return run_meanfield(cfg, ds, net_of(cfg, ds), cache, log=log)


# ------------------------------------------------------------------ solve, save, reload
@pytest.mark.parametrize("index", [PENALTY, WHITENED])
def test_a_ring_config_solves_saves_the_plain_kernel_and_reloads_from_the_cache(index, tmp_path):
    cfg = tight(ring(index))
    ds = dataset_of(cfg)
    result = run(cfg, ds, tmp_path)
    ref = direct(cfg, ds)
    assert result.Phi.shape == (1, cfg.data.P, cfg.data.P)
    assert rel(result.Phi, ref.Phi) < 1e-9  # the main kernel is the plain one ...
    assert rel(result.spatial.C, ref.C) < 1e-9  # ... and C is saved beside it
    assert rel(result.Phi, ref.C) > 1e-3  # they differ: the test can tell them apart

    lines: list[str] = []
    again = run(cfg, ds, tmp_path, log=lines.append)
    assert any("loaded finished solve" in line for line in lines)
    assert torch.equal(again.Phi, result.Phi)
    assert torch.equal(again.spatial.C, result.spatial.C)
    Phi, _, history = load_meanfield(tmp_path, cfg, "cpu")
    assert torch.equal(Phi, result.Phi)
    assert len(history["outer_step"]) == len(result.history["outer_step"])


def test_the_ring_at_gamma_zero_is_the_ansatz_free_kernel():
    """`config_linear_problem` of a spatial config is the spectral problem: at gamma = 0 its C is
    the master equation's C~ - delta I (the oracle gives the K-weighted C, not the plain Phi)."""
    cfg = ring(PENALTY)
    ds = dataset_of(cfg)
    prob, settings = config_linear_problem(cfg, ds)
    assert prob.spatial is not None
    prob = dataclasses.replace(prob, gamma=0.0)
    C = lin.solve_linear(prob, settings).Phi[0]
    net = lt.network_parameters(cfg, ds)
    C_tilde = torch.as_tensor(lt.ansatz_free_kernel(cfg, ds), **CPU64)
    assert rel(C + net.delta * torch.eye(net.P, **CPU64), C_tilde) < 1e-8


def test_two_hidden_layers_match_a_direct_spatial_solve(tmp_path):
    cfg = tight(ring(PENALTY, L=2))
    ds = dataset_of(cfg)
    result = run(cfg, ds, tmp_path)
    ref = direct(cfg, ds)
    assert result.Phi.shape == (2, cfg.data.P, cfg.data.P)
    assert rel(result.Phi, ref.Phi) < 1e-9
    assert rel(result.spatial.C, ref.C) < 1e-9


@pytest.mark.parametrize(("L", "beta"), [(1, None), (2, 100.0)])
def test_a_random_embedding_config_solves(L, beta, tmp_path):
    """phase_transition-like: random embeddings, d = 2, lambda_max, non-scalar K_in and K_out.
    At L = 2 the preset's beta = 1e4 (alpha = 0.013) is not solved from the prior at any damping,
    and neither is the same problem without spatial kernels; beta = 100 (alpha = 1.3) is."""
    cfg = single(phase_config(L=L))
    if beta is not None:
        cfg = cfg.model_copy(update={"train": cfg.train.model_copy(update={"beta": beta})})
    cfg = tight(cfg)
    ds = dataset_of(cfg)
    result = run(cfg, ds, tmp_path)
    ref = direct(cfg, ds)
    assert rel(result.Phi, ref.Phi) < 1e-9
    assert rel(result.spatial.C, ref.C) < 1e-9


def test_a_subset_of_the_points_is_solved_on_its_own_inputs(tmp_path):
    cfg = tight(ring(PENALTY))
    cfg = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"n_points": 10})})
    ds = dataset_of(cfg)
    result = run(cfg, ds, tmp_path)
    ref = direct(cfg, ds, n_points=10)
    assert result.Phi.shape == (1, 10, 10)
    assert rel(result.Phi, ref.Phi) < 1e-9
    assert rel(result.spatial.C, ref.C) < 1e-9


# ------------------------------------------------------------------ what the record holds
def test_the_spatial_record_holds_c_the_spectra_the_output_eigenvalues_and_the_damping(tmp_path):
    cfg = ring(PENALTY, L=2)
    ds = dataset_of(cfg)
    result = run(cfg, ds, tmp_path)
    inputs = sm.spatial_meanfield_inputs(cfg, ds)
    record = load_spatial_meanfield(tmp_path, cfg, "cpu")
    assert torch.equal(record.C, result.spatial.C)
    for got, want in zip(record.hidden, inputs.kernels.hidden, strict=True):
        assert torch.equal(got.values, want.values) and torch.equal(got.weights, want.weights)
    assert torch.equal(record.output_eigvals, inputs.kernels.output.eigvals)
    assert record.eta == cfg.meanfield.solver.linear_eta
    assert record.learned_part_of == "C"
    assert record.version == mf.SPATIAL_MEANFIELD_VERSION
    assert not hasattr(record, "modes")  # per-mode blocks are not saved


def dense_readout_mean(K_out: torch.Tensor, C: torch.Tensor, alpha: float, Y: torch.Tensor):
    """The posterior mean (P, D_out) of a readout of covariance K_out ⊗ C over the D_out × P
    outputs and ridge alpha, by one dense solve: (K_out ⊗ C)(K_out ⊗ C + alpha I)⁻¹ vec Y."""
    P, D_out = Y.shape
    G = torch.kron(K_out, C)  # vec over (output, point), output-major: Y.T flattened
    eye = torch.eye(P * D_out, dtype=C.dtype)
    return (G @ torch.linalg.solve(G + alpha * eye, Y.T.reshape(-1))).reshape(D_out, P).T


def test_the_history_compares_the_plain_kernel_with_the_net_and_the_spatial_train_mse(tmp_path):
    """align_net is of the plain kernel; train_mse_theory is the dense readout's mean at the
    saved C and the sampled K_out (not `readout_predictor`, the code under test)."""
    cfg = ring(PENALTY)
    ds = dataset_of(cfg)
    net = net_of(cfg, ds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        result = run_meanfield(cfg, ds, net, tmp_path, log=silent)
    net_Phi = mf.net_kernels(net, ds, cfg)
    assert result.history["align_net"][-1][0] == pytest.approx(
        kernel_alignment(result.Phi[0], net_Phi[0]), rel=1e-12
    )
    output = sm.spatial_meanfield_inputs(cfg, ds).kernels.output
    K_out = (output.eigvecs * output.eigvals) @ output.eigvecs.T
    D_out = ds.y.shape[1]
    gain = mf.action_readout_gain(cfg.net.readout, D_out)
    t = cfg.train
    alpha = mf.network_constants(t.beta, t.weight_lambda, t.rate_lambda, cfg.data.P, D_out, gain)[
        "alpha"
    ]
    Y = ds.y.to(torch.float64)
    f = dense_readout_mean(K_out, result.spatial.C[-1], alpha, Y)
    mse = ((Y - f) ** 2).mean().item()
    assert result.history["train_mse_theory"][-1] == pytest.approx(mse, rel=1e-10)


def test_the_readout_predictor_is_the_dense_gaussian_process_mean():
    """For a general K_out; without spatial kernels it is the isotropic kernel predictor."""
    gen = torch.Generator().manual_seed(3)
    P, D_out = 5, 3
    A = torch.randn(P, P, generator=gen, **CPU64)
    C = A @ A.T / P
    B = torch.randn(D_out, D_out, generator=gen, **CPU64)
    K_out = B @ B.T / D_out
    Y = torch.randn(P, D_out, generator=gen, **CPU64)
    spatial = lin.SpatialKernels(
        hidden=(lin.Spectrum.of(torch.ones(4, **CPU64)),), output=lin.OutputKernel.of(K_out)
    )
    constants = {"prior_scale": 1.0, "g": 1.0, "rate_tilt": 0.0, "learning_prefactor": 0.5}
    prob = lin.LinearProblem(Phi0=C, Y=Y, L=1, alpha=0.3, gamma=0.1, spatial=spatial, **constants)
    dense = dense_readout_mean(K_out, C, 0.3, Y)
    assert rel(lin.readout_predictor(prob, C), dense) < 1e-12
    plain = dataclasses.replace(prob, spatial=None)
    assert rel(lin.readout_predictor(plain, C), predictor(plain, C)) < 1e-14


# ------------------------------------------------------------------ the damping back-off
def wide_config_and_inputs(N: int):
    """A config and dataset of the pinned six-decade problem (tests/test_linear_spatial.py) with
    net.N = N (gamma = D_out / N = 3 / N), its constants set explicitly in the meanfield section,
    and its spatial inputs those of the problem (`spatial_meanfield_inputs` is replaced in the
    tests: no config gives this spectrum; the config's spatial section marks it as spatial).
    Also the problem at that gamma and the oracle's bases and values."""
    prob, U, x, y, mu, spec = wide_problem()
    meanfield = MeanFieldConfig(
        prior_scale=prob.prior_scale,
        alpha=prob.alpha,
        rate_tilt=prob.rate_tilt,
        learning_prefactor=prob.learning_prefactor,
    )
    train = TrainConfig(weight_lambda=1.0, rate_lambda=prob.rate_tilt, beta=1.0, optimizer="sgld")
    cfg = Config(
        data=DataConfig(P=6, D_in=6, d=3),
        net=NetConfig(N=N, L=1, phi="id", g=prob.g),
        train=train,
        meanfield=meanfield,
        spatial=SpatialConfig(),
        device="cpu",
        dtype="float64",
    )
    gen = torch.Generator().manual_seed(5)
    ds = Dataset(x=torch.randn(6, 6, generator=gen, **CPU64), y=prob.Y, Q=None, period=None)
    inputs = sm.SpatialMeanfieldInputs(prob.spatial, prob.Phi0, torch.eye(6, **CPU64))
    prob = dataclasses.replace(prob, gamma=3 / N)
    return cfg, ds, inputs, prob, (U, x, y, mu, spec)


def with_linear(cfg: Config, **solver) -> Config:
    """cfg with SolverConfig fields replaced."""
    new = cfg.meanfield.solver.model_copy(update=solver)
    return cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"solver": new})})


def wide_oracle(prob: lin.LinearProblem, oracle) -> tuple[torch.Tensor, torch.Tensor]:
    """C and the plain Φ (P × P) of the wide problem at L = 1, from the scalar oracle in the
    shared data basis U. Data mode p has the prior σ = s0 x_p and tilt ĉ_p, and spatial mode q
    the second moment λ_q σ / (1 + λ_q σ (λ_q ĉ_p + λ_r)); C is its λ-weighted mean over the
    modes, Φ its plain mean."""
    U, x, y, mu, spec = oracle
    constants = (
        prob.prior_scale,
        prob.s,
        prob.alpha,
        prob.learning_prefactor,
        prob.rate_tilt,
        prob.gamma,
    )
    C, Phi = np.zeros(len(x)), np.zeros(len(x))
    for p in np.flatnonzero(x > 0):
        y_o = np.array([y[p] if o == p else 0.0 for o in range(len(y))])
        c, chat = mode_oracle(x[p], y_o, mu, [spec], 1, *constants)
        sigma = prob.prior_scale * x[p]
        moment = spec * sigma / (1 + spec * sigma * (spec * chat[0] + prob.rate_tilt))
        C[p], Phi[p] = c[0], moment.mean()
        assert abs(np.mean(spec * moment) - C[p]) < 1e-12 * C[p]  # the moments are the oracle's

    def in_basis(values: np.ndarray) -> torch.Tensor:
        return U @ torch.diag(torch.tensor(values, **CPU64)) @ U.T

    return in_basis(C), in_basis(Phi)


def failure_at_eta_one(prob: lin.LinearProblem, **settings) -> lin.IterationFailure | None:
    """Why `solve_linear` fails from eta = 1 at these settings (None if it converges)."""
    base = {"tol": 1e-12, "eta": 1.0, "eta_min": 1e-6, "max_sweeps": 10_000}
    try:
        lin.solve_linear(prob, lin.IterationSettings(**(base | settings)))
    except lin.LinearIterationError as err:
        return err.reason
    return None


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_run_meanfield_backs_off_a_damping_floor_reached_on_a_rising_residual(
    accel, tmp_path, monkeypatch
):
    """N = 7 (gamma = 3/7) with linear_eta_min = 0.15: from eta = 1 and 1/2 the damping falls to
    its floor on a rising residual (RESIDUAL_ROSE, a kind the back-off retries) and from 1/4 it
    converges. The damping used is saved and reloaded, and C and the plain Φ match the scalar
    oracle."""
    cfg, ds, inputs, prob, oracle = wide_config_and_inputs(N=7)
    cfg = with_linear(cfg, linear_tol=1e-12, linear_accel=accel, linear_eta_min=0.15)
    reason = failure_at_eta_one(prob, accel=accel, eta_min=0.15)
    assert reason is lin.IterationFailure.RESIDUAL_ROSE  # the precondition: a retried kind
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    lines: list[str] = []
    result = run(cfg, ds, tmp_path, log=lines.append)
    n_halved = sum("exact linear solve failed at" in line for line in lines)
    assert n_halved > 0 and result.spatial.eta == 2.0**-n_halved
    assert result.history["exact_eta"][0] <= result.spatial.eta  # the converged attempt's
    assert load_spatial_meanfield(tmp_path, cfg, "cpu").eta == result.spatial.eta
    C, Phi = wide_oracle(prob, oracle)
    assert rel(result.spatial.C[0], C) < 1e-10
    assert rel(result.Phi[0], Phi) < 1e-10  # the saved plain kernel, against the oracle


def test_the_sweep_cap_is_not_retried(tmp_path, monkeypatch):
    """A smaller damping only converges more slowly: the sweep cap raises at once, for the data
    solve and the Y = 0 solve (warned about once)."""
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_max_sweeps=3)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    lines: list[str] = []
    with (
        pytest.raises(mf.UnconvergedSolveError, match=r"sweep cap; tried linear_eta 1\)"),
        pytest.warns(
            lin.ReferenceSolveFailedWarning, match=r"sweep cap; tried linear_eta 1\)"
        ) as warned,
    ):
        run(cfg, ds, tmp_path, log=lines.append)
    assert not any("halving linear_eta" in line for line in lines)
    assert not any("Y = 0 reference solve failed at" in line for line in lines)
    assert sum(w.category is lin.ReferenceSolveFailedWarning for w in warned) == 1
    assert not (tmp_path / "meanfield" / "final.pt").exists()


def test_run_meanfield_backs_off_the_non_normalisable_window_on_a_six_decade_spectrum(
    tmp_path, monkeypatch
):
    """The PI's acceptance case: N = 8 (gamma = 3/8) under accel "none". From eta = 1, 1/2 and 1/4
    the tilts keep failing to be normalisable (NOT_NORMALISABLE_WINDOW, a retried kind); 1/8
    converges, is saved and reloaded, and C and the saved plain Φ match the scalar oracle."""
    cfg, ds, inputs, prob, oracle = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_tol=1e-12, linear_accel="none")
    window = lin.IterationFailure.NOT_NORMALISABLE_WINDOW
    assert failure_at_eta_one(prob, accel="none") is window  # the precondition
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    lines: list[str] = []
    result = run(cfg, ds, tmp_path, log=lines.append)
    halvings = [line for line in lines if "exact linear solve failed at" in line]
    assert len(halvings) == 3 and all(window.value in line for line in halvings)
    assert result.spatial.eta == 1 / 8
    assert load_spatial_meanfield(tmp_path, cfg, "cpu").eta == 1 / 8
    C, Phi = wide_oracle(prob, oracle)
    assert rel(result.spatial.C[0], C) < 1e-10
    assert rel(result.Phi[0], Phi) < 1e-10


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_the_pinned_six_decade_problem_is_solved_by_the_back_off(accel, tmp_path):
    """The pin of tests/test_linear_spatial.py itself (gamma = 0.4, which no integer N gives, so
    through `solve`, which `run_meanfield` calls): eta = 1 fails with the non-normalisable window
    and the back-off converges to the scalar oracle."""
    cfg, ds, inputs, _, oracle = wide_config_and_inputs(N=8)
    prob = dataclasses.replace(wide_problem()[0], gamma=0.4)
    assert failure_at_eta_one(prob, accel=accel) is lin.IterationFailure.NOT_NORMALISABLE_WINDOW
    meanfield = with_linear(cfg, linear_tol=1e-12, linear_accel=accel).meanfield
    lines: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        result = mf.solve(
            ds.x,
            ds.y,
            1,
            1.0,
            prob.rate_tilt,
            identity,
            prob.g,
            meanfield,
            log=lines.append,
            checkpoint_dir=tmp_path,
            config_hash="wide",
            gamma=0.4,
            spatial=inputs,
        )
    assert any("exact linear solve failed at" in line for line in lines)
    assert 1 / 16 <= result.spatial.eta < 1
    assert rel(result.spatial.C[0], wide_oracle(prob, oracle)[0]) < 1e-10


def test_a_prior_that_is_not_normalisable_is_not_retried(tmp_path, monkeypatch):
    """It does not depend on the damping. A config cannot give one (rate_tilt >= 0), so the start
    of the iteration is made to fail as a negative rate tilt makes it: each of the Y = 0 solve
    and the data solve starts once, no damping is halved, and the error names the kind."""
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    starts: list[int] = []

    def not_normalisable(prob):
        starts.append(1)
        raise lin.LinearIterationError(
            "the prior is not normalisable", lin.IterationFailure.PRIOR_NOT_NORMALISABLE
        )

    monkeypatch.setattr(lin, "_start", not_normalisable)
    lines: list[str] = []
    with (
        pytest.raises(mf.UnconvergedSolveError, match="prior not normalisable; tried linear_eta 1"),
        pytest.warns(lin.ReferenceSolveFailedWarning),
    ):
        run(cfg, ds, tmp_path, log=lines.append)
    assert len(starts) == 2
    assert not any("halving linear_eta" in line or "failed at" in line for line in lines)


def test_a_failure_carries_its_reason_dampings_and_notes_through_a_pickle():
    err = lin.LinearIterationError("the message", lin.IterationFailure.SWEEP_CAP)
    err.dampings = (1.0, 0.5)
    err.add_note("sweep cap; tried linear_eta 1, 0.5")
    again = pickle.loads(pickle.dumps(err))
    assert str(again) == "the message" and again.reason is lin.IterationFailure.SWEEP_CAP
    assert again.dampings == (1.0, 0.5)
    assert again.__notes__ == ["sweep cap; tried linear_eta 1, 0.5"]


RETRIED = {
    lin.IterationFailure.NOT_NORMALISABLE_WINDOW,
    lin.IterationFailure.DAMPING_FLOOR,
    lin.IterationFailure.RESIDUAL_ROSE,
}


@pytest.mark.parametrize("reason", list(lin.IterationFailure))
def test_backed_off_retries_exactly_the_non_normalisable_and_rising_residual_kinds(reason):
    """A fake attempt that fails with `reason` at every damping: a retried kind is tried at all
    five dampings and re-raised from the last, any other kind once."""
    settings = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10)
    tried: list[float] = []

    def attempt(damped: lin.IterationSettings) -> None:
        tried.append(damped.eta)
        raise lin.LinearIterationError("fails", reason)

    lines: list[str] = []
    with pytest.raises(lin.LinearIterationError) as err:
        mf.backed_off(settings, attempt, lines.append)
    expected = [1.0, 0.5, 0.25, 0.125, 0.0625] if reason in RETRIED else [1.0]
    assert tried == expected and err.value.dampings == tuple(expected)
    assert err.value.__notes__[-1].startswith(f"{reason.value}; tried linear_eta 1")
    assert len(lines) == len(expected) - 1
    assert mf.SPATIAL_RETRY_REASONS == RETRIED


def test_backed_off_returns_the_first_result_and_its_damping():
    settings = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=10)

    def attempt(damped: lin.IterationSettings) -> float:
        if damped.eta > 0.3:
            raise lin.LinearIterationError("fails", lin.IterationFailure.RESIDUAL_ROSE)
        return damped.eta * 10

    assert mf.backed_off(settings, attempt, silent) == (2.5, 0.25)


def isotropic_problem(rate_tilt: float = 0.2) -> lin.LinearProblem:
    gen = torch.Generator().manual_seed(7)
    X = torch.randn(6, 4, generator=gen, **CPU64)
    Y = 0.3 * torch.randn(6, 2, generator=gen, **CPU64)
    constants = {"prior_scale": 1.5, "g": 1.1, "alpha": 0.4, "learning_prefactor": 0.5}
    return lin.LinearProblem(
        Phi0=lin.input_kernel(X), Y=Y, L=2, gamma=0.2, rate_tilt=rate_tilt, **constants
    )


def test_the_start_of_the_iteration_raises_prior_not_normalisable_for_a_negative_rate_tilt():
    """No monkeypatch: I + rate_tilt Σ is not positive definite at a large negative rate tilt."""
    settings = lin.IterationSettings(tol=1e-10, eta=1.0, eta_min=1e-6, max_sweeps=100)
    with (
        pytest.raises(lin.LinearIterationError, match="prior") as err,
        pytest.warns(lin.ReferenceSolveFailedWarning),  # the Y = 0 solve fails the same way
    ):
        lin.solve_linear(isotropic_problem(rate_tilt=-100.0), settings)
    assert err.value.reason is lin.IterationFailure.PRIOR_NOT_NORMALISABLE


@pytest.mark.parametrize(
    ("rate_tilt", "settings", "reason"),
    [
        (-100.0, {}, lin.IterationFailure.PRIOR_NOT_NORMALISABLE),
        (0.2, {"max_sweeps": 1, "tol": 1e-14}, lin.IterationFailure.SWEEP_CAP),
        # eta_min above eta: the damped sweep's halving loop ends at once, at its floor
        (0.2, {"eta_min": 2.0}, lin.IterationFailure.DAMPING_FLOOR),
    ],
)
def test_the_ansatz_solve_raises_the_same_kinds(rate_tilt, settings, reason):
    prob = isotropic_problem(rate_tilt)
    base = {"tol": 1e-10, "eta": 1.0, "eta_min": 1e-6, "max_sweeps": 1000}
    with pytest.raises(lin.LinearIterationError) as err:
        solve_ansatz(prob, ansatz_basis(prob, "xx"), lin.IterationSettings(**(base | settings)))
    assert err.value.reason is reason


def test_the_snapshot_of_a_spatial_solve_says_so_and_the_live_figure_labels_c_hat(tmp_path):
    cfg = ring(PENALTY)
    ds = dataset_of(cfg)
    snapshots: list[mf.OuterSnapshot] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        result = run_meanfield(
            cfg, ds, net_of(cfg, ds), tmp_path, log=silent, on_outer=snapshots.append
        )
    assert snapshots and all(s.spatial for s in snapshots)
    assert torch.allclose(snapshots[-1].Phi, result.Phi)  # the plain kernel

    def titles(snapshot: mf.OuterSnapshot) -> list[str]:
        return axis_titles(live_figures(snapshot))

    assert any(t.startswith("Ĉ (tilt of C)") for t in titles(snapshots[-1]))
    plain = snapshots[-1]._replace(spatial=False)
    assert any(t.startswith("Φ̂") for t in titles(plain))
    assert not any(t.startswith("Ĉ") for t in titles(plain))
    assert any(t.startswith("Ĉ (tilt of C)") for t in titles_of_final(result))


def titles_of_final(result) -> list[str]:
    return axis_titles(final_figures(result))


def axis_titles(figures) -> list[str]:
    """The axis titles of the first (kernel) figure; every figure is closed."""
    titles = [ax.get_title() for ax in figures[0].axes]
    for figure in figures:
        plt.close(figure)
    return titles


# ------------------------------------------------------------------ refusals
def test_a_nonlinear_or_sampled_spatial_config_is_refused_before_writing_anything(tmp_path):
    cfg = ring(PENALTY)
    ds = dataset_of(cfg)
    tanh = single(cfg, phi="tanh")
    with pytest.raises(NonlinearMeanFieldDeferred):
        run_meanfield(tanh, ds, net_of(tanh, ds), tmp_path, log=silent)
    sampled = cfg.model_copy(
        update={"meanfield": cfg.meanfield.model_copy(update={"linear_single_site": "sampled"})}
    )
    with pytest.raises(SampledLinearSingleSiteDisabled):
        run_meanfield(sampled, ds, net_of(cfg, ds), tmp_path, log=silent)
    assert not (tmp_path / "meanfield").exists()


def test_the_spatial_prior_stays_refused_for_the_sampled_solver(tmp_path, monkeypatch):
    """Only the exact linear solve knows the spatial prior: were the sampled solve enabled (here
    by switching off `require_exact_linear`), a spatial config would still be refused."""
    cfg = single(ring(PENALTY), phi="tanh")
    cfg = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"n_points": 8})})
    ds = dataset_of(cfg)
    monkeypatch.setattr(mf, "require_exact_linear", lambda *_args: None)
    with pytest.raises(SpatialPriorUnsupportedError, match="exact linear"):
        run_meanfield(cfg, ds, net_of(cfg, ds), tmp_path, log=silent)
    assert not (tmp_path / "meanfield").exists()


def test_the_ansatz_solve_refuses_spatial_kernels():
    cfg = ring(PENALTY)
    prob, settings = config_linear_problem(cfg, dataset_of(cfg))
    with pytest.raises(ValueError, match="spatial"):
        compare_bases(prob, settings)
    with pytest.raises(ValueError, match="spatial"):
        predictor(prob, prob.Phi0)


# ------------------------------------------------------------------ hashes
def test_the_spatial_solve_version_moves_exact_spatial_solve_hashes_only(monkeypatch):
    """It moves the solve hash of a spatial phi = id config, not its train hash, not the solve
    hash of a config without the section, nor that of a spatial config the sampled solver
    would take (which refuses the spatial prior, so the spatial solve's version is not its)."""
    spatial = ring(PENALTY)
    plain = spatial.model_copy(update={"spatial": None})
    tanh = single(spatial, phi="tanh")
    others = [plain, tanh]
    before = [meanfield_hash(c) for c in others]
    solve_hash, train_hash = meanfield_hash(spatial), spatial.section_hash("data", "net", "train")
    monkeypatch.setattr("fct.config.SPATIAL_MEANFIELD_VERSION", mf.SPATIAL_MEANFIELD_VERSION + 1)
    assert meanfield_hash(spatial) != solve_hash
    assert spatial.section_hash("data", "net", "train") == train_hash
    assert [meanfield_hash(c) for c in others] == before


# ------------------------------------------------------------------ the exp solve stage
def test_exp_run_stage_solve_runs_a_tiny_spatial_experiment_end_to_end(tmp_path, capsys):
    """spatial_tiny (B = 1) with phi = id: train, then solve with the comparison with the net."""
    root = str(tmp_path)
    assert main(["exp", "init", root, "--preset", "spatial_tiny"]) == 0
    exp_file = tmp_path / "exp.json"
    exp_json = json.loads(exp_file.read_text())
    exp_json["axes"] = {"net.phi": ["id"]}
    exp_file.write_text(json.dumps(exp_json))
    assert main(["exp", "run", root, "--index", "0"]) == 0
    assert main(["exp", "run", root, "--index", "0", "--stage", "solve"]) == 0
    exp = load_exp(tmp_path)
    setting = expand(exp)[0]
    assert setting_status(tmp_path, exp, setting, "solve") == "done"
    cfg = setting_config(exp, setting)
    directory = setting_dir(tmp_path, setting)
    Phi, _, history = load_meanfield(directory, cfg, "cpu")
    assert Phi.shape == (1, cfg.data.P, cfg.data.P)
    assert "align_net" in history
    capsys.readouterr()
    assert main(["exp", "run", root, "--index", "0", "--stage", "solve"]) == 0
    assert "already done" in capsys.readouterr().out


# ------------------------------------------------------------------ the margin diagnostic
def direct_margins(prob: lin.LinearProblem, point: lin.Point) -> list[float]:
    """λ_min(I + λ S T_λ S) per layer, minimised over the spatial modes one at a time, at the
    lifted P × P point: Σ from point.Phi, T_λ = λ G + λ_r I. The null space of Σ, where the
    matrix is I, is left out by keeping the eigenvalues of its range (Σ's rank r)."""
    margins = []
    r = torch.linalg.matrix_rank(prob.Phi0).item()
    for l in range(prob.L):
        Sigma = lin.prior_cov(prob, l, point.Phi)
        w, V = torch.linalg.eigh(Sigma)
        V_r, S_r = V[:, -r:], torch.diag(w[-r:].clamp(min=0).sqrt())
        G = V_r.T @ point.Phi_hat_new[l] @ V_r
        values = [1.0] if prob.spatial is None else prob.spatial.hidden[l].values.tolist()
        per_mode = []
        for lam in values:
            T = lam * G + prob.rate_tilt * torch.eye(r, **CPU64)
            M = torch.eye(r, **CPU64) + lam * S_r @ T @ S_r
            per_mode.append(torch.linalg.eigvalsh(0.5 * (M + M.T))[0].item())
        margins.append(min(per_mode))
    return margins


@pytest.mark.parametrize("spatial", [True, False])
def test_saddle_margins_are_the_smallest_per_mode_eigenvalues(spatial):
    """At the first and last sweeps of a failing iteration (the shrunk phase_config, L = 2, the
    preset's beta, rate tilt 0.3): margins far from 1, negative in some layer, as the per-mode
    eigenvalues computed one mode at a time give them."""
    cfg = single(phase_config(L=2))
    prob, settings = config_linear_problem(cfg, dataset_of(cfg))
    prob = dataclasses.replace(prob, rate_tilt=0.3, spatial=prob.spatial if spatial else None)
    sweeps: list[lin.Sweep] = []
    with pytest.raises(lin.LinearIterationError):
        lin.solve_linear(prob, settings, lambda _k, sweep: sweeps.append(sweep))
    for sweep in (sweeps[0], sweeps[-1]):
        margins = lin.saddle_margins(prob, sweep.point)
        np.testing.assert_allclose(margins, direct_margins(prob, sweep.point), rtol=1e-8)
        assert margins.min() < -1 and (abs(margins - 1) > 0.5).all()
