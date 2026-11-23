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
- `linear_theory.ansatz_free_kernel` on the ring at L = 1, gamma = 0, which gives C (C~ = C + delta I);
- the per-(data-mode, spatial-mode) scalar oracle of tests/test_linear_spatial.py on its
  six-decade spectrum, which the default damping cannot solve without backing off;
- a dense Gaussian-process predictor over the D_out x P outputs, for the theory's train MSE.
"""

import dataclasses
import json
import warnings

import numpy as np
import pytest
import torch

import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct import linear_theory as lt
from fct import spatial_meanfield as sm
from fct.activations import identity
from fct.ansatz_meanfield import compare_bases, predictor
from fct.cli import main
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import make_dataset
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
    inputs = sm.spatial_meanfield_inputs(cfg, ds, n)
    k = mf.network_constants(cfg.train.beta, cfg.train.weight_lambda, cfg.train.rate_lambda, n,
                             ds.y.shape[1], mf.action_readout_gain(cfg.net.readout, ds.y.shape[1]))  # fmt: skip
    prob = lin.LinearProblem(
        Phi0=inputs.Phi0, Y=ds.y[:n].to(torch.float64), L=cfg.net.L,
        prior_scale=k["prior_scale"], g=cfg.net.g, alpha=k["alpha"], rate_tilt=k["rate_tilt"],
        learning_prefactor=k["learning_prefactor"], gamma=ds.y.shape[1] / cfg.net.N,
        spatial=inputs.kernels,
    )  # fmt: skip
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


def test_the_history_compares_the_plain_kernel_with_the_net_and_the_spatial_train_mse(tmp_path):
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
    prob, _ = config_linear_problem(cfg, ds)
    f = lin.readout_predictor(prob, result.spatial.C[-1])
    mse = ((prob.Y - f) ** 2).mean().item()
    assert result.history["train_mse_theory"][-1] == pytest.approx(mse, rel=1e-12)


def test_the_readout_predictor_is_the_dense_gaussian_process_mean():
    """f = (K_out (x) C)(K_out (x) C + alpha I)^-1 vec Y over the D_out x P outputs, for a general
    K_out; without spatial kernels it is the isotropic kernel predictor."""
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
    prob = lin.LinearProblem(Phi0=C, Y=Y, L=1, prior_scale=1.0, g=1.0, alpha=0.3, rate_tilt=0.0,
                             learning_prefactor=0.5, gamma=0.1, spatial=spatial)  # fmt: skip
    G = torch.kron(K_out, C)  # vec over (output, point), output-major: Y.T flattened
    dense = G @ torch.linalg.solve(G + 0.3 * torch.eye(P * D_out, **CPU64), Y.T.reshape(-1))
    assert rel(lin.readout_predictor(prob, C), dense.reshape(D_out, P).T) < 1e-12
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
    meanfield = MeanFieldConfig(prior_scale=prob.prior_scale, alpha=prob.alpha,
                                rate_tilt=prob.rate_tilt,
                                learning_prefactor=prob.learning_prefactor)  # fmt: skip
    cfg = Config(
        data=DataConfig(P=6, D_in=6, d=3),
        net=NetConfig(N=N, L=1, phi="id", g=prob.g),
        train=TrainConfig(weight_lambda=1.0, rate_lambda=prob.rate_tilt, beta=1.0,
                          optimizer="sgld"),
        meanfield=meanfield,
        spatial=SpatialConfig(),
        device="cpu",
        dtype="float64",
    )  # fmt: skip
    gen = torch.Generator().manual_seed(5)
    ds = Dataset(x=torch.randn(6, 6, generator=gen, **CPU64), y=prob.Y, Q=None, period=None)
    inputs = sm.SpatialMeanfieldInputs(prob.spatial, prob.Phi0, torch.eye(6, **CPU64))
    prob = dataclasses.replace(prob, gamma=3 / N)
    return cfg, ds, inputs, prob, (U, x, y, mu, spec)


def with_linear(cfg: Config, **solver) -> Config:
    """cfg with SolverConfig fields replaced."""
    new = cfg.meanfield.solver.model_copy(update=solver)
    return cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"solver": new})})


def wide_oracle_C(prob: lin.LinearProblem, oracle) -> torch.Tensor:
    """C of the wide problem in the shared data basis U, from the scalar oracle."""
    U, x, y, mu, spec = oracle
    constants = (prob.prior_scale, prob.s, prob.alpha, prob.learning_prefactor, prob.rate_tilt,
                 prob.gamma)  # fmt: skip
    expected = np.zeros(len(x))
    for p in np.flatnonzero(x > 0):
        y_o = np.array([y[p] if o == p else 0.0 for o in range(len(y))])
        expected[p] = mode_oracle(x[p], y_o, mu, [spec], 1, *constants)[0][0]
    return U @ torch.diag(torch.tensor(expected, **CPU64)) @ U.T


def fails_at_eta_one(prob: lin.LinearProblem, accel: str) -> bool:
    settings = lin.IterationSettings(tol=1e-12, eta=1.0, eta_min=1e-6, max_sweeps=10_000,
                                     accel=accel)  # fmt: skip
    try:
        lin.solve_linear(prob, settings)
    except lin.LinearIterationError as err:
        return "not normalisable" in str(err)
    return False


def test_run_meanfield_backs_off_the_damping_on_a_six_decade_spectrum(tmp_path, monkeypatch):
    """N = 8 (gamma = 3/8) under accel "none": eta = 1, 1/2 and 1/4 fail and 1/8 converges to the
    oracle; the damping used is saved and reloaded."""
    cfg, ds, inputs, prob, oracle = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_tol=1e-12, linear_accel="none")
    assert fails_at_eta_one(prob, "none")  # the precondition: the back-off is needed
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    lines: list[str] = []
    result = run(cfg, ds, tmp_path, log=lines.append)
    halvings = [line for line in lines if "halving linear_eta" in line]
    assert len(halvings) == 3 and result.spatial.eta == 1 / 8
    assert result.history["exact_eta"][0] == 1 / 8  # the history is the converged attempt's
    assert load_spatial_meanfield(tmp_path, cfg, "cpu").eta == 1 / 8
    assert rel(result.spatial.C[0], wide_oracle_C(prob, oracle)) < 1e-10


@pytest.mark.parametrize("accel", ["anderson", "none"])
def test_the_pinned_six_decade_problem_is_solved_by_the_back_off(accel, tmp_path):
    """The pin of tests/test_linear_spatial.py itself (gamma = 0.4, which no integer N gives, so
    through `solve`, which `run_meanfield` calls): eta = 1 fails, the back-off converges to the
    scalar oracle."""
    cfg, ds, inputs, _, oracle = wide_config_and_inputs(N=8)
    prob = dataclasses.replace(wide_problem()[0], gamma=0.4)
    assert fails_at_eta_one(prob, accel)
    meanfield = with_linear(cfg, linear_tol=1e-12, linear_accel=accel).meanfield
    lines: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        result = mf.solve(
            ds.x, ds.y, 1, 1.0, prob.rate_tilt, identity, prob.g, meanfield, log=lines.append,
            checkpoint_dir=tmp_path, config_hash="wide", gamma=0.4, spatial=inputs,
        )  # fmt: skip
    assert any("halving linear_eta" in line for line in lines)
    assert 1 / 16 <= result.spatial.eta < 1
    assert rel(result.spatial.C[0], wide_oracle_C(prob, oracle)) < 1e-10


def test_the_back_off_reraises_the_last_failure_when_every_damping_fails(tmp_path, monkeypatch):
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_max_sweeps=3)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    lines: list[str] = []
    with (
        pytest.raises(mf.UnconvergedSolveError, match="linear_max_sweeps.*tried linear_eta"),
        pytest.warns(lin.ReferenceSolveFailedWarning) as warned,
    ):
        run(cfg, ds, tmp_path, log=lines.append)
    halvings = [line for line in lines if "halving linear_eta" in line]
    assert len(halvings) == 4  # 1 -> 1/2 -> 1/4 -> 1/8 -> 1/16, then the last error
    # The Y = 0 solve failed at every damping too: logged each time, warned about once
    assert sum("Y = 0 reference solve failed at" in line for line in lines) == 4
    assert sum(w.category is lin.ReferenceSolveFailedWarning for w in warned) == 1
    assert not (tmp_path / "meanfield" / "final.pt").exists()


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
def test_the_spatial_solve_version_moves_spatial_solve_hashes_only(monkeypatch):
    spatial = ring(PENALTY)
    plain = spatial.model_copy(update={"spatial": None})
    solve_hashes = (meanfield_hash(spatial), meanfield_hash(plain))
    train_hash = spatial.section_hash("data", "net", "train")
    monkeypatch.setattr("fct.config.SPATIAL_MEANFIELD_VERSION", mf.SPATIAL_MEANFIELD_VERSION + 1)
    assert meanfield_hash(spatial) != solve_hashes[0]
    assert meanfield_hash(plain) == solve_hashes[1]
    assert spatial.section_hash("data", "net", "train") == train_hash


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
