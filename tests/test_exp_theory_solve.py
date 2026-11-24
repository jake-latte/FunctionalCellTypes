"""The theory-only mean-field solve of an ensemble setting (net.B > 1).

The mean-field theory does not depend on the ensemble size or on any member, so the exp solve
stage solves an ensemble setting once, without a network (no comparison with a net in its
history), and caches it under `theory_hash`: the solve hash of the setting's config as one
network (net.B = 1). That key moves no existing hash, and it does not change when the ensemble
grows (`exp extend`) or is trained. `load_theory_meanfield` reads it back (plain Phi, C, the
spectra, the damping), and `ring_view.load_ring_theory` offers it to the linear-ring view.

The reference is a direct solve of `config_linear_problem` (`solve_linear` and
`spatial_solution`), not the wiring under test.
"""

import warnings

import pytest
import torch

import fct.linear_meanfield as lin
from fct import ring_view
from fct.cache import read_config_hash
from fct.cli import main
from fct.data import make_dataset
from fct.exp import (
    expand,
    extend_experiment,
    load_exp,
    preset,
    run_setting,
    save_exp,
    setting_config,
    setting_dir,
    setting_status,
    with_axes,
)
from fct.meanfield import (
    NonlinearMeanFieldDeferred,
    TheoryOnlySolveError,
    TheorySolve,
    config_linear_problem,
    load_meanfield,
    load_spatial_meanfield,
    load_theory_meanfield,
    meanfield_hash,
    theory_hash,
)
from fct.train import with_ensemble_size
from tests.test_spatial_meanfield_inputs import phase_config

B = 3


def silent(_msg):
    pass


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def ring_exp(B: int = B, n_epochs: int = 20):
    """linear_ring_tiny (four settings: penalty / whitened x two lrs) as an ensemble of B, with a
    training run short enough for a test."""
    return preset("linear_ring_tiny").model_copy(
        update={"B": B, "n_epochs": n_epochs, "log_int": 10, "save_int": 10, "monitor_int": 10}
    )


def direct(cfg):
    """The plain Phi and C of a direct solve of the problem `config_linear_problem` builds."""
    dataset = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    problem, settings = config_linear_problem(cfg, dataset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        solution = lin.spatial_solution(problem, lin.solve_linear(problem, settings))
    return solution.Phi, solution.C


def solve_files(directory):
    return sorted(p.name for p in (directory / "meanfield").iterdir())


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """The ring ensemble's solve stage run over every setting, before any training."""
    root = tmp_path_factory.mktemp("ring_theory")
    save_exp(ring_exp(), root)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        assert main(["exp", "run", str(root), "--stage", "solve"]) == 0
    return root


# ------------------------------------------------------------------ the cache key
def test_the_theory_key_is_the_solve_hash_of_one_network_and_moves_no_hash():
    exp = ring_exp()
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        one = with_ensemble_size(cfg, 1)
        assert theory_hash(cfg) == meanfield_hash(one) == theory_hash(one)
        assert theory_hash(with_ensemble_size(cfg, 7)) == theory_hash(cfg)
        assert meanfield_hash(cfg) != meanfield_hash(one)  # B stays in the ensemble's own hash


# ------------------------------------------------------------------ the solve stage
def test_the_solve_stage_solves_each_ensemble_setting_once_without_a_net(solved):
    exp = load_exp(solved)
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        directory = setting_dir(solved, setting)
        assert solve_files(directory) == ["final.pt"]  # one solve, not one per member
        assert read_config_hash(directory / "meanfield" / "final.pt") == theory_hash(cfg)
        assert setting_status(solved, exp, setting, "solve") == "done"
        assert not (directory / "train" / "final.pt").exists()
        theory = load_theory_meanfield(directory, cfg, "cpu")
        assert isinstance(theory, TheorySolve)
        assert "align_net" not in theory.history and "dist_net" not in theory.history
        assert all(mse is None for mse in theory.history["train_mse_net"])


def test_the_theory_equals_a_direct_solve_of_the_config_linear_problem(solved):
    exp = load_exp(solved)
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        theory = load_theory_meanfield(setting_dir(solved, setting), cfg, "cpu")
        Phi, C = direct(cfg)
        assert rel(theory.Phi, Phi) < 1e-10
        assert rel(theory.C, C) < 1e-10
        assert rel(theory.Phi, theory.C) > 1e-3  # the test tells the two kernels apart
        assert theory.eta == cfg.meanfield.solver.linear_eta
        assert theory.n_points == cfg.data.P
        assert theory.spatial is not None and theory.spatial.eta == theory.eta
        assert len(theory.spatial.hidden) == cfg.net.L


def test_a_rerun_reuses_the_theory(solved, capsys):
    exp = load_exp(solved)
    finals = [setting_dir(solved, s) / "meanfield" / "final.pt" for s in expand(exp)]
    before = [f.stat().st_mtime_ns for f in finals]
    capsys.readouterr()
    assert main(["exp", "run", str(solved), "--stage", "solve"]) == 0
    out = capsys.readouterr().out
    assert out.count("already done (solve)") == len(finals)
    assert [f.stat().st_mtime_ns for f in finals] == before


def test_exp_status_reports_the_theory_solve_per_setting(solved, tmp_path, capsys):
    capsys.readouterr()
    assert main(["exp", "status", str(solved), "--stage", "solve"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[:4]] == ["done"] * 4
    assert "4 done, 0 partial, 0 missing, 0 stale" in lines
    assert lines[-1].startswith("all settings are ensembles (net.B > 1)")
    assert "theory alone" in lines[-1]
    assert main(["exp", "status", str(solved)]) == 0  # the train stage has no such line
    assert "theory alone" not in capsys.readouterr().out
    fresh = tmp_path / "fresh"
    save_exp(ring_exp(), fresh)
    assert main(["exp", "status", str(fresh), "--stage", "solve"]) == 0
    assert "0 done, 0 partial, 4 missing, 0 stale" in capsys.readouterr().out


def test_the_theory_stays_done_when_the_ensemble_is_trained_and_extended(tmp_path, capsys):
    """Training the members adds nothing the theory compares with, and growing the ensemble
    leaves its key alone: neither makes the theory stale or solves it again."""
    exp = with_axes(ring_exp(), {"spatial.parametrisation": ["whitened"], "train.lr": [3.75e-05]})
    save_exp(exp, tmp_path)
    run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    final = setting_dir(tmp_path, expand(exp)[0]) / "meanfield" / "final.pt"
    stamp = final.stat().st_mtime_ns
    run_setting(exp, 0, tmp_path, log=silent)  # train the B members
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "done"
    extended = extend_experiment(tmp_path, 2)
    assert setting_status(tmp_path, extended, expand(extended)[0], "solve") == "done"
    capsys.readouterr()
    run_setting(extended, 0, tmp_path, log=print, stage="solve")
    assert "already done (solve)" in capsys.readouterr().out
    assert final.stat().st_mtime_ns == stamp


def test_a_single_network_solve_still_compares_with_the_net(tmp_path):
    """B = 1 keeps its solve: under meanfield_hash, with the net in the history."""
    exp = with_axes(
        ring_exp(B=1), {"spatial.parametrisation": ["whitened"], "train.lr": [3.75e-05]}
    )
    save_exp(exp, tmp_path)
    run_setting(exp, 0, tmp_path, log=silent)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    setting = expand(exp)[0]
    cfg = setting_config(exp, setting)
    directory = setting_dir(tmp_path, setting)
    assert read_config_hash(directory / "meanfield" / "final.pt") == meanfield_hash(cfg)
    assert "align_net" in load_meanfield(directory, cfg, "cpu")[2]
    # read as the theory, the single network's comparison is dropped: it is not the ensemble's
    history = load_theory_meanfield(directory, cfg, "cpu").history
    assert not {"align_net", "dist_net"} & set(history)
    assert all(mse is None for mse in history["train_mse_net"])


def test_the_single_network_loaders_point_an_ensemble_theory_to_its_loader(solved):
    exp = load_exp(solved)
    setting = expand(exp)[0]
    cfg, directory = setting_config(exp, setting), setting_dir(solved, setting)
    for loader in (load_meanfield, load_spatial_meanfield):
        with pytest.raises(TheoryOnlySolveError, match="load_theory_meanfield"):
            loader(directory, cfg, "cpu")


# ------------------------------------------------------------------ failures and refusals
def phase_exp(tmp_path):
    """A shrunk phase_transition ensemble (B = 8) at L = 1, which solves, and L = 2, which has
    no normalisable saddle at the preset's beta (docs/issues/spatial-mf-wiring.md, Open)."""
    cfg = phase_config()
    base = preset("phase_transition").model_copy(
        update={
            "N": cfg.net.N, "P": cfg.data.P, "device": "cpu", "lr": cfg.train.lr,
            "linear_teacher": preset("tiny").linear_teacher.model_copy(update={"n_features": 8}),
            "spatial": cfg.spatial,
        }
    )  # fmt: skip
    exp = with_axes(base, {"spatial.d": [2], "spatial.lambda_max": [0.5], "net.L": [1, 2]})
    save_exp(exp, tmp_path)
    return exp


def test_a_setting_without_a_saddle_fails_alone_and_says_why(tmp_path, capsys):
    exp = phase_exp(tmp_path)
    assert all(setting_config(exp, s).net.B > 1 for s in expand(exp))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["exp", "run", str(tmp_path), "--stage", "solve"]) == 1
    err = capsys.readouterr().err
    assert "setting 1 failed: UnconvergedSolveError" in err
    assert "tried linear_eta 1, 0.5, 0.25, 0.125, 0.0625" in err
    assert "1 of 2 settings failed: [1]" in err
    assert "Traceback" not in err
    statuses = [setting_status(tmp_path, exp, s, "solve") for s in expand(exp)]
    assert statuses == ["done", "missing"]
    assert not (setting_dir(tmp_path, expand(exp)[1]) / "meanfield" / "final.pt").exists()


def test_a_nonlinear_ensemble_is_refused_before_anything_is_written(tmp_path):
    exp = with_axes(preset("spatial_tiny"), {"net.B": [B]})
    save_exp(exp, tmp_path)
    with pytest.raises(NonlinearMeanFieldDeferred):
        run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    assert not setting_dir(tmp_path, expand(exp)[0]).exists()


# ------------------------------------------------------------------ the ring view
def test_the_ring_view_loads_the_cached_theory(solved):
    exp = load_exp(solved)
    for run in ring_view.load_ring_settings(solved):
        theory = ring_view.load_ring_theory(run)
        cfg = setting_config(exp, run.chosen.setting)
        expected = load_theory_meanfield(setting_dir(solved, run.chosen.setting), cfg, "cpu")
        assert torch.equal(theory.Phi, expected.Phi) and torch.equal(theory.C, expected.C)
        assert not run.trained  # the theory does not need the members


def test_the_ring_view_says_how_to_make_a_missing_theory(tmp_path):
    save_exp(ring_exp(), tmp_path)
    (run, *_) = ring_view.load_ring_settings(tmp_path)
    with pytest.raises(FileNotFoundError) as err:
        ring_view.load_ring_theory(run)
    message = str(err.value)
    assert message.endswith(f"run `python -m fct exp run {tmp_path} --index 0 --stage solve`")
    assert message.count("python -m fct") == 1
