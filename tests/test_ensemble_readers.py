"""Readers of trained runs on an ensemble (net.B > 1): an experiment trains it end to end with the
MIR monitor, readers that take a member index select one, and the others refuse loudly
instead of reading member 0 (CPU only, on the tiny spatial preset)."""

import pytest
import torch

from fct.activations import identity
from fct.cli import CliError, _load_net
from fct.config import MeanFieldConfig, NetConfig, resolve_dtype
from fct.exp import (
    expand,
    load_exp,
    preset,
    run_setting,
    save_exp,
    setting_dir,
    with_axes,
)
from fct.exp_view import load_setting_data
from fct.lrtune import evaluate_setting
from fct.meanfield import NonlinearMeanFieldDeferred, solve
from fct.model import EnsembleMLP, make_net
from fct.monitor import MIR_MONITOR_KEYS
from fct.report import SettingResult, load_setting_result
from fct.spatial_exp import load_exp_run, select_setting
from fct.spatial_view import train_in
from fct.train import load_trained

B = 3


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """spatial_tiny with one setting, an ensemble of B = 3, trained."""
    root = tmp_path_factory.mktemp("ensemble_exp")
    exp = with_axes(preset("spatial_tiny"), {"net.B": [B]})
    save_exp(exp, root)
    run_setting(exp, 0, root, log=lambda _: None)
    return root


def _directory_and_cfg(root):
    chosen = select_setting(root, {"net.B": B})
    return chosen.directory, chosen.cfg


def test_an_exp_trains_an_ensemble_with_a_member_axis_in_the_monitor(root):
    directory, cfg = _directory_and_cfg(root)
    net, history = load_trained(directory, cfg, torch.device("cpu"), resolve_dtype(cfg.dtype))
    assert isinstance(net, EnsembleMLP) and net.B == B
    for key in MIR_MONITOR_KEYS:
        calls = history[f"monitor_{key}"]
        assert all(len(call) == B and len(call[0]) == cfg.net.L for call in calls), key
    assert all(len(entry) == B for entry in history["loss"])


def test_load_exp_run_takes_a_member_and_refuses_without_one(root):
    chosen = select_setting(root, {"net.B": B})
    with pytest.raises(ValueError, match="ensemble of B=3"):
        load_exp_run(chosen)
    run, _ = load_exp_run(chosen, member=2)
    cfg = chosen.cfg
    net, history = load_trained(
        chosen.directory, cfg, torch.device("cpu"), resolve_dtype(cfg.dtype)
    )
    assert torch.equal(run.net.U, net.U[2])
    assert run.history["loss"] == [entry[2] for entry in history["loss"]]
    assert run.history["monitor_mir"] == [call[2] for call in history["monitor_mir"]]


def test_the_report_refuses_an_ensemble(root):
    exp = load_exp(root)
    (setting,) = expand(exp)
    with pytest.raises(ValueError, match="ensemble of B=3"):
        load_setting_result(root, exp, setting)


def test_the_cli_refuses_an_ensemble(root):
    directory, cfg = _directory_and_cfg(root)
    with pytest.raises(CliError, match="does not support ensembles"):
        _load_net(directory, cfg)


def test_the_exp_solve_stage_refuses_a_trained_nonlinear_ensemble(root):
    """An ensemble's solve is the theory alone (tests/test_exp_theory_solve.py), which exists
    for a linear network only: a tanh ensemble is refused as a single tanh network is."""
    exp = load_exp(root)
    with pytest.raises(NonlinearMeanFieldDeferred):
        run_setting(exp, 0, root, log=lambda _: None, stage="solve")
    assert not (setting_dir(root, expand(exp)[0]) / "meanfield" / "final.pt").exists()


def test_the_exp_solve_stage_refuses_a_nonlinear_ensemble_before_it_is_trained(tmp_path):
    """The refusal comes before anything is written."""
    exp = with_axes(preset("tiny"), {"net.B": [B]})
    save_exp(exp, tmp_path)
    with pytest.raises(NonlinearMeanFieldDeferred):
        run_setting(exp, 0, tmp_path, log=lambda _: None, stage="solve")
    assert not setting_dir(tmp_path, expand(exp)[0]).exists()


def test_the_solver_refuses_an_ensemble():
    net = make_net(NetConfig(N=4, L=1, phi="id", B=2), 3, 2, "cpu", torch.float64)
    X = torch.randn(4, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    Y = torch.randn(4, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    with pytest.raises(TypeError, match="ensemble of B=2"):
        solve(X, Y, 1, 1e-3, 1e-3, identity, 1.0, MeanFieldConfig(), net=net, log=print, gamma=0.0)


def test_the_spatial_view_refuses_to_train_an_ensemble(root, tmp_path):
    _, cfg = _directory_and_cfg(root)
    with pytest.raises(ValueError, match="net.B=3"):
        train_in(cfg, tmp_path)
    assert not any(tmp_path.iterdir())  # refused before writing anything


def test_exp_view_refuses_an_ensemble(root):
    exp = load_exp(root)
    (setting,) = expand(exp)
    directory = setting_dir(root, setting).relative_to(root)
    result = SettingResult(setting, "done", directory, history={})  # as if the report had loaded it
    with pytest.raises(ValueError, match="ensemble of B=3"):
        load_setting_data(root, result)


def test_lrtune_evaluation_refuses_an_ensemble(root):
    exp = load_exp(root)
    (setting,) = expand(exp)
    with pytest.raises(ValueError, match="ensemble of B=3"):
        evaluate_setting(root, exp, setting, held_out_seed=1)
