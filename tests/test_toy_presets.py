"""The toy presets (`toy` and its CPU twin `toy_tiny`): toy.tex's one-hidden-layer model with
biases on the 'toy' task, three latent spectra crossed with three activation settings, SGLD with
online learning. The tuned numbers (lr, beta, the penalties) live in the files; these tests pin
the design the PI decided and that the twin shares it."""

import math

import pytest
import torch

from fct.cli import main
from fct.data import task_dims
from fct.exp import expand, load_exp, preset, setting_config, setting_dir
from fct.toy_analysis import load_toy_run, population_law, run_measures

FULL, TINY = "toy", "toy_tiny"
SPECTRA = "data.toy_sector_dims+data.toy_sector_radii"
ACTIVATION = "net.phi+train.neg_lambda"
# iso: one sector d = 4; two-lambda: d = (2, 2), radii (1, 0.5); two-d: d = (2, 4), radii 1.
SPECTRA_VALUES = [[[4], [1.0]], [[2, 2], [1.0, 0.5]], [[2, 4], [1.0, 1.0]]]
# neg_lambda 1e5 = 100 rate_lambda for id and tanh: only the negativity term breaks phi = id's O(N)
# gauge symmetry, so it must dominate the rate term for the per-neuron measures to read anything
# but a random gauge. relu is non-negative by construction.
NEG_LAMBDA = 1e5
ACTIVATION_VALUES = [["id", NEG_LAMBDA], ["relu", 0.0], ["tanh", NEG_LAMBDA]]
SHARED = ("weight_lambda", "rate_lambda", "beta", "lr", "bias_var", "optimizer", "bias", "L")


@pytest.mark.parametrize("name", [FULL, TINY])
def test_the_axes_are_three_spectra_by_three_activation_settings(name):
    exp = preset(name)
    assert list(exp.axes) == [SPECTRA, ACTIVATION]
    assert exp.axes[SPECTRA] == SPECTRA_VALUES
    assert exp.axes[ACTIVATION] == ACTIVATION_VALUES
    assert len(expand(exp)) == 9


@pytest.mark.parametrize("name", [FULL, TINY])
def test_every_setting_is_the_toy_model_trained_online_with_sgld(name):
    exp = preset(name)
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        K = sum(cfg.data.toy_sector_dims)
        assert cfg.data.task == "toy"
        assert task_dims(cfg.data) == (K, K)  # x = z and D_out = K: M is square
        assert (cfg.net.L, cfg.net.bias, cfg.train.bias_var) == (1, True, 1.0)
        assert cfg.train.optimizer == "sgld" and cfg.train.member_noise
        assert cfg.train.online and cfg.train.samples_on
        # the toy measures read the weights; the MIR monitor needs two sectors, iso has one
        assert cfg.train.monitor_int == 0
        assert cfg.train.rate_lambda > 1  # the energy, not the bias prior, must set b
        assert cfg.train.neg_lambda == (0.0 if cfg.net.phi == "relu" else NEG_LAMBDA)


def test_the_full_preset_has_the_decided_sizes():
    exp = preset(FULL)
    assert (exp.N, exp.B, exp.batch_size, exp.P) == (64, 8, 256, 4096)
    assert exp.device == "auto"


def test_the_full_preset_has_the_decided_law_and_step():
    """The PI's values (2026-12-06): beta 1e5, rate_lambda 1e3, weight_lambda 1 and the SGLD step
    h = N lr = 0.2, at which the tuning measured T_eff beta = 1.00-1.01."""
    exp = preset(FULL)
    assert (exp.beta, exp.rate_lambda, exp.weight_lambda) == (1e5, 1e3, 1.0)
    assert exp.N * exp.lr == pytest.approx(0.2)


@pytest.mark.parametrize("name", [FULL, TINY])
def test_the_stiffest_penalty_keeps_the_step_stable(name):
    """The penalties are temperature-free, so their curvature in the SGLD drift is lambda / beta:
    h max(rate_lambda, neg_lambda) / beta <= 0.2 keeps the stiffest direction (the negativity
    term) stable and its discretisation error small."""
    exp = preset(name)
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        stiffest = max(cfg.train.rate_lambda, cfg.train.neg_lambda)
        assert cfg.net.N * cfg.train.lr * stiffest / cfg.train.beta <= 0.2 + 1e-12


def test_the_full_preset_samples_the_plateau():
    """Posterior samples start once the measures have plateaued (half the run) and end at the
    last step; the run saves checkpoints so an interrupted SLURM task resumes."""
    exp = preset(FULL)
    assert exp.sample_start >= exp.n_epochs // 2
    assert (exp.n_epochs - exp.sample_start) % exp.sample_int == 0
    assert exp.n_epochs % exp.save_int == 0 and exp.save_int < exp.n_epochs


def test_the_tiny_twin_shares_the_full_presets_design_at_small_sizes():
    full, tiny = preset(FULL), preset(TINY)
    assert tiny.axes == full.axes
    assert all(getattr(tiny, f) == getattr(full, f) for f in SHARED)
    assert tiny.N < full.N and tiny.B < full.B and tiny.n_epochs < full.n_epochs
    assert tiny.device == "cpu"


def test_the_two_lambda_spectrum_predicts_twice_the_weight_on_the_small_sector():
    """toy.tex's q_a = 1 / sqrt(lambda_a + a_a^2) with lambda_a = a_a^2 / (d_a + 2): the setting
    the rate_lambda scan reads."""
    exp = preset(FULL)
    cfg = setting_config(exp, expand(exp)[3])
    lambdas, radii = population_law(cfg, torch.device("cpu"), torch.float64)
    q = 1 / (lambdas + radii.square()).sqrt()
    assert (q[1] / q[0]).item() == pytest.approx(2.0)


def test_the_tiny_twin_runs_through_the_cli_and_reads_back(tmp_path, capsys):
    root = tmp_path / "toy_tiny"
    assert main(["exp", "init", str(root), "--preset", TINY]) == 0
    exp = load_exp(root)
    for setting in expand(exp):
        assert main(["exp", "run", str(root), "--index", str(setting.index)]) == 0
        run = load_toy_run(setting_dir(root, setting))
        assert run.law is not None and run.W.shape[0] == exp.B
        for measures in run_measures(run):
            assert math.isfinite(measures.off_block_mass)
            assert 0.0 <= measures.nonneg_overall <= 1.0
    capsys.readouterr()
