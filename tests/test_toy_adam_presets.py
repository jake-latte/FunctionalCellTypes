"""The Adam twins of the toy presets (`toy_adam` and its CPU twin `toy_adam_tiny`): the minimum of
the objective whose law `toy` (and `toy_tiny`) samples with SGLD.

SGLD samples exp(-beta L), and the loss divides every penalty by beta (`fct.train.loss_coefficients`)
so that only the fit carries beta in the law. Adam minimises L at beta = 1, so the same L needs every
penalty coefficient divided by the SGLD beta (and bias_var multiplied by it). These tests pin that
mapping, the shared design, the schedule and the cluster walltime budget."""

import math
import re
from pathlib import Path

import pytest

from fct.cli import main
from fct.exp import (
    expand,
    load_exp,
    preset,
    same_experiment,
    setting_config,
    setting_dir,
    with_axes,
)
from fct.toy_analysis import load_toy_run, run_measures
from fct.train import loss_coefficients

PAIRS = [("toy", "toy_adam"), ("toy_tiny", "toy_adam_tiny")]
FULL, TINY = "toy_adam", "toy_adam_tiny"
ACTIVATION = "net.phi+train.neg_lambda"
# Everything but the optimiser, the law and the schedule is the SGLD preset's.
SHARED = ("N", "P", "B", "batch_size", "task", "L", "bias", "phi", "lr", "dtype", "device", "seeds")
SGLD_BETA = 1e5
# The cluster's speed measured on the `toy` run (about 4-5x slower than an RTX 4500), and the
# walltime of jobs/fct_exp.sh, read from its #SBATCH line below.
CLUSTER_SECONDS_PER_STEP = 0.011
JOB_SCRIPT = Path(__file__).parents[1] / "jobs" / "fct_exp.sh"
# The local convergence runs (scripts/toy_adam_convergence.py, docs/issues/toy-adam-preset.md):
# at two-lambda and two-d every measure of id and tanh is on its plateau by ID_TANH_PLATEAU; the
# slowest measure that plateaus at all, relu's mixing at two-lambda, by RELU_PLATEAU. (relu's
# mixing at two-d still drifts at 1e6 steps.)
ID_TANH_PLATEAU = 120_000
RELU_PLATEAU = 750_000
# The PI's run of 2026-12-07 (ROOT toy-adam): this experiment at 200000 steps.
PI_RUN_STEPS = 200_000


def _walltime_seconds() -> int:
    match = re.search(r"^#SBATCH -t (\d+)-(\d\d):(\d\d)$", JOB_SCRIPT.read_text(), re.MULTILINE)
    assert match, f"no '#SBATCH -t D-HH:MM' line in {JOB_SCRIPT}"
    days, hours, minutes = map(int, match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60


def test_the_twins_are_adam_at_beta_1_without_samples():
    for name in (FULL, TINY):
        exp = preset(name)
        assert (exp.optimizer, exp.beta) == ("adam", 1.0)
        assert (exp.sample_start, exp.sample_int, exp.member_noise) == (0, 0, False)
        assert exp.monitor_int == 0


def test_the_full_twin_is_the_pis_run_made_longer():
    """The PI's run (2026-12-07) was `exp init --preset toy` with these --set and --axis
    overrides at PI_RUN_STEPS steps; the preset is that experiment run longer, for relu's slow
    mixing, and nothing else differs (the SGLD step-rule marker it inherited from `toy`
    stays). n_epochs is in every train hash, so the PI's settings read stale under the preset."""
    toy = preset("toy")
    derived = with_axes(
        toy, {**toy.axes, ACTIVATION: [["id", 1.0], ["relu", 0.0], ["tanh", 1.0]]}
    ).model_copy(
        update={
            "optimizer": "adam",
            "beta": 1.0,
            "sample_start": 0,
            "sample_int": 0,
            "member_noise": False,
            "weight_lambda": 1e-5,
            "rate_lambda": 1e-2,
            "bias_var": 1e5,
            "n_epochs": PI_RUN_STEPS,
            "save_int": 10_000,
        }
    )
    full = preset(FULL)
    assert full.n_epochs > PI_RUN_STEPS
    assert same_experiment(full.model_copy(update={"n_epochs": PI_RUN_STEPS}), derived)


def test_the_full_twin_has_the_decided_values():
    exp = preset(FULL)
    assert (exp.weight_lambda, exp.rate_lambda, exp.bias_var) == (1e-5, 1e-2, 1e5)
    assert exp.axes[ACTIVATION] == [["id", 1.0], ["relu", 0.0], ["tanh", 1.0]]
    assert (exp.N, exp.B, exp.batch_size, exp.P) == (64, 8, 256, 4096)


@pytest.mark.parametrize(("sgld", "adam"), PAIRS)
def test_the_twin_shares_the_sgld_presets_design(sgld, adam):
    a, b = preset(sgld), preset(adam)
    assert all(getattr(a, f) == getattr(b, f) for f in SHARED)
    assert list(a.axes) == list(b.axes)
    assert [phi for phi, _ in a.axes[ACTIVATION]] == [phi for phi, _ in b.axes[ACTIVATION]]
    assert all(a.axes[axis] == b.axes[axis] for axis in a.axes if axis != ACTIVATION)


@pytest.mark.parametrize(("sgld", "adam"), PAIRS)
def test_every_setting_carries_the_sgld_settings_loss(sgld, adam):
    """Setting by setting, the loss coefficients Adam's loss carries are those of the SGLD loss
    (whose law is exp(-beta L)), and each raw penalty is the SGLD one divided by beta."""
    a, b = preset(sgld), preset(adam)
    assert a.beta == SGLD_BETA
    pairs = list(zip(expand(a), expand(b), strict=True))
    assert len(pairs) == 9
    for s, t in pairs:
        ca, cb = setting_config(a, s).train, setting_config(b, t).train
        assert loss_coefficients(cb) == pytest.approx(loss_coefficients(ca), rel=1e-12)
        assert cb.weight_lambda == pytest.approx(ca.weight_lambda / ca.beta, rel=1e-12)
        assert cb.rate_lambda == pytest.approx(ca.rate_lambda / ca.beta, rel=1e-12)
        assert cb.neg_lambda == pytest.approx(ca.neg_lambda / ca.beta, rel=1e-12)
        assert cb.bias_var == pytest.approx(ca.bias_var * ca.beta, rel=1e-12)
        assert setting_config(b, t).net.phi == setting_config(a, s).net.phi


def test_the_full_twin_runs_well_past_the_plateau_and_checkpoints_often():
    exp = preset(FULL)
    assert exp.n_epochs >= 5 * ID_TANH_PLATEAU and exp.n_epochs >= 1.5 * RELU_PLATEAU
    assert exp.n_epochs % exp.save_int == 0 and exp.n_epochs % exp.log_int == 0
    # a walltime kill loses at most save_int steps: a few minutes on the cluster
    assert exp.save_int * CLUSTER_SECONDS_PER_STEP <= 5 * 60


def test_a_setting_fits_in_half_the_job_walltime_on_the_cluster():
    exp = preset(FULL)
    assert exp.n_epochs * CLUSTER_SECONDS_PER_STEP <= 0.5 * _walltime_seconds()


def test_the_tiny_twin_is_smaller_and_on_the_cpu():
    full, tiny = preset(FULL), preset(TINY)
    assert tiny.N < full.N and tiny.B < full.B and tiny.n_epochs < full.n_epochs
    assert tiny.device == "cpu"
    assert all(getattr(tiny, f) == getattr(full, f) for f in ("weight_lambda", "rate_lambda"))
    assert tiny.bias_var == full.bias_var and tiny.axes == full.axes


def test_the_tiny_twin_runs_through_the_cli_and_reads_back(tmp_path, capsys):
    root = tmp_path / "toy_adam_tiny"
    assert main(["exp", "init", str(root), "--preset", TINY]) == 0
    exp = load_exp(root)
    for setting in expand(exp):
        assert main(["exp", "run", str(root), "--index", str(setting.index)]) == 0
        directory = setting_dir(root, setting)
        assert not (directory / "train" / "samples").exists()
        run = load_toy_run(directory)
        assert run.W.shape[0] == exp.B
        for measures in run_measures(run):
            assert math.isfinite(measures.off_block_mass)
            assert 0.0 <= measures.nonneg_overall <= 1.0
    capsys.readouterr()
