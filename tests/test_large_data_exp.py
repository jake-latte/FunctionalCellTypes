"""The large-data experiment: `large_data: {nu, alpha}` derives each setting's P and D_in from its
own N (P = round(nu N), D_in = round(P / alpha)); conflicting fields are refused; the derived
sizes and realised ratios are recorded in setting.json; `large_data_tiny` trains end to end."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from fct.cache import cache_paths, read_field
from fct.cli import main
from fct.exp import (
    ExpConfig,
    LargeData,
    exp_text,
    expand,
    large_data_sizes,
    preset,
    setting_config,
    setting_statuses,
    with_axes,
)
from fct.samples import sample_epochs
from fct.train import load_samples

NU, ALPHA = 2.5, 3.0
N_VALUES = [8, 12, 16, 21]


def _exp(**overrides) -> ExpConfig:
    """large_data_tiny with N over `N_VALUES`, nu and alpha chosen so that rounding matters."""
    dump = preset("large_data_tiny").model_dump()
    dump["large_data"] = {"nu": NU, "alpha": ALPHA}
    dump["axes"] = {"net.N": N_VALUES}
    dump.update(overrides)
    return ExpConfig.model_validate(dump)


def test_every_setting_gets_the_rounded_P_and_D_in_of_its_own_N():
    exp = _exp()
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        n = setting.axes["net.N"]
        assert cfg.net.N == n
        assert cfg.data.P == round(NU * n)
        assert cfg.data.D_in == round(round(NU * n) / ALPHA)


def test_the_derived_sizes_follow_the_axis_not_the_base_N():
    exp = _exp(N=64)
    sizes = [setting_config(exp, s).data.P for s in expand(exp)]
    assert sizes == [round(NU * n) for n in N_VALUES]


def test_a_P_that_disagrees_is_refused_naming_P():
    with pytest.raises(ValidationError, match=r"\bP\b.*large_data"):
        _exp(P=1000)


def test_n_features_that_disagrees_is_refused_naming_n_features():
    teacher = {**preset("large_data_tiny").linear_teacher.model_dump(), "n_features": 999}
    with pytest.raises(ValidationError, match="n_features"):
        _exp(linear_teacher=teacher)


@pytest.mark.parametrize("axis", ["data.P", "data.D_in"])
def test_an_axis_on_the_data_sizes_is_refused_naming_it(axis):
    with pytest.raises(ValidationError, match=axis):
        _exp(axes={"net.N": N_VALUES, axis: [4, 8]})


def test_a_task_other_than_linear_teacher_is_refused():
    with pytest.raises(ValidationError, match="linear_teacher"):
        _exp(task="object_action")


def test_a_task_axis_is_refused():
    with pytest.raises(ValidationError, match="data.task"):
        _exp(axes={"net.N": N_VALUES, "data.task": ["linear_teacher", "what_where"]})


def test_P_and_n_features_that_agree_with_every_setting_are_accepted():
    exp = _exp(axes={"net.N": [8]}, N=8)
    cfg = setting_config(exp, expand(exp)[0])
    explicit = _exp(
        axes={"net.N": [8]},
        N=8,
        P=cfg.data.P,
        linear_teacher={**exp.linear_teacher.model_dump(), "n_features": cfg.data.D_in},
    )
    assert setting_config(explicit, expand(explicit)[0]) == cfg


def test_without_large_data_P_and_n_features_are_required():
    dump = preset("tiny").model_dump()
    dump["P"] = None
    with pytest.raises(ValidationError, match="P"):
        ExpConfig.model_validate(dump)
    dump = preset("tiny").model_dump()
    dump["linear_teacher"]["n_features"] = None
    with pytest.raises(ValidationError, match="n_features"):
        ExpConfig.model_validate(dump)


def test_exp_json_of_a_large_data_experiment_omits_the_fields_it_derives():
    text = json.loads(exp_text(_exp()))
    assert "P" not in text and "n_features" not in text["linear_teacher"]
    assert text["large_data"] == {"nu": NU, "alpha": ALPHA}


def test_exp_json_without_the_block_is_what_it_was():
    text = json.loads(exp_text(preset("tiny")))
    assert "large_data" not in text and "P" in text and "n_features" in text["linear_teacher"]


def test_with_axes_keeps_the_large_data_block():
    exp = with_axes(_exp(), {"net.N": [8, 16]})
    assert exp.large_data is not None
    assert [setting_config(exp, s).data.P for s in expand(exp)] == [20, 40]


# ------------------------------------------------------------------------ sampling schedule
def test_large_data_draws_101_samples_per_chain_after_a_burn_in_of_10000_epochs():
    exp = preset("large_data")
    assert (exp.sample_start, exp.sample_int, exp.member_noise) == (10000, 100, True)
    train = setting_config(exp, expand(exp)[0]).train
    assert sample_epochs(train) == list(range(10000, 20001, 100))


def test_large_data_tiny_samples_within_its_epochs_with_member_noise():
    exp = preset("large_data_tiny")
    assert exp.member_noise
    assert sample_epochs(setting_config(exp, expand(exp)[0]).train) == [100, 200, 300]


# ------------------------------------------------------------------------ end to end
@pytest.mark.slow
def test_large_data_tiny_trains_through_the_cli_and_records_the_realised_ratios(tmp_path):
    # large_data_tiny: nu = alpha = 2, so (P, D) = (2 N, N) at each N on the axis.
    expected = {8: (16, 8), 16: (32, 16)}
    exp = preset("large_data_tiny")
    root = tmp_path / "ld"
    assert main(["exp", "init", str(root), "--preset", "large_data_tiny"]) == 0
    settings = expand(exp)
    assert [s.axes["net.N"] for s in settings] == list(expected)
    for index in range(len(settings)):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    assert [(i, s.axes["net.N"], status) for i, s, status in setting_statuses(root, exp)] == [
        (0, 8, "done"),
        (1, 16, "done"),
    ]
    for setting in settings:
        directory = root / setting.relpath
        n = setting.axes["net.N"]
        P, D = expected[n]
        record = json.loads((directory / "setting.json").read_text())
        data = json.loads((directory / "config.json").read_text())["data"]
        block = record["large_data"]
        assert (data["P"], data["D_in"]) == (P, D)
        assert (block["P"], block["D"]) == (P, D)
        assert block["P_over_N"] == pytest.approx(P / n)
        assert block["P_over_D"] == pytest.approx(P / D)
        assert (block["nu"], block["alpha"]) == (2.0, 2.0)
        history = read_field(cache_paths(directory).train / "final.pt", "history")
        assert torch.isfinite(torch.tensor(history["loss"])).all()
        # the pipeline check draws samples: epochs 100, 200, 300, each holding all B = 4 members
        samples = load_samples(directory)
        assert samples.epochs == (100, 200, 300)
        assert all(sample.members == (0, 1, 2, 3) for sample in samples)
        # the last sample is the final net, cast to float32
        final = read_field(cache_paths(directory).train / "final.pt", "net_state_dict")
        last = samples[-1].params
        assert set(last) == set(final)
        for name, value in final.items():
            assert torch.equal(last[name], value.to(torch.float32)), name


# ------------------------------------------------------------------------ the SLURM script
def test_the_slurm_script_sizes_one_gpu_task_per_setting_and_a_dry_run_submits_nothing(tmp_path):
    root = tmp_path / "ld"
    assert main(["exp", "init", str(root), "--preset", "large_data"]) == 0
    script = Path(__file__).parents[1] / "jobs" / "large_data.sh"
    env = {**os.environ, "FCT_PYTHON": sys.executable}
    run = subprocess.run(
        ["bash", str(script), str(root), "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert "--array=0-4" in run.stdout and "large_data_%A_%a" in run.stdout
    assert f"{script}  {root}" in run.stdout.replace("\\", "")
    header = [x for x in script.read_text().splitlines() if x.startswith("#SBATCH")]
    assert "#SBATCH --gres=gpu:1" in header and "#SBATCH -J large-data" in header


# ------------------------------------------------------------------------ axes, run Ns, rounding
def test_null_axes_are_refused_naming_large_data():
    # axes None means the built-in modularity axes, which vary data.task over all three tasks.
    with pytest.raises(ValidationError, match=r"large_data.*axes"):
        _exp(axes=None)


def test_only_the_N_values_that_run_must_give_valid_sizes():
    # N = 1 would give P = 0 at nu = 0.4, but net.N is an axis, so the base N never runs.
    exp = _exp(N=1, axes={"net.N": [8, 16]}, large_data={"nu": 0.4, "alpha": 1.0})
    assert [setting_config(exp, s).data.P for s in expand(exp)] == [3, 6]


def test_an_axis_value_that_rounds_to_zero_is_refused():
    with pytest.raises(ValidationError, match="P=0"):
        _exp(axes={"net.N": [1, 8]}, large_data={"nu": 0.4, "alpha": 1.0})


def test_the_base_N_is_used_when_net_N_is_not_an_axis():
    with pytest.raises(ValidationError, match="P=0"):
        _exp(N=1, axes={"train.lr": [1e-4]}, large_data={"nu": 0.4, "alpha": 1.0})


@pytest.mark.parametrize("bad", ["8", 8.0, True])
def test_a_non_integer_N_axis_value_is_refused_naming_the_field(bad):
    with pytest.raises(ValidationError, match="net.N"):
        _exp(axes={"net.N": [bad]})


# Ties round to the even integer (Python round); expected values are written out so that a change
# of rule is caught.
@pytest.mark.parametrize(
    "nu, alpha, N, expected",
    [
        (0.5, 1.0, 3, (2, 2)),  # P = 1.5 -> 2
        (0.5, 1.0, 5, (2, 2)),  # 2.5 -> 2
        (0.5, 1.0, 7, (4, 4)),  # 3.5 -> 4
        (0.5, 1.0, 9, (4, 4)),  # 4.5 -> 4
        (1.0, 2.0, 3, (3, 2)),  # D = 1.5 -> 2
        (1.0, 2.0, 5, (5, 2)),  # D = 2.5 -> 2
        (1.0, 2.0, 7, (7, 4)),  # D = 3.5 -> 4
    ],
)
def test_ties_round_to_even(nu, alpha, N, expected):
    assert large_data_sizes(LargeData(nu=nu, alpha=alpha), N) == expected


# ------------------------------------------------------------------------ float32 precision
def test_float32_training_does_not_enable_tf32(tmp_path):
    """On Ampere and newer GPUs TF32 would lower float32 matmuls to ~1e-3 precision. Nothing in
    fct sets it, so PyTorch's defaults hold: matmul TF32 off, matmul precision "highest". The
    flags are process-wide state readable on a CPU, so this holds the line without a GPU."""
    exp = _exp(
        dtype="float32",
        n_epochs=2,
        log_int=1,
        save_int=2,
        monitor_int=1,
        sample_start=1,
        axes={"net.N": [8]},
    )
    root = tmp_path / "f32"
    root.mkdir()
    (root / "exp.json").write_text(exp_text(exp))
    assert main(["exp", "run", str(root), "--index", "0"]) == 0
    assert not torch.backends.cuda.matmul.allow_tf32
    assert torch.get_float32_matmul_precision() == "highest"
