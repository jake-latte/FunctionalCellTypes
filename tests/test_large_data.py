"""The large-data experiment: `large_data: {nu, alpha}` derives each setting's P and D_in from its
own N (P = round(nu N), D_in = round(P / alpha)); conflicting fields are refused; the derived
sizes and realised ratios are recorded in setting.json; `large_data_tiny` trains end to end."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from fct.cli import main
from fct.exp import ExpConfig, exp_text, expand, preset, setting_config, with_axes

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


# ------------------------------------------------------------------------ end to end
@pytest.mark.slow
def test_large_data_tiny_trains_through_the_cli_and_records_the_realised_ratios(tmp_path, capsys):
    exp = preset("large_data_tiny")
    root = tmp_path / "ld"
    assert main(["exp", "init", str(root), "--preset", "large_data_tiny"]) == 0
    n_settings = len(expand(exp))
    for index in range(n_settings):
        assert main(["exp", "run", str(root), "--index", str(index)]) == 0
    capsys.readouterr()
    assert main(["exp", "status", str(root)]) == 0
    assert capsys.readouterr().out.count("done") >= n_settings
    for setting in expand(exp):
        directory = root / setting.relpath
        record = json.loads((directory / "setting.json").read_text())
        data = json.loads((directory / "config.json").read_text())["data"]
        n = setting.axes["net.N"]
        block = record["large_data"]
        assert (block["P"], block["D"]) == (data["P"], data["D_in"])
        assert block["P"] == round(exp.large_data.nu * n)
        assert block["P_over_N"] == pytest.approx(block["P"] / n)
        assert block["P_over_D"] == pytest.approx(block["P"] / block["D"])
        assert (block["nu"], block["alpha"]) == (exp.large_data.nu, exp.large_data.alpha)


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
