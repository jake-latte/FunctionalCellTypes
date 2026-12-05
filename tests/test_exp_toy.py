"""The toy task in the experiment layer: its parameters (`ExpConfig.toy`), the shared online-learning
and bias-prior fields (`batch_size`, `bias_var`), and the linked axes the toy presets use (spectra,
and activation + negativity penalty)."""

import json

import pytest
from pydantic import ValidationError

from fct.exp import (
    ExpConfig,
    ToyParams,
    exp_text,
    expand,
    preset,
    preset_names,
    run_setting,
    save_exp,
    setting_config,
    setting_dir,
)
from fct.toy_analysis import load_toy_run, run_measures

SPECTRA = "data.toy_sector_dims+data.toy_sector_radii"
ACTIVATION = "net.phi+train.neg_lambda"


def _toy_exp(**changes) -> ExpConfig:
    """The `tiny` preset moved to the toy task, one hidden layer with biases, Adam."""
    base = preset("tiny").model_dump()
    tree = {
        **base,
        "description": None,
        "task": "toy",
        "L": 1,
        "bias": True,
        "phi": "id",
        "axes": {"net.N": [8]},
        **changes,
    }
    return ExpConfig.model_validate(tree)


def _config(exp: ExpConfig, index: int = 0):
    return setting_config(exp, expand(exp)[index])


# ---------------------------------------------------------------------------- the toy task
def test_the_toy_parameters_reach_the_data_section_with_D_in_equal_to_K():
    exp = _toy_exp(toy={"sector_dims": [2, 3], "sector_radii": [1.0, 0.5], "D_out": 7})
    data = _config(exp).data
    assert data.task == "toy"
    assert data.toy_sector_dims == [2, 3]
    assert data.toy_sector_radii == [1.0, 0.5]
    assert data.toy_D_out == 7
    assert data.D_in == 5
    assert data.P == exp.P
    assert data.seed == exp.seeds.data


def test_the_toy_parameters_default_to_the_data_config_defaults():
    from fct.config import DataConfig

    default = DataConfig()
    params = ToyParams()
    assert params.sector_dims == default.toy_sector_dims
    assert params.sector_radii == default.toy_sector_radii
    assert params.D_out == default.toy_D_out


def test_a_toy_parameter_the_task_refuses_fails_at_load():
    with pytest.raises(ValidationError, match="toy_sector_radii"):
        _toy_exp(toy={"sector_dims": [2, 3], "sector_radii": [1.0]})


def test_a_data_task_axis_may_name_the_toy_task():
    exp = _toy_exp(task="linear_teacher", bias=False, axes={"data.task": ["linear_teacher", "toy"]})
    assert [s.task for s in expand(exp)] == ["linear_teacher", "toy"]
    assert _config(exp, 1).data.task == "toy"


def test_an_unknown_task_on_the_data_task_axis_is_still_refused():
    with pytest.raises(ValidationError, match="unknown task 'circle'"):
        _toy_exp(axes={"data.task": ["toy", "circle"]})


# ---------------------------------------------------------------------------- shared fields
def test_batch_size_is_a_shared_field_that_reaches_the_train_section():
    exp = _toy_exp(batch_size=16)
    train = _config(exp).train
    assert train.batch_size == 16
    assert train.online


def test_batch_size_on_a_task_without_a_sampler_fails_at_load():
    with pytest.raises(ValidationError, match="batch_size"):
        ExpConfig.model_validate({**preset("tiny").model_dump(), "batch_size": 16})


def test_bias_var_is_a_shared_field_and_needs_biases():
    assert _config(_toy_exp(bias_var=0.5)).train.bias_var == 0.5
    with pytest.raises(ValidationError, match="bias_var"):
        _toy_exp(bias=False, bias_var=0.5)


@pytest.mark.parametrize("name", preset_names())
def test_the_new_fields_are_left_out_of_every_exp_json_at_their_defaults(name):
    """A preset that sets none of them writes the text it wrote before they existed."""
    exp = preset(name)
    tree = json.loads(exp_text(exp))
    for field, default in [("toy", ToyParams()), ("batch_size", None), ("bias_var", 1.0)]:
        if getattr(exp, field) == default:
            assert field not in tree


def test_the_new_fields_are_written_off_their_defaults():
    exp = _toy_exp(batch_size=16, bias_var=0.5, toy={"sector_dims": [4], "sector_radii": [1.0]})
    tree = json.loads(exp_text(exp))
    assert tree["batch_size"] == 16
    assert tree["bias_var"] == 0.5
    assert tree["toy"] == {"sector_dims": [4], "sector_radii": [1.0], "D_out": None}


# ---------------------------------------------------------------------------- linked axes
def test_the_spectra_and_activation_axes_link_their_fields():
    spectra = [[[4], [1.0]], [[2, 2], [1.0, 0.5]], [[2, 4], [1.0, 1.0]]]
    activations = [["id", 1.0], ["relu", 0.0], ["tanh", 1.0]]
    exp = _toy_exp(axes={SPECTRA: spectra, ACTIVATION: activations})
    settings = expand(exp)
    assert len(settings) == 9
    configs = [setting_config(exp, s) for s in settings]
    got = [
        (c.data.toy_sector_dims, c.data.toy_sector_radii, c.net.phi, c.train.neg_lambda)
        for c in configs
    ]
    want = [(d, r, phi, neg) for d, r in spectra for phi, neg in activations]
    assert got == want
    assert [c.data.D_in for c in configs[::3]] == [4, 4, 6]
    assert settings[4].relpath.name == (
        "s0004_toy_sector_dims2_2+toy_sector_radii1_0.5_relu+neg_lambda0"
    )


# ---------------------------------------------------------------------------- the monitor
def test_an_experiment_may_switch_the_monitor_off_and_trains_without_one(tmp_path):
    """The MIR needs at least two factor groups, and a one-sector toy spectrum has one; the toy
    measures read the weights, so a toy experiment runs unmonitored (monitor_int = 0)."""
    exp = _toy_exp(
        n_epochs=2,
        monitor_int=0,
        toy={"sector_dims": [4], "sector_radii": [1.0]},
        axes={"net.N": [8]},
    )
    assert _config(exp).train.monitor_int == 0
    save_exp(exp, tmp_path)
    run_setting(exp, 0, tmp_path, log=lambda _: None)
    run = load_toy_run(setting_dir(tmp_path, expand(exp)[0]))
    assert run.sectors.dims == (4,)


def test_the_modularity_experiment_refuses_to_run_without_a_monitor():
    """Its report and notebook read the MIR history, which an unmonitored run never writes."""
    with pytest.raises(ValidationError, match="monitor_int"):
        ExpConfig.model_validate({**preset("tiny").model_dump(), "monitor_int": 0})


def test_the_mir_readers_refuse_an_unmonitored_experiment_by_name():
    from fct.monitor import require_mir_monitor

    require_mir_monitor("mir", "the report", monitor_int=5)
    with pytest.raises(ValueError, match="the report reads the MIR monitor's history.*monitor_int"):
        require_mir_monitor("mir", "the report", monitor_int=0)


# ---------------------------------------------------------------------------- end to end
def test_a_toy_setting_trains_online_through_run_setting_and_reads_back(tmp_path):
    exp = _toy_exp(
        n_epochs=4,
        batch_size=8,
        optimizer="sgld",
        beta=10.0,
        lr=1e-3,
        sgld_step_version=2,
        rate_lambda=1.0,
        axes={ACTIVATION: [["id", 1.0], ["relu", 0.0]]},
    )
    save_exp(exp, tmp_path)
    for setting in expand(exp):
        run_setting(exp, setting.index, tmp_path, log=lambda _: None)
        run = load_toy_run(setting_dir(tmp_path, setting))
        assert run.law is not None  # online: the predictions use the task's law
        measures = run_measures(run)
        assert len(measures) == 1
        assert 0.0 <= measures[0].nonneg_overall <= 1.0
