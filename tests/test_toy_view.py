"""The toy notebook's selection and loading layer (`fct.toy_view`): the facet selector over the
linked spectrum and activation axes, and the read-only loader of a done, a partial and a missing
setting, on the `toy_tiny` experiment trained through the CLI (`toy_tiny_root`)."""

import math
from pathlib import Path

import pytest
import torch

from fct.exp import Setting, expand, preset, setting_config, setting_dir
from fct.toy_view import (
    ACTIVATION_AXIS,
    SPECTRUM_AXIS,
    NoWeightsError,
    axis_names,
    choice_text,
    choose_toy_setting,
    load_overview,
    load_text,
    load_toy_exp,
    load_toy_setting,
    overview_table,
    read_chain,
    spectrum_name,
)
from tests.conftest import (
    TOY_ADAM_TINY_DONE,
    TOY_ADAM_TINY_PARTIAL,
    TOY_TINY_DONE,
    TOY_TINY_PARTIAL,
    TOY_TINY_PARTIAL_STEP,
)

SETTINGS = expand(preset("toy_tiny"))


# ------------------------------------------------------------------------------ names
@pytest.mark.parametrize(
    ("dims", "radii", "name"),
    [
        ([4], [1.0], "iso"),
        ([2, 2], [1.0, 0.5], "two-lambda"),
        ([2, 4], [1.0, 1.0], "two-d"),
        ([2, 2], [1.0, 1.0], "two-sector"),
        ([2, 2, 2], [1.0, 0.5, 0.2], "three-lambda"),
        ([1, 2, 3, 4, 5], [1.0] * 5, "5-d"),
    ],
)
def test_a_spectrum_is_named_by_its_sectors(dims, radii, name):
    assert spectrum_name(dims, radii) == name


def test_the_axes_of_the_toy_preset_have_short_names():
    spectra = [[[4], [1.0]], [[2, 2], [1.0, 0.5]], [[2, 4], [1.0, 1.0]]]
    assert axis_names(SPECTRUM_AXIS, spectra) == ["iso", "two-lambda", "two-d"]
    activations = [["id", 1e5], ["relu", 0.0], ["tanh", 1e5]]
    assert axis_names(ACTIVATION_AXIS, activations) == ["id", "relu", "tanh"]


def test_names_that_would_repeat_fall_back_to_the_full_values():
    names = axis_names(ACTIVATION_AXIS, [["id", 0.0], ["id", 1e5]])
    assert names == ["phi=id, neg_lambda=0", "phi=id, neg_lambda=100000"]


# ------------------------------------------------------------------------------ choosing
def test_a_setting_is_chosen_by_short_names():
    choice = choose_toy_setting(SETTINGS, {"spectrum": "two-lambda", "phi": "id"})
    assert choice.setting.index == 3
    text = choice_text(choice)
    assert "two-lambda" in text and "phi=id" in text and "not chosen" not in text


def test_a_setting_is_chosen_by_full_axis_values():
    facets = {SPECTRUM_AXIS: [[2, 4], [1.0, 1.0]], ACTIVATION_AXIS: ["tanh", 1e5]}
    assert choose_toy_setting(SETTINGS, facets).setting.index == 8


def test_a_number_given_for_one_field_of_a_linked_axis_snaps_to_its_nearest_value():
    facets = {"spectrum": "iso", "train.neg_lambda": 9e4, "net.phi": "tanh"}
    choice = choose_toy_setting(SETTINGS, facets)
    assert choice.setting.index == 2
    assert "neg_lambda 90000 snapped to 100000" in choice_text(choice)


def test_an_axis_left_out_takes_its_first_value_and_says_so():
    choice = choose_toy_setting(SETTINGS, {"phi": "relu"})
    assert choice.setting.index == 1
    assert "not chosen" in choice_text(choice) and "iso" in choice_text(choice)


def test_an_unknown_key_or_name_fails_naming_what_exists():
    with pytest.raises(ValueError, match="spectrum"):
        choose_toy_setting(SETTINGS, {"beta": 1.0})
    with pytest.raises(ValueError, match="id, relu, tanh"):
        choose_toy_setting(SETTINGS, {"phi": "sigmoid"})
    with pytest.raises(ValueError, match="iso, two-lambda, two-d"):
        choose_toy_setting(SETTINGS, {"spectrum": [[3], [1.0]]})


def test_requests_that_no_value_meets_or_several_do_are_refused():
    with pytest.raises(LookupError, match="no value"):
        choose_toy_setting(SETTINGS, {"phi": "relu", "train.neg_lambda": 1e5})
    with pytest.raises(LookupError, match="id, tanh"):
        choose_toy_setting(SETTINGS, {"train.neg_lambda": 1e5})


def test_a_repeated_name_is_only_chosen_by_its_full_name():
    axes = [["id", 0.0], ["id", 1e5]]
    settings = [
        Setting(i, {ACTIVATION_AXIS: value}, "toy", Path(f"toy/s{i}"))
        for i, value in enumerate(axes)
    ]
    with pytest.raises(ValueError, match="neg_lambda=100000"):
        choose_toy_setting(settings, {"phi": "id"})
    assert choose_toy_setting(settings, {"phi": "phi=id, neg_lambda=100000"}).setting.index == 1


# ------------------------------------------------------------------------------ loading
def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*"))}


def _setting(root: Path, index: int):
    root, exp, settings = load_toy_exp(root)
    return root, exp, settings[index]


def test_a_done_setting_is_read_from_final_pt_with_all_its_samples(toy_tiny_root):
    data = load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_DONE[1]))
    assert data.status == "done" and not data.provisional
    assert (data.step, data.n_steps) == (300, 300)
    assert data.run.W.shape == (2, 16, 4) and data.run.b.shape == (2, 16)
    assert data.chain.epochs == (100, 200, 300)
    assert data.chain.W.shape == (3, 2, 16, 4) and data.chain.b.shape == (3, 2, 16)
    torch.testing.assert_close(data.chain.W[-1], data.run.W)  # the last sample is the end state
    assert len(data.history["mse"]) == len(data.history["epoch"])
    assert data.label == "two-lambda / id"
    assert "done" in load_text(data)


def test_a_partial_setting_is_read_from_its_latest_checkpoint_and_says_so(toy_tiny_root):
    data = load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_PARTIAL))
    assert data.status == "partial" and data.provisional
    assert data.step == TOY_TINY_PARTIAL_STEP and data.n_steps == 300
    assert data.chain.epochs == (100, 200)
    text = load_text(data)
    assert "PARTIAL" in text and f"step {TOY_TINY_PARTIAL_STEP} of 300" in text
    assert "2 chain samples" in text


def test_a_setting_never_run_is_refused_with_its_status(toy_tiny_root):
    with pytest.raises(LookupError, match="missing"):
        load_toy_setting(*_setting(toy_tiny_root, 8))


def test_the_overview_lists_every_setting_with_its_status(toy_tiny_root):
    rows = load_overview(toy_tiny_root)
    assert [r.setting.index for r in rows] == list(range(9))
    statuses = {r.setting.index: r.status for r in rows}
    assert statuses[TOY_TINY_PARTIAL] == "partial"
    assert all(statuses[i] == "done" for i in TOY_TINY_DONE)
    assert sum(s == "missing" for s in statuses.values()) == 6
    done = rows[TOY_TINY_DONE[1]]
    assert math.isfinite(done.values["fit"][0]) and math.isfinite(done.values["mixing"][1])
    assert rows[8].values is None
    table = overview_table(rows)
    assert table.count("\n") >= 10  # header, rule, nine rows
    assert f"partial ({TOY_TINY_PARTIAL_STEP}/300)" in table and "missing" in table


def test_reading_writes_nothing_under_root(toy_tiny_root):
    before = _snapshot(toy_tiny_root)
    load_overview(toy_tiny_root)
    load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_PARTIAL))
    load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_DONE[0]))
    assert _snapshot(toy_tiny_root) == before


# ------------------------------------------------------------------------------ races
def test_a_run_that_finishes_between_two_status_reads_is_read_as_done(toy_tiny_root, monkeypatch):
    from fct import toy_view

    real = toy_view.setting_status
    answers = iter(["partial"])  # the first read, as a job at its last checkpoint gives it

    def status(*args):
        return next(answers, None) or real(*args)

    monkeypatch.setattr(toy_view, "setting_status", status)
    data = load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_DONE[1]))
    assert data.status == "done" and data.step == 300


def test_a_partial_setting_with_a_final_pt_is_refused_as_an_extension(toy_tiny_root, monkeypatch):
    from fct import toy_view

    monkeypatch.setattr(toy_view, "setting_status", lambda *args: "partial")
    with pytest.raises(NoWeightsError, match="extension") as err:
        load_toy_setting(*_setting(toy_tiny_root, TOY_TINY_DONE[1]))
    assert err.value.status == "partial"


def test_the_chain_stops_at_the_step_of_the_weights(toy_tiny_root):
    root, exp, settings = load_toy_exp(toy_tiny_root)
    setting = settings[TOY_TINY_DONE[1]]
    cfg = setting_config(exp, setting).model_copy(update={"device": "cpu"})
    chain = read_chain(setting_dir(root, setting), cfg, up_to=200)
    assert chain.epochs == (100, 200) and chain.left_out == 1
    assert read_chain(setting_dir(root, setting), cfg, up_to=50) is None


def test_an_adam_run_is_read_without_a_chain_and_says_why(toy_adam_tiny_root):
    data = load_toy_setting(*_setting(toy_adam_tiny_root, TOY_ADAM_TINY_DONE))
    assert data.status == "done" and data.chain is None
    assert (data.step, data.n_steps) == (300, 300)
    assert "draws no chain samples" in load_text(data) and "Adam" in load_text(data)


def test_a_partial_adam_run_is_read_from_its_checkpoint_without_a_chain(toy_adam_tiny_root):
    data = load_toy_setting(*_setting(toy_adam_tiny_root, TOY_ADAM_TINY_PARTIAL))
    assert data.provisional and data.chain is None and data.step == 200
    text = load_text(data)
    assert "PARTIAL, step 200 of 300" in text and "read from its latest checkpoint:" in text
    assert "draws no chain samples" in text
