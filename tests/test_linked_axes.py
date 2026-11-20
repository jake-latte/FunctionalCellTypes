"""Linked axes: one axis key naming several Config fields joined by `+`
(`"net.N+train.lr"`), whose values are lists that set those fields together, so fields that must
move together (N and its lr, a task's teacher and bounds) are one axis, not a product."""

import pytest

from fct.exp import (
    ExpConfig,
    exp_hash,
    expand,
    large_data_run_Ns,
    preset,
    setting_config,
    with_axes,
)

LINKED = "net.N+train.lr"
PAIRS = [[8, 0.01], [16, 0.005]]


def _exp(axes: dict, **updates) -> ExpConfig:
    """large_data_tiny (SGLD, linear teacher) with `axes`."""
    dump = preset("large_data_tiny").model_dump()
    dump.update(updates)
    dump["axes"] = axes
    return ExpConfig.model_validate(dump)


def test_a_linked_axis_sets_its_fields_together():
    exp = _exp({LINKED: PAIRS})
    cfgs = [setting_config(exp, s) for s in expand(exp)]
    assert [(c.net.N, c.train.lr) for c in cfgs] == [(8, 0.01), (16, 0.005)]


def test_a_linked_axis_is_one_axis_in_the_product():
    exp = _exp({LINKED: PAIRS, "train.beta": [10.0, 20.0]})
    assert len(expand(exp)) == 4
    assert [s.axes[LINKED] for s in expand(exp)] == [PAIRS[0], PAIRS[0], PAIRS[1], PAIRS[1]]


def test_the_sizes_follow_the_n_of_a_linked_axis():
    exp = _exp({LINKED: PAIRS})
    assert large_data_run_Ns(exp) == [8, 16]
    assert [setting_config(exp, s).data.P for s in expand(exp)] == [16, 32]


def test_directory_names_are_distinct_and_path_safe():
    exp = _exp({LINKED: PAIRS})
    names = [s.relpath.name for s in expand(exp)]
    assert len(set(names)) == 2
    assert all("/" not in n and " " not in n for n in names)


def test_the_hash_depends_on_the_linked_values():
    a, b = _exp({LINKED: PAIRS}), _exp({LINKED: [PAIRS[0], [16, 0.004]]})
    assert exp_hash(a) != exp_hash(b)
    assert exp_hash(a) == exp_hash(ExpConfig.model_validate_json(a.model_dump_json()))


@pytest.mark.parametrize(
    "axes, match",
    [
        ({LINKED: [[8]]}, "net.N\\+train.lr"),  # wrong length
        ({LINKED: [8, 16]}, "net.N\\+train.lr"),  # values are not lists
        ({LINKED: PAIRS, "net.N": [8]}, "net.N"),  # a field on two axes
        ({"net.N+net.N": [[8, 8]]}, "net.N"),  # a field twice in one key
        ({"data.P+net.N": [[16, 8]]}, "data.P"),  # an experiment-owned field
        ({"net.N+train.nope": [[8, 1]]}, "train.nope"),  # an unknown field
        ({"net.N+": [[8]]}, "net.N\\+"),  # an empty part
        ({LINKED: [PAIRS[0], PAIRS[0]]}, "repeats"),  # a repeated value
    ],
)
def test_a_malformed_linked_axis_is_refused_naming_it(axes, match):
    with pytest.raises(ValueError, match=match):
        _exp(axes)


def test_a_non_integer_n_in_a_linked_axis_is_refused_under_large_data():
    with pytest.raises(ValueError, match="integers"):
        _exp({LINKED: [[8.5, 0.01]]})


def test_the_task_cannot_be_linked():
    with pytest.raises(ValueError, match="data.task"):
        _exp(
            {"data.task+net.N": [["linear_teacher", 8]]},
            large_data=None,
            P=16,
            linear_teacher={**preset("large_data_tiny").linear_teacher.model_dump(), "n_features": 8},
        )


def test_with_axes_accepts_a_linked_axis():
    exp = with_axes(preset("large_data_tiny"), {LINKED: PAIRS})
    assert len(expand(exp)) == 2
