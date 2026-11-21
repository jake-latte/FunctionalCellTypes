"""Linked axes: one axis key naming several Config fields joined by `+`
(`"net.N+train.lr"`), whose values are lists that set those fields together, so fields that must
move together (N and its lr, a task's teacher and bounds) are one axis, not a product."""

import pytest

from fct.cli import main
from fct.exp import (
    ExpConfig,
    _label_part,
    axis_items,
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
            linear_teacher={
                **preset("large_data_tiny").linear_teacher.model_dump(),
                "n_features": 8,
            },
        )


def test_with_axes_accepts_a_linked_axis():
    exp = with_axes(preset("large_data_tiny"), {LINKED: PAIRS})
    assert len(expand(exp)) == 2


# --- labels ----------------------------------------------------------------------------------
def test_a_linked_label_shows_each_short_entry_with_its_field_name():
    assert _label_part(LINKED, [1024, 1.25e-5]) == "N1024+lr1.25e-05"


def test_a_linked_label_hashes_only_long_or_nested_entries():
    label = _label_part("net.N+spatial.x", [8, {"a": 1}])
    assert label.startswith("N8+x-") and len(label) < 20
    long_list = list(range(30))
    assert len(_label_part("net.N+data.latent_max", [8, long_list])) < 30


def test_the_task_label_is_compact_and_tells_the_tasks_apart():
    task = "data.teacher+data.orthonormal_scale+data.center+data.latent_min+data.latent_max"
    iso = _label_part(task, ["orthonormal", "variance_matched", True, [-1.0] * 3, [1.0] * 3])
    gauss = _label_part(task, ["gaussian", "unit", True, [-1.0] * 3, [1.0] * 3])
    aniso = _label_part(
        task, ["orthonormal", "variance_matched", True, [-1, -0.7, -0.4], [1, 0.7, 0.4]]
    )
    assert iso == "ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1"
    assert gauss.startswith("gauss+unit+center")
    assert len({iso, gauss, aniso}) == 3 and "0.7" in aniso


def test_single_field_labels_are_unchanged():
    assert _label_part("train.rate_lambda", 1e-6) == "rate_lambda1e-06"
    assert _label_part("net.phi", "tanh") == "phitanh"
    assert _label_part("data.latent_max", [1.0, 0.5]).startswith("latent_max-")  # hashed list


def test_the_linked_directory_names_read_N_and_lr():
    names = [s.relpath.name for s in expand(_exp({LINKED: PAIRS}))]
    assert names == ["s0000_N8+lr0.01", "s0001_N16+lr0.005"]


# --- other readers -----------------------------------------------------------------------------
def test_axis_items_flattens_linked_axes_into_field_values():
    axes = {LINKED: [8, 0.01], "train.beta": 10.0}
    assert axis_items(axes) == [("net.N", 8), ("train.lr", 0.01), ("train.beta", 10.0)]


def test_the_report_label_reads_the_fields_of_a_linked_axis():
    from fct.report import setting_label

    exp = _exp({LINKED: PAIRS})
    assert setting_label(expand(exp)[1]) == "N=16 lr=0.005"


# --- --set of a field an axis varies -----------------------------------------------------------
def _init(tmp_path, *sets, preset_name="large_data_tiny"):
    args = ["exp", "init", str(tmp_path / "r"), "--preset", preset_name]
    for item in sets:
        args += ["--set", item]
    return main(args)


@pytest.mark.parametrize("item", ["lr=0.5", "N=64"])
def test_set_of_a_field_a_linked_axis_varies_is_refused(tmp_path, item, capsys):
    assert _init(tmp_path, item, preset_name="linear_variants_finite_tiny") != 0
    err = capsys.readouterr().err
    assert "net.N+train.lr" in err and "--axis" in err
    assert not (tmp_path / "r" / "exp.json").exists()


def test_set_of_a_field_a_plain_axis_varies_is_refused(tmp_path, capsys):
    assert _init(tmp_path, "N=64") != 0  # large_data_tiny has the plain axis net.N
    assert "net.N" in capsys.readouterr().err


def test_set_of_a_field_no_axis_varies_is_accepted(tmp_path):
    assert _init(tmp_path, "n_epochs=200") == 0
