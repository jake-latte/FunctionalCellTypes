"""The phase-transition views on an ensemble experiment whose grid has a hidden length-scale axis and
no depth axis (the `modularity_phase_transition` axes): choosing a setting from any facet axes,
mean and spread over the members of every setting, a rate_lambda of 0 on the heat-map axes, and
the loaders on a tiny trained ensemble experiment.

Index order (phi slowest, then length_scale, weight_lambda, rate_lambda fastest): indices 0..7 are
phi id, 8..15 tanh; within a phi, 0..3 are length_scale 0 and 4..7 are 0.1; within those, w0 r0,
w0 r1, w1 r0, w1 r1.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from fct import draw
from fct.exp import expand, run_setting, save_exp
from fct.exp_report import MirRecord, mir_matrix
from fct.exp_view import (
    LAMBDA_R_AXIS,
    LAMBDA_W_AXIS,
    PHI_AXIS,
    SCALE_AXIS,
    axes_text,
    axis_values,
    choose_setting,
    exp_selection,
    facet_axes,
    facet_of,
    load_exp_results,
    matrix_items,
    member_items,
    ratio_items,
    snap_text,
    snap_to_axis,
    tuning_items,
)
from fct.report import SettingResult, load_results
from tests.report_helpers import N_MEMBERS, QUIET, tiny_ensemble_exp

FACET = {PHI_AXIS: "tanh", SCALE_AXIS: 0.1}
GLOBAL = {"facet": FACET, "kind": "raw"}


def member_raw(index: int, member: int) -> float:
    return index / 32 + member / 64


def history(
    index: int, offset: float = 0.0, member: int | None = None, n_members: int = N_MEMBERS
) -> dict:
    """Two monitor calls of a one-layer net, only the last is the final MIR. `member` None gives
    the ensemble history of `n_members` members (calls, members, layers), an int that member's
    own history."""
    members = range(n_members) if member is None else [member]
    last = [[member_raw(index, b) + offset] for b in members]
    first = [[-1.0] for _ in members]
    if member is not None:
        last, first = last[0], first[0]

    def column(shift: float):
        shifted = (
            [[v + shift for v in row] for row in last]
            if member is None
            else [v + shift for v in last]
        )
        return [first, shifted]

    return {
        "monitor_epoch": [0, 6],
        "monitor_mir": column(0.0),
        "monitor_mir_corrected": column(0.5),
        "monitor_mir_chance": column(-0.5),
    }


def synthetic(status_by_index: dict[int, str]) -> list[SettingResult]:
    """One ensemble result per setting: `done`, `partial` (provisional), `pending` (partial, its
    extension from one member to N_MEMBERS not trained yet) or, by default, `missing`.
    Member b of setting i has raw MIR i/32 + b/64 and corrected that plus 0.5."""
    out = []
    for s in expand(tiny_ensemble_exp()):
        status = status_by_index.get(s.index, "missing")
        if status == "missing":
            out.append(SettingResult(s, status, Path("none")))
            continue
        pending = status == "pending"
        out.append(
            SettingResult(
                s,
                "partial" if pending else status,
                Path("x"),
                note="the extension is pending" if pending else None,
                history=history(s.index, member=0),
                members=history(s.index, n_members=1 if pending else N_MEMBERS),
                epoch=4,
                n_epochs=6,
                member=0,
                extension=(1, N_MEMBERS) if pending else None,
            )
        )
    return out


# ------------------------------------------------------------------ axes and choosing
def test_the_facets_are_the_axes_that_are_not_the_heat_map_axes():
    results = synthetic({})
    assert facet_axes(results) == [PHI_AXIS, SCALE_AXIS]
    values = axis_values(results)
    assert values[SCALE_AXIS] == [0.0, 0.1] and values[PHI_AXIS] == ["id", "tanh"]
    assert values[LAMBDA_R_AXIS] == [0.0, 1e-6] and values[LAMBDA_W_AXIS] == [1e-6, 1.0]


def test_choose_setting_snaps_a_numeric_facet_and_keeps_zero_lambda_exact():
    choice = choose_setting(synthetic({}), {PHI_AXIS: "tanh", SCALE_AXIS: 0.09}, 0.0, 0.5)
    assert choice.result.setting.index == 8 + 4 + 2  # tanh, 0.1, w1 (nearer 1 than 1e-6), r0
    assert choice.snapped[SCALE_AXIS].value == 0.1 and not choice.snapped[SCALE_AXIS].exact
    assert choice.snapped[LAMBDA_R_AXIS].exact  # 0 is an axis value, not snapped
    assert facet_of(choice) == FACET
    assert "length_scale 0.09 snapped to 0.1" in snap_text(choice)


def test_an_omitted_facet_defaults_to_the_first_axis_value_and_says_so():
    choice = choose_setting(synthetic({}), {PHI_AXIS: "tanh"}, 1e-6, 1e-6)
    assert choice.result.setting.axes[SCALE_AXIS] == 0.0
    assert "length_scale" in snap_text(choice) and "first value" in snap_text(choice)


def test_choose_setting_rejects_an_unknown_axis_or_activation():
    with pytest.raises(ValueError, match="not an axis"):
        choose_setting(synthetic({}), {"net.L": 1}, 1e-6, 1e-6)
    with pytest.raises(ValueError, match="phi.*tanh"):
        choose_setting(synthetic({}), {PHI_AXIS: "gelu"}, 1e-6, 1e-6)


def test_log_snap_keeps_a_zero_candidate_for_an_exact_zero_request_only():
    assert snap_to_axis(0.0, [0.0, 1e-6, 1e-3], log=True).value == 0.0
    near = snap_to_axis(1e-7, [0.0, 1e-6, 1e-3], log=True)
    assert near.value == 1e-6 and not near.exact  # a positive request never snaps to 0
    with pytest.raises(ValueError, match="non-positive"):
        snap_to_axis(0.0, [1e-6, 1e-3], log=True)


def test_axes_text_lists_the_facets_and_the_heat_map_axes():
    text = axes_text(synthetic({}))
    assert "phi: id, tanh" in text and "length_scale: 0, 0.1" in text
    assert "lambda_w: 1e-06, 1" in text and "lambda_r: 0, 1e-06" in text


# ------------------------------------------------------------------ ensemble summaries
def test_a_cell_is_the_mean_over_members_with_the_standard_error():
    sel = exp_selection(synthetic({12: "done", 13: "done"}), FACET, "raw")
    assert sel.n_layers == 1 and sel.lambda_r_values == [0.0, 1e-6]
    means = {(r.lambda_r, r.lambda_w): r.mir for r in sel.records}
    assert means[(0.0, 1e-6)] == pytest.approx(12 / 32 + 1 / 128)
    assert means[(1e-6, 1e-6)] == pytest.approx(13 / 32 + 1 / 128)
    # two members 1/64 apart: standard deviation (1/64)/sqrt(2), standard error 1/128
    assert sel.sem[(0.0, 1e-6, 0)] == pytest.approx(1 / 128)
    np.testing.assert_allclose(sel.members[(0.0, 1e-6, 0)], [12 / 32, 12 / 32 + 1 / 64])
    assert sel.n_members == N_MEMBERS


def test_kind_selects_the_corrected_history_of_every_member():
    sel = exp_selection(synthetic({12: "done"}), FACET, "corrected")
    np.testing.assert_allclose(sel.members[(0.0, 1e-6, 0)], [12 / 32 + 0.5, 12 / 32 + 0.5 + 1 / 64])


def test_a_single_network_history_is_an_ensemble_of_one_with_no_standard_error():
    results = synthetic({12: "done"})
    results[12] = SettingResult(
        results[12].setting, "done", Path("x"), history=history(12, member=0), members=None
    )
    sel = exp_selection(results, FACET, "raw")
    assert sel.n_members == 1 and np.isnan(sel.sem[(0.0, 1e-6, 0)])


def test_settings_with_different_member_counts_fail_loudly():
    results = synthetic({12: "done", 13: "done"})
    results[13] = SettingResult(
        results[13].setting, "done", Path("x"), history=history(13, member=0), members=None
    )
    with pytest.raises(ValueError, match="members"):
        exp_selection(results, FACET, "raw")


def test_matrix_items_draw_a_zero_rate_lambda_with_the_spread_in_the_cells():
    text, fig = matrix_items(synthetic({12: "done", 13: "done"}), **GLOBAL)
    assert isinstance(fig, Figure) and "2 members" in text and "standard error" in text
    assert "phi=tanh" in fig.get_suptitle() and "length_scale=0.1" in fig.get_suptitle()
    heat = next(ax for ax in fig.axes if ax.images)
    assert next(t.get_text() for t in heat.get_yticklabels()) == "0"
    assert any("±" in t.get_text() for t in heat.texts)  # mean +- sem


def test_matrix_values_are_the_facet_means_and_holes_are_nan():
    sel = exp_selection(synthetic({12: "done", 13: "done", 14: "done"}), FACET, "raw")
    matrix = mir_matrix(sel.records, sel.lambda_r_values, sel.lambda_w_values, sel.n_layers)
    assert np.isnan(matrix[0, 1, 1]) and np.isfinite(matrix[0]).sum() == 3


def test_ratio_items_leave_out_a_zero_rate_lambda_and_say_how_many():
    results = synthetic({i: "done" for i in range(12, 16)})
    text, fig = ratio_items(results, **GLOBAL)
    assert isinstance(fig, Figure)
    assert "2 of 4 networks have lambda_r = 0" in text and "no finite ratio" in text
    assert "phi=tanh" in fig.get_suptitle()
    # the other two cells, one dot per member plus the mean of each
    ax = fig.axes[0]
    assert sum(len(c.get_offsets()) for c in ax.collections) >= 2 * N_MEMBERS


def test_ratio_items_with_only_zero_rate_lambda_give_a_message():
    items = ratio_items(synthetic({12: "done", 14: "done"}), **GLOBAL)
    assert len(items) == 1 and "lambda_r = 0" in items[0]


def test_global_items_name_the_facet_when_no_setting_has_data():
    for build in (matrix_items, ratio_items):
        (text,) = build(synthetic({}), **GLOBAL)
        assert "no MIR" in text and "phi=tanh" in text


def test_member_items_head_the_setting_with_the_member_and_the_ensemble_summary():
    result = dataclasses.replace(synthetic({12: "done"})[12], member=1)
    (text,) = member_items(result, kind="raw")
    assert "member 1 of 2" in text
    assert "mean 0.383" in text and "sem 0.0078" in text  # 12/32 + 1/128, 1/128


def test_member_items_of_a_missing_setting_are_empty():
    assert member_items(synthetic({})[0], kind="raw") == []


# ------------------------------------------------------------------ real tiny ensemble
@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    """Settings 12 (tanh, 0.1, w0, r0) and 13 trained; the other 14 never run."""
    root = tmp_path_factory.mktemp("modpt")
    exp = tiny_ensemble_exp()
    save_exp(exp, root)
    for index in (12, 13):
        run_setting(exp, index, root, **QUIET)
    return root


def test_the_modularity_report_loader_still_refuses_an_ensemble(root):
    with pytest.raises(ValueError, match="axes"):
        load_results(root)
    # with the axes it needs present, it still refuses the ensemble rather than showing a member
    with pytest.raises(ValueError, match="ensemble of B=2"):
        load_results(root, required_axes=[LAMBDA_R_AXIS])


def test_a_member_is_loaded_from_an_ensemble_with_the_whole_history_beside_it(root):
    first, second = (load_exp_results(root, member=m)[12] for m in (0, 1))
    assert first.status == "done" and first.members is not None
    assert np.shape(first.members["monitor_mir"])[1:] == (N_MEMBERS, 1)
    assert np.shape(first.history["monitor_mir"])[1:] == (1,)  # one member's
    np.testing.assert_allclose(second.history["loss"], np.asarray(first.members["loss"])[:, 1])
    np.testing.assert_allclose(first.history["loss"], np.asarray(first.members["loss"])[:, 0])
    assert first.history["loss"] != second.history["loss"]


def test_a_member_out_of_range_fails_loudly(root):
    with pytest.raises(IndexError):
        load_exp_results(root, member=N_MEMBERS)


def test_global_figures_and_the_member_section_run_on_the_real_ensemble(root):
    results = load_exp_results(root, member=1)
    assert sum(r.status == "done" for r in results) == 2
    matrix_text, matrix_fig = matrix_items(results, **GLOBAL)
    assert "2 of 4 networks" in matrix_text and isinstance(matrix_fig, Figure)
    assert isinstance(ratio_items(results, **GLOBAL)[-1], str | Figure)
    choice = choose_setting(results, FACET, 0.0, 1e-6)
    assert choice.result.setting.index == 12
    (head,) = member_items(choice.result, kind="corrected")
    assert "member 1 of 2" in head


def test_tuning_a_result_of_an_ensemble_with_no_member_fails_loudly(root):
    choice = choose_setting(load_exp_results(root, member=0), FACET, 0.0, 1e-6)
    memberless = dataclasses.replace(choice, result=dataclasses.replace(choice.result, member=None))
    with pytest.raises(ValueError, match="ensemble of B=2"):
        tuning_items(root, memberless, 0, 3, "mir_descending", 0, "corrected")


def test_tuning_of_two_members_differs_and_names_the_member(root):
    choices = [
        choose_setting(load_exp_results(root, member=m), FACET, 0.0, 1e-6) for m in range(N_MEMBERS)
    ]
    texts = [tuning_items(root, c, 0, 3, "mir_descending", 0, "corrected")[0] for c in choices]
    assert "member 0" in texts[0] and "member 1" in texts[1]
    assert texts[0] != texts[1]  # the members are different networks


def test_every_reader_shows_the_member_its_result_was_loaded_for(root):
    """The heading, the tuning figure and its net all follow `result.member`: there is no second
    member to change by mistake after the results are loaded."""
    result = choose_setting(load_exp_results(root, member=1), FACET, 0.0, 1e-6).result
    assert result.member == 1
    (head,) = member_items(result, kind="raw")
    assert "member 1 of 2" in head
    first = load_exp_results(root, member=0)[12]
    assert np.shape(first.members["loss"]) == np.shape(result.members["loss"])
    np.testing.assert_allclose(result.history["loss"], np.asarray(result.members["loss"])[:, 1])


# ------------------------------------------------------------------ a pending extension
PENDING = {12: "done", 13: "done", 14: "pending"}


def test_a_pending_extension_is_blank_labelled_and_counted_in_its_own_category():
    sel = exp_selection(synthetic(PENDING), **GLOBAL)
    assert sel.pending == [(0.0, 1.0, 1, N_MEMBERS)]
    assert sel.unusable == [] and sel.n_members == N_MEMBERS  # one member does not disagree
    assert {(r.lambda_r, r.lambda_w) for r in sel.records} == {(0.0, 1e-6), (1e-6, 1e-6)}
    for build in (matrix_items, ratio_items):
        text, fig = build(synthetic(PENDING), **GLOBAL)
        assert "extension pending: 1 of 2 members" in text
        assert "stale" not in text and "unreadable" not in text
        assert "2 of 4 networks; 1 have none yet" in text  # 15 never ran; 14 is not "not run"
        assert isinstance(fig, Figure)


def test_tuning_a_pending_extension_refuses_with_a_clear_message():
    choice = choose_setting(synthetic(PENDING), FACET, 0.0, 1.0)
    assert choice.result.extension == (1, N_MEMBERS)
    with pytest.raises(ValueError, match="extension pending, 1 of 2 members"):
        tuning_items(Path("unused"), choice, 0, 3, "mir_descending", 0, "corrected")


# ------------------------------------------------------------------ labels and refusals
def test_the_scatter_title_says_what_dots_and_diamonds_are():
    _, fig = ratio_items(synthetic({13: "done", 14: "done"}), **GLOBAL)
    title = fig.get_suptitle()
    assert "dots = 2 members" in title and "diamonds" in title and "mean of" not in title


def test_a_small_standard_error_is_not_written_as_zero():
    assert draw.spread_label(0.00012) == "0.00012" and draw.spread_label(0.25) == "0.25"


def test_the_scatter_refuses_a_mean_with_a_non_positive_lambda_r():
    record = MirRecord(1e-3, 1e-3, 0, 0.5)
    with pytest.raises(ValueError, match="positive"):
        draw.plot_mir_vs_ratio([record], means=[MirRecord(0.0, 1e-3, 0, 0.5)])
