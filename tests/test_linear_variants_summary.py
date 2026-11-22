"""The derived numbers of `scripts/linear_variants_summary.py`, on synthetic summary rows and
synthetic per-chain traces with known answers."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import linear_variants_summary as lvs

TASKS = ("(i)", "(ii)", "(iii)")


def _row(**values) -> dict:
    """A summary row with every column `report_numbers` and the tables read: the given ones
    set, the sweep counts 10, `solved` True and every other number 1."""
    distances = ("phi", "outputs", "samples_vs_ansatz_xx")
    names = [
        "single_test_mse", "post_test_mse", "post_test_mse_se", "train_mean_predictor_test_mse",
        "zero_predictor_test_mse", "margin_se", "phi_of_learned", "trace", "trace_se",
        "trace_mf", "trace_prior", "trace_z", "mir_corrected", "mir_corrected_se",
        "mir_corrected_prior", "mir_corrected_prior_se", "alignment", "alignment_prior",
        "mi_contrast", "mi_contrast_prior", "commutator", "ansatz_xx", "ansatz_yy",
        "ansatz_xx_of_learned",
        *(f"{d}{s}" for d in distances for s in ("", "_raw", "_noise", "_lo", "_hi", "_z")),
    ]  # fmt: skip
    sweeps = dict.fromkeys(("mf_sweeps", "ansatz_xx_sweeps", "ansatz_yy_sweeps"), 10)
    base = {"regime": "finite", "task": "(ii)", "N": 128, "solved": True, **sweeps}
    return {**base, **dict.fromkeys(names, 1.0), **values}


def _regime(name: str, widths: tuple[int, int], **per_task) -> list[dict]:
    """Rows of every task at both widths; `per_task[column]` maps a (task, N) to a value."""
    return [
        _row(regime=name, task=t, N=n, **{k: v[(t, n)] for k, v in per_task.items()})
        for t in TASKS
        for n in widths
    ]


# --------------------------------------------------------------------------- report_numbers


def test_report_numbers_gives_the_range_and_the_count_of_the_finite_trace_z():
    z = {(t, n): v for (t, n), v in zip(
        [(t, n) for t in TASKS for n in (128, 256)], [-1.5, -0.2, 0.3, -0.7, -1.1, 2.0],
        strict=True)}  # fmt: skip
    finite = _regime("finite", (128, 256), trace_z=z)
    extensive = _regime("extensive", (64, 128))
    numbers = lvs.report_numbers(finite, extensive)
    assert numbers["trace z finite"] == "-1.50 to +2.00"
    assert numbers["|trace z| finite"] == "0.20 to 2.00"
    assert numbers["trace z < 0 finite"] == "4 of 6"
    assert numbers["solved"] == "12 of 12"


def test_report_numbers_has_no_combination_that_assumes_settings_are_independent():
    numbers = lvs.report_numbers(_regime("finite", (128, 256)), _regime("extensive", (64, 128)))
    assert not [k for k in numbers if "stouffer" in k.lower()]


def test_a_range_refuses_a_missing_value():
    with pytest.raises(ValueError, match="NaN"):
        lvs._span([0.1, math.nan], ".2f")


# --------------------------------------------------------------------------- per-chain traces


def _standardised(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / x.std(ddof=1)


def test_the_chainwise_test_averages_each_chains_offset_over_n_then_tests_over_chains():
    """Per-chain offsets with mean 0.01 and sample SD 0.01 sqrt(8) have t = 1 exactly over
    B = 8 chains, however they are split between the widths."""
    B = 8
    e = _standardised(np.random.default_rng(0).normal(size=B))
    offset = 0.01 + 0.01 * math.sqrt(B) * e
    split = 0.003 * np.random.default_rng(1).normal(size=B)  # cancels in the average over N
    mf = {128: 0.44, 256: 0.45}
    traces = {128: mf[128] * (1 + offset + split), 256: mf[256] * (1 + offset - split)}
    result = lvs.chainwise_offset_test(traces, mf)
    assert result.mean_offset == pytest.approx(0.01)
    assert result.dof == B - 1
    assert result.t == pytest.approx(1.0)
    assert result.p == pytest.approx(2 * stats.t.sf(1.0, B - 1))
    assert result.p == pytest.approx(0.3506, abs=1e-4)


def test_the_chainwise_test_refuses_widths_without_a_mean_field_trace():
    with pytest.raises(ValueError, match="mean field"):
        lvs.chainwise_offset_test({128: np.ones(8)}, {256: 1.0})


def test_the_correlations_across_n_pair_every_two_widths_of_one_task():
    x = np.arange(8.0)
    traces = {"(i)": {64: x, 128: 2 * x + 1, 256: -x}}
    corr = lvs.correlations_across_n(traces)
    assert corr["(i)"] == pytest.approx({"64-128": 1.0, "64-256": -1.0, "128-256": -1.0})


def test_the_correlations_across_tasks_pair_every_two_tasks_at_one_n():
    x = np.arange(8.0)
    traces = {"(i)": {64: x}, "(ii)": {64: 3 * x}, "(iii)": {64: -x}}
    corr = lvs.correlations_across_tasks(traces)
    assert corr[64] == pytest.approx({"(i) (ii)": 1.0, "(i) (iii)": -1.0, "(ii) (iii)": -1.0})


# --------------------------------------------------------------------------- tables, ratios


def test_the_ratio_per_doubling_is_each_value_over_the_next_in_order_of_n():
    rows = [{"N": 256, "c": 1.0}, {"N": 64, "c": 8.0}, {"N": 128, "c": 2.0}]
    assert lvs.ratios_per_doubling(rows, "c") == [4.0, 2.0]


def test_the_ratio_per_doubling_refuses_widths_that_do_not_double():
    with pytest.raises(ValueError, match="double"):
        lvs.ratios_per_doubling([{"N": 64, "c": 1.0}, {"N": 192, "c": 1.0}], "c")


def test_the_report_tables_show_each_setting_with_its_interval_and_z():
    row = _row(phi=0.0113, phi_lo=0.0029, phi_hi=0.0157, phi_z=2.14, post_test_mse=0.25,
               zero_predictor_test_mse=1.0, mir_corrected=0.62, mir_corrected_prior=0.60,
               mir_corrected_se=0.003, mir_corrected_prior_se=0.004)  # fmt: skip
    text = lvs.report_tables([row])
    assert "| finite | (ii) | 128 |" in text
    assert "1.13% [0.29%, 1.57%], z +2.14" in text
    assert "| 25.0% |" in text  # unexplained: posterior mse over the zero predictor's
    assert "| +4.0 |" in text  # MIR gap 0.02 over its SE 0.005
