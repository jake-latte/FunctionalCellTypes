"""The large-data notebook's figures and tables (`fct.large_data_plots`), on synthetic inputs of
known properties: what is drawn is read back from the axes (data of the lines, texts, titles), so
a figure that draws the wrong thing, or hides an undefined measure, fails here."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fct import large_data as ld
from fct import large_data_plots as lp
from fct import large_data_view as lv
from fct.mixing import ShortChainWarning


def _obs(B=6, S=100, rho=0.7, shift=0.0, seed=0, names=("a", "b")) -> lv.SampleObservables:
    """AR(1) chains of the observables `names`, chain b shifted by shift * b."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((B, S, len(names)))
    theta[:, 0] = rng.standard_normal((B, len(names)))
    for s in range(1, S):
        theta[:, s] = rho * theta[:, s - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(
            (B, len(names))
        )
    theta += shift * np.arange(B)[:, None, None]
    return lv.SampleObservables(
        np.arange(S) * 10,
        {n: theta[..., j] for j, n in enumerate(names)},
        {n: rng.standard_normal(B) for n in names},
    )


def _rows(obs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShortChainWarning)
        return lv.mixing_summary(obs)


def _texts(ax):
    return [t.get_text() for t in ax.texts]


# --------------------------------------------------------------------------- helpers


def test_spread_dims_are_evenly_spaced_and_never_exceed_the_outputs():
    assert lp.spread_dims(64, 4) == [0, 21, 42, 63]
    assert lp.spread_dims(3, 8) == [0, 1, 2]
    with pytest.raises(ValueError):
        lp.spread_dims(0, 2)


def test_a_panel_function_draws_into_the_given_axes_and_makes_no_figure():
    fig, ax = plt.subplots()
    returned = lp.plot_loss_curves(
        lv.LossCurves(np.arange(5), np.ones((2, 5)), np.array([1, 3])), ax=ax
    )
    assert returned is fig and plt.get_fignums() == [fig.number]


# --------------------------------------------------------------------------- (a) spectra


def test_spectra_panels_draw_the_values_and_say_how_many_zeros_are_not_shown():
    spectra = ld.DataSpectra(
        sv_x=np.array([3.0, 2.0, 1.0, 0.0]),
        sv_y=np.array([2.0, 1.0, 0.5, 0.25]),
        commutator_eigs=np.array([0.5, 0.2, 0.0, 0.0]),
        commutator_size=0.123,
    )
    fig = lp.plot_data_spectra(spectra)
    left, right = fig.axes
    x_line, y_line = left.lines
    np.testing.assert_array_equal(x_line.get_ydata(), [3.0, 2.0, 1.0])
    np.testing.assert_array_equal(y_line.get_ydata(), [2.0, 1.0, 0.5, 0.25])
    assert "X (1 zero not drawn)" in [t.get_text() for t in left.get_legend().get_texts()]
    np.testing.assert_array_equal(right.lines[0].get_ydata(), [0.5, 0.2])
    assert "0.123" in _texts(right)[0] and "2 zero not drawn" in _texts(right)[0]
    assert left.get_xscale() == left.get_yscale() == right.get_yscale() == "log"


# --------------------------------------------------------------------------- (b), (c)


def test_loss_curves_draw_the_mean_the_range_and_the_sample_window():
    loss = np.array([[4.0, 2.0, 1.0], [6.0, 3.0, 1.5]])
    curves = lv.LossCurves(np.array([0, 10, 20]), loss, np.array([10, 20]))
    ax = lp.plot_loss_curves(curves).axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), loss.mean(axis=0))
    band = ax.collections[0].get_paths()[0].vertices[:, 1]
    assert band.min() == 1.0 and band.max() == 6.0
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("2 per chain, epochs 10 to 20" in t for t in labels)
    assert ax.get_yscale() == "log"
    window = ax.patches[0]
    assert (window.get_x(), window.get_x() + window.get_width()) == (10, 20)


def test_sample_errors_draw_every_chain_and_both_means_against_the_sample_epochs():
    rng = np.random.default_rng(1)
    obs = lv.SampleObservables(
        np.array([5, 6, 7]),
        {"mse": rng.random((4, 3)) + 0.1, "test_mse": rng.random((4, 3)) + 0.2},
        {},
    )
    ax = lp.plot_sample_errors(obs).axes[0]
    assert len(ax.lines) == 2 * (4 + 1)
    means = [ln.get_ydata() for ln in ax.lines if ln.get_linewidth() == 2]
    np.testing.assert_allclose(means[0], obs.observables["mse"].mean(axis=0))
    np.testing.assert_allclose(means[1], obs.observables["test_mse"].mean(axis=0))
    assert list(ax.lines[0].get_xdata()) == [5, 6, 7] and ax.get_yscale() == "log"


def test_the_error_plot_marks_the_zero_and_training_mean_predictors_when_given_them():
    obs = lv.SampleObservables(
        np.array([5, 6]), {"mse": np.full((3, 2), 0.1), "test_mse": np.full((3, 2), 0.2)}, {}
    )
    baseline = lv.Baseline(zero_train=0.5, zero_test=0.6, mean_train=0.3, mean_test=0.4)
    ax = lp.plot_sample_errors(obs, baseline).axes[0]
    levels = {
        ln.get_label(): ln.get_ydata()[0] for ln in ax.lines if ln.get_linestyle() in ("--", ":")
    }
    assert levels == {
        "predicting 0 (train)": 0.5,
        "predicting 0 (held-out)": 0.6,
        "predicting the training mean (train)": 0.3,
        "predicting the training mean (held-out)": 0.4,
    }
    plain = lp.plot_sample_errors(obs).axes[0]
    assert not [ln for ln in plain.lines if ln.get_linestyle() in ("--", ":")]


def test_predictions_have_a_train_row_and_a_held_out_row_with_the_identity_line():
    rng = np.random.default_rng(2)
    y_train, y_test = rng.standard_normal((12, 5)), rng.standard_normal((7, 5))
    pred = lv.Predictions(
        epoch=300,
        f_train=y_train + 0.1 * rng.standard_normal((3, 12, 5)),
        y_train=y_train,
        f_test=y_test + 0.1 * rng.standard_normal((3, 7, 5)),
        y_test=y_test,
    )
    fig = lp.plot_predictions(pred, [0, 4])
    assert len(fig.axes) == 4
    top_left, _, bottom_left, _ = fig.axes
    assert top_left.get_ylabel() == "predicted (train)"
    assert bottom_left.get_ylabel() == "predicted (held-out)"
    assert [c.get_offsets().shape[0] for c in bottom_left.collections] == [7, 7, 7]
    np.testing.assert_array_equal(
        bottom_left.lines[0].get_xdata(), bottom_left.lines[0].get_ydata()
    )
    assert "epoch 300" in fig._suptitle.get_text()


# --------------------------------------------------------------------------- (d) mixing


def test_autocorrelation_panels_show_every_chain_the_mean_and_tau():
    rows = _rows(_obs())
    fig = lp.plot_autocorrelation(rows, n_cols=2)
    first = fig.axes[0]
    assert len(first.lines) == 6 + 1 + 1  # chains, their mean, the zero line
    assert f"mean tau_int = {rows[0].tau_int.mean():.3g}\n(Stan estimator)" in _texts(first)
    # default range: half the samples
    assert first.lines[0].get_xdata().max() == 50


def test_an_undefined_autocorrelation_says_why_in_its_panel():
    rows = _rows(_obs(S=3))
    fig = lp.plot_autocorrelation(rows, n_cols=2)
    assert "undefined" in _texts(fig.axes[0])[0]
    assert "S >= 5" in " ".join(_texts(fig.axes[0])[0].split())


def test_a_short_chain_row_is_marked_in_the_title_and_the_ess_ticks():
    obs = _obs(S=100, rho=0.95)  # S / tau well below 20
    rows = lv.mixing_summary(obs)
    assert all(r.warnings for r in rows)
    ac = lp.plot_autocorrelation(rows, n_cols=2)
    assert ac.axes[0].get_title() == "a (short chain)"
    ess = lp.plot_ess(rows, 100, 6)
    assert {t.get_color() for t in ess.axes[0].get_xticklabels()} == {lp.WARN_COLOUR}


def test_ess_marks_every_chain_the_multichain_ess_and_the_draw_count():
    rows = _rows(_obs(rho=0.3))
    ax = lp.plot_ess(rows, 100, 6).axes[0]
    chain_points = [ln for ln in ax.lines if ln.get_marker() == "o" and len(ln.get_xdata()) == 6]
    np.testing.assert_array_equal(chain_points[0].get_ydata(), rows[0].ess)
    diamonds = [ln.get_ydata()[0] for ln in ax.lines if ln.get_marker() == "D"]
    # the multi-chain ESS is a total over B chains: drawn per chain
    assert diamonds == pytest.approx([r.multichain_ess / 6 for r in rows])
    assert ax.get_yscale() == "log" and "per chain" in ax.get_ylabel()


def test_a_multichain_ess_that_is_undefined_alone_is_marked_not_dropped():
    import dataclasses

    rows = _rows(_obs(rho=0.3))
    rows[0] = dataclasses.replace(rows[0], multichain_ess=None)
    ax = lp.plot_ess(rows, 100, 6).axes[0]
    crosses = [ln for ln in ax.lines if ln.get_marker() == "x"]
    assert [ln.get_xdata()[0] for ln in crosses] == [0]
    assert len([ln for ln in ax.lines if ln.get_marker() == "D"]) == len(rows) - 1


def test_undefined_ess_is_labelled_not_dropped():
    ax = lp.plot_ess(_rows(_obs(S=3)), 3, 6).axes[0]
    assert _texts(ax).count("undefined") == 2


def test_the_mixing_table_gives_each_value_the_criterion_and_every_warning():
    rows = lv.mixing_summary(_obs(shift=2.0, rho=0.9))
    table = lp.mixing_table(rows)
    assert f"{rows[0].rhat.rhat:.4f}" in table
    assert "| a |" in table and "**no**" in table  # chains that disagree fail R-hat < 1.01
    assert "short-chain warning:" in table
    assert "R-hat is below 1.01 for 0 of 2 observables" in table


def test_the_mixing_table_of_an_undefined_row_says_undefined_and_why():
    table = lp.mixing_table(_rows(_obs(S=3)))
    assert table.count("undefined") > 8
    assert "`a`, rhat undefined:" in table and "S >= 4" in table
    assert "0 of 0 observables with a defined R-hat (2 undefined)" in table


def test_the_qq_plot_draws_the_sorted_pvalues_against_uniform_quantiles():
    energy = lv.energy_pvalues(_obs(rho=0.0), np.random.default_rng(0), 99, thin=1)
    ax = lp.plot_qq(energy).axes[0]
    np.testing.assert_array_equal(ax.lines[1].get_xdata(), energy.qq_uniform)
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), energy.qq_observed)
    assert "15 chain pairs" in _texts(ax)[0] and "not independent" in _texts(ax)[0]


def test_an_undefined_energy_test_shows_its_reason_instead_of_a_plot():
    energy = lv.energy_pvalues(_obs(rho=0.97, S=40), np.random.default_rng(0), 49)
    assert energy.undefined is not None
    ax = lp.plot_qq(energy).axes[0]
    shown = " ".join(_texts(ax)[0].split())
    assert shown == "undefined: " + energy.undefined and not ax.lines


def test_cross_chain_draws_every_pair_and_the_mean_with_two_se():
    rows = _rows(_obs(rho=0.3))
    ax = lp.plot_cross_chain(rows).axes[0]
    dots = [ln for ln in ax.lines if ln.get_marker() == "."]
    assert dots[0].get_ydata().size == 15
    np.testing.assert_array_equal(np.sort(dots[0].get_ydata()), np.sort(rows[0].cross_chain.pairs))
    bar = ax.containers[0]
    assert bar.lines[2][0].get_segments()[0][1][1] == pytest.approx(
        rows[0].cross_chain.mean + 2 * rows[0].cross_chain.se
    )


def test_initial_forgetting_draws_r_with_its_band_and_names_the_undefined():
    obs = _obs(rho=0.3)
    rows = _rows(obs)
    ax = lp.plot_initial_forgetting(rows, obs.epochs, 6).axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), rows[0].initial.r)
    undefined = lp.plot_initial_forgetting(_rows(_obs(B=2)), obs.epochs, 2).axes[0]
    assert [t.get_text() for t in undefined.get_legend().get_texts()][1:] == [
        "a (undefined)",
        "b (undefined)",
    ]


def test_initial_forgetting_draws_the_two_over_root_b_minus_one_reference_about_zero():
    obs = _obs(B=6, rho=0.3)
    ax = lp.plot_initial_forgetting(_rows(obs), obs.epochs, 6).axes[0]
    (band,) = ax.patches
    lo, hi = band.get_y(), band.get_y() + band.get_height()
    assert (lo, hi) == pytest.approx((-2 / np.sqrt(5), 2 / np.sqrt(5)))


def test_twelve_observables_get_twelve_distinct_colours():
    names = tuple(f"o{j}" for j in range(12))
    obs = _obs(B=6, rho=0.3, names=names)
    ax = lp.plot_initial_forgetting(_rows(obs), obs.epochs, 6).axes[0]
    colours = {tuple(ln.get_color()) for ln in ax.lines if len(ln.get_xdata()) > 2}
    assert len(colours) == 12


# --------------------------------------------------------------------------- (e) Phi against N


def _scaling(slope: float, B=8, seed=0, rel_noise=0.02) -> ld.PhiScaling:
    """Phi summaries at five widths whose statistics scale exactly as N^slope times a
    chain-to-chain factor, so the true slope is known."""
    rng = np.random.default_rng(seed)
    widths = np.array([64, 128, 256, 512, 1024.0])
    names = (*ld.POSITIVE_STATISTICS, *ld.SIGNED_STATISTICS)
    summaries = [
        {n: 2.0 * N**slope * (1 + rel_noise * rng.standard_normal((B, 11))) for n in names}
        for N in widths
    ]
    return ld.phi_scaling_from_summaries(widths, summaries)


def _slope_of(line) -> float:
    x, y = np.log(line.get_xdata()), np.log(line.get_ydata())
    return float(np.polyfit(x, y, 1)[0])


def test_phi_panels_have_log_axes_error_bars_and_the_three_reference_slopes():
    scaling = _scaling(0.0)
    fig = lp.plot_phi_scaling(scaling)
    panels = fig.axes
    assert len(panels) == 6
    for ax, name in zip(panels, ld.POSITIVE_STATISTICS):
        assert ax.get_xscale() == ax.get_yscale() == "log"
        lines = {ln.get_label(): ln for ln in ax.lines if ln.get_label().startswith("slope")}
        assert [_slope_of(lines[k]) for k in ("slope 0 (O(1))", "slope +1/2", "slope -1/2")] == (
            pytest.approx([0.0, 0.5, -0.5])
        )
        np.testing.assert_array_equal(ax.containers[0].lines[0].get_ydata(), scaling.values[name])
        lo, hi = scaling.slope_intervals[name]
        assert f"[{lo:+.2f}, {hi:+.2f}]" in ax.get_title()
    signed = panels[5]
    assert signed.get_yscale() == "linear" and signed.get_xscale() == "log"


def test_the_error_bars_are_the_chain_standard_errors():
    scaling = _scaling(0.0)
    ax = lp.plot_phi_scaling(scaling).axes[0]
    segments = ax.containers[0].lines[2][0].get_segments()
    half = [(s[1][1] - s[0][1]) / 2 for s in segments]
    np.testing.assert_allclose(half, scaling.ses["diag_mean"], rtol=1e-9)


@pytest.mark.parametrize("truth", [0.0, 0.5, -0.5])
def test_the_slope_table_contains_the_true_slope_and_excludes_the_others(truth):
    table = lp.slope_table(_scaling(truth))
    row = next(r for r in table.splitlines() if r.startswith("| diag_mean"))
    contains = [c.strip() for c in row.split("|")[5:8]]
    expected = ["yes" if b == truth else "no" for b in lp.SLOPES_SHOWN]
    assert contains == expected
    assert "Student t quantile 3.18 (3 degrees of freedom)" in table


# --------------------------------------------------------------------------- the settings


def test_the_settings_table_lists_sizes_ratios_status_and_the_window_in_relaxation_times(
    large_data_three_widths_root,
):
    settings = lv.large_data_settings(large_data_three_widths_root)
    table = lp.settings_table(settings)
    rows = [r for r in table.splitlines() if r.startswith(("| 0 |", "| 2 |"))]
    assert len(rows) == 2
    first = [c.strip() for c in rows[0].split("|")[1:-1]]
    assert first[:6] == ["0", "8", "16", "8", "2", "2"] and first[-1] == "done"
    window = lv.sampling_window_relaxations(settings[0].cfg)
    assert f"{window:.3g}" in rows[0]


def test_the_setting_title_names_the_width_and_the_sizes(large_data_three_widths_root):
    setting = lv.large_data_settings(large_data_three_widths_root)[1]
    assert lp.setting_title(setting) == "N = 12  (P = 24, D = 12, P/N = 2, P/D = 2)"
