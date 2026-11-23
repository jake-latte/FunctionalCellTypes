"""fct.linear_variants_plots: every panel draws into the axes it is given (or makes its own
figure), and every table has one row per setting, on analyses of the tiny finite run."""

import shutil

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fct import linear_variants_plots as vp
from fct import linear_variants_view as vv


@pytest.fixture(scope="module")
def analyses(linear_variants_finite_tiny_root, tmp_path_factory):
    root = tmp_path_factory.mktemp("lv_plots") / "lv"
    shutil.copytree(linear_variants_finite_tiny_root, root)
    return [vv.analyse(s, n_held_out=256) for s in vv.variant_settings(root)[:2]]


def _rows(table: str) -> int:
    return len([line for line in table.splitlines() if line.startswith("|")]) - 2


def test_every_table_has_a_row_per_setting(analyses):
    for table in (vp.error_table, vp.modes_table, vp.commutator_table, vp.agreement_table,
                  vp.ansatz_table):  # fmt: skip
        assert _rows(table(analyses)) == len(analyses), table.__name__
    assert _rows(vp.tuning_table(analyses).split("\n\n", 1)[1]) == len(analyses)
    assert _rows(vp.settings_table([a.setting for a in analyses])) == len(analyses)


def test_every_panel_draws_into_the_given_axes(analyses):
    a = analyses[-1]
    data = vv.setting_data(a.setting, 256)
    fig, axes = plt.subplots(1, 4)
    assert vp.plot_sample_errors(a, axes[0]) is fig
    assert vp.plot_alignment(a, axes[1]) is fig
    assert vp.plot_mi_profile(a.tuning[0], axes[2]) is fig
    assert vp.plot_ansatz(analyses, axes[3]) is fig
    rates = vv.rates_on(a.reduction.frame, a.reduction.F_last[0], data.test.x)
    Z = vv.latents(data.test)
    fig, axes = plt.subplots(1, 2)
    assert vp.plot_tuning_examples(rates, Z, [0, 1], axes=axes) is fig
    assert vp.plot_overlaps(*vv.overlaps(rates, Z), axes=axes) is fig
    assert vp.plot_agreement(analyses, axes=axes) is fig
    kernels = vv.setting_kernels(a.reduction, data, vv.lift(a.reduction.frame, a.meanfield.general))
    order = vp.point_order(vv.latents(data.train), 10)
    assert sorted(order.tolist()) == sorted(set(order.tolist())) and len(order) == 10
    fig, axes = plt.subplots(1, 4)
    assert vp.plot_kernels(kernels, order, axes) is fig
    spectra = vp.kernel_spectra(kernels, 4)
    assert list(spectra) == list(vp.KERNEL_NAMES) and all(len(w) == 4 for w in spectra.values())
    assert vp.plot_kernel_spectra(spectra, axes[0]) is fig
    loadings = {"XXᵀ": np.eye(3), "Φ": np.eye(3)}
    gaps = {"XXᵀ": np.array([0.1, 0.2]), "Φ": np.array([0.1, 0.2])}
    fig, axes = plt.subplots(1, 2)
    assert vp.plot_loadings(loadings, gaps, axes) is fig


def test_a_panel_makes_its_own_figure_without_axes(analyses):
    assert vp.plot_agreement(analyses).axes
    assert vp.plot_ansatz(analyses).axes
    sub = vp.subsample(vv.example_predictions(analyses[0].reduction,
                                              vv.setting_data(analyses[0].setting, 256)), 20)  # fmt: skip
    assert sub.f_test.shape[1] == sub.y_test.shape[0] == 20
