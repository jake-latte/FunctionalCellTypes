"""The parts of `fct.large_data_view` the large-data notebook added: the data spectra of a
setting, predictions of one sample against the teacher, the autocorrelation function in each
mixing row, the mixing measures of a setting in one call, and the Phi scaling over a chosen
subset of settings. Values are checked against direct calls of the library they assemble."""

import shutil

import numpy as np
import pytest
import torch

from fct import large_data as ld
from fct import large_data_view as lv
from fct import mixing
from fct.exp import ExpError
from fct.samples import sample_epochs
from fct.train import load_samples, sample_net


@pytest.fixture(scope="module")
def three(large_data_three_widths_root, tmp_path_factory):
    """A private copy of the three-width run, which the readers cache into."""
    copy = tmp_path_factory.mktemp("three_copy") / "ld"
    shutil.copytree(large_data_three_widths_root, copy)
    return copy


# --------------------------------------------------------------------------- spectra


def test_setting_spectra_are_the_data_spectra_of_the_training_set(three):
    got = lv.setting_spectra(three, 1)
    data = lv.setting_data(three, 1)
    expected = ld.data_spectra(data.train.x, data.train.y)
    np.testing.assert_array_equal(got.sv_x, expected.sv_x)
    np.testing.assert_array_equal(got.sv_y, expected.sv_y)
    np.testing.assert_array_equal(got.commutator_eigs, expected.commutator_eigs)
    assert got.commutator_size == expected.commutator_size


# --------------------------------------------------------------------------- predictions


def test_predictions_are_the_ensemble_output_of_that_sample_on_the_test_and_train_inputs(three):
    s = 7
    got = lv.sample_predictions(three, 2, s, n_test=16)
    setting = lv.large_data_settings(three)[2]
    data = lv.setting_data(three, 2, 16)
    sample = load_samples(setting.directory, setting.cfg)[s]
    net = sample_net(setting.cfg, sample, dtype=lv.ANALYSIS_DTYPE)
    with torch.no_grad():
        want_test, want_train = net(data.test.x)[1].numpy(), net(data.train.x)[1].numpy()
    assert got.epoch == sample_epochs(setting.cfg.train)[s]
    np.testing.assert_allclose(got.f_test, want_test, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(got.f_train, want_train, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(got.y_test, data.test.y.numpy())
    np.testing.assert_array_equal(got.y_train, data.train.y.numpy())
    assert got.f_test.shape == (setting.cfg.net.B, 16, data.test.y.shape[1])


def test_a_negative_sample_index_counts_from_the_last(three):
    last = lv.sample_predictions(three, 0, -1, n_test=8)
    assert last.epoch == sample_epochs(lv.large_data_settings(three)[0].cfg.train)[-1]


def test_a_sample_index_out_of_range_is_refused(three):
    with pytest.raises(IndexError, match="51"):
        lv.sample_predictions(three, 0, 51)


def test_predictions_of_an_unfinished_setting_are_refused(three, tmp_path):
    copy = tmp_path / "ld"
    shutil.copytree(three, copy)
    (lv.large_data_settings(copy)[0].directory / "train" / "final.pt").unlink()
    with pytest.raises(lv.UnfinishedSettingError):
        lv.sample_predictions(copy, 0, 0)


def test_the_zero_predictor_mse_is_the_mean_square_of_the_targets(three):
    got = lv.zero_predictor_mse(three, 1, n_test=16)
    data = lv.setting_data(three, 1, 16)
    assert got.train == pytest.approx(float(data.train.y.square().mean()), rel=1e-12)
    assert got.test == pytest.approx(float(data.test.y.square().mean()), rel=1e-12)
    # a network that predicts 0 has exactly this error
    assert got.train > 0 and got.test > 0


# --------------------------------------------------------------------------- mixing


def _chains(B=5, S=80, rho=0.8, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((B, S))
    x[:, 0] = rng.standard_normal(B)
    for s in range(1, S):
        x[:, s] = rho * x[:, s - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(B)
    return lv.SampleObservables(np.arange(S), {"a": x}, {"a": rng.standard_normal(B)})


def test_a_mixing_row_carries_the_autocorrelation_function_of_every_chain():
    obs = _chains()
    (row,) = lv.mixing_summary(obs)
    np.testing.assert_array_equal(row.acf, mixing.autocorrelation(obs.observables["a"]))
    assert row.acf.shape == (5, 80) and np.all(row.acf[:, 0] == 1.0)


def test_the_autocorrelation_is_undefined_with_the_tau_it_belongs_to():
    (row,) = lv.mixing_summary(_chains(S=3))
    assert row.acf is None and "tau_int" in row.undefined


def test_a_setting_mixing_is_the_summary_and_the_energy_tests_of_its_observables(three):
    got = lv.setting_mixing(three, 2, seed=5, n_permutations=49)
    obs = lv.sample_observables(three, 2)
    assert [r.name for r in got.rows] == [r.name for r in lv.mixing_summary(obs)]
    want = lv.energy_pvalues(obs, np.random.default_rng(5), n_permutations=49)
    assert got.energy.undefined == want.undefined
    if want.pvalues is not None:
        np.testing.assert_array_equal(got.energy.pvalues, want.pvalues)
    np.testing.assert_array_equal(got.obs.epochs, obs.epochs)


# --------------------------------------------------------------------------- Phi over a subset


def test_phi_by_setting_over_a_subset_reads_only_those_settings(three):
    widths, summaries = lv.phi_by_setting(three, indices=[0, 2])
    assert widths.tolist() == [8, 16] and len(summaries) == 2
    np.testing.assert_array_equal(
        summaries[1]["fro_over_P"], lv.setting_phi_summaries(three, 2)["fro_over_P"]
    )


def test_phi_by_setting_refuses_an_index_out_of_range(three):
    with pytest.raises(ExpError, match="out of range"):
        lv.phi_by_setting(three, indices=[5])


def test_phi_scaling_over_a_subset_needs_three_widths_and_says_so(three):
    with pytest.raises(ValueError, match=">= 3 points"):
        lv.phi_scaling(three, indices=[0, 1])
    assert lv.phi_scaling(three).N.tolist() == [8, 12, 16]


# --------------------------------------------------------------------------- the settings


def test_relaxation_time_and_window_follow_the_preset_description():
    """The slowest prior mode relaxes in beta / (N lr weight_lambda) = 10 / 0.0064 = 1562.5
    epochs at N = 64 (the preset's description rounds it to 1600), so the 10000 epochs from the
    first sample to the last are 6.4 relaxation times."""
    from fct.exp import expand, preset, setting_config

    exp = preset("large_data")
    cfg = setting_config(exp, expand(exp)[0])
    assert cfg.net.N == 64
    assert lv.relaxation_epochs(cfg) == pytest.approx(1562.5)
    assert lv.sampling_window_relaxations(cfg) == pytest.approx(6.4)


def test_done_settings_lists_the_done_ones_and_refuses_when_none_is_done(three, tmp_path):
    assert [s.index for s in lv.done_settings(three)] == [0, 1, 2]
    copy = tmp_path / "ld"
    shutil.copytree(three, copy)
    for s in lv.large_data_settings(copy):
        (s.directory / "train" / "final.pt").unlink()
    with pytest.raises(lv.UnfinishedSettingError, match="no setting is done.*statuses"):
        lv.done_settings(copy)
