"""fct.large_data_view: a large-data experiment read into the arrays the notebook plots.

The values are checked against direct calls of the library functions they assemble, on the
`large_data_tiny` run trained once per session (`large_data_tiny_root`, three samples per chain).
Three samples are too few for most mixing measures, so the defined paths of `mixing_summary` and
`energy_pvalues` are tested on synthetic chains with known properties, and the undefined paths on
the tiny run. Nothing here writes into the session's root: tests that write copy it first."""

import gc
import math
import shutil
import warnings
import weakref

import numpy as np
import pytest
import torch

from fct import large_data as ld
from fct import large_data_view as lv
from fct import mixing
from fct.cache import StaleCacheError, cache_paths, read_field
from fct.cli import main
from fct.config import resolve_dtype
from fct.exp import ExpError, extend_experiment, load_exp, setting_config
from fct.model import member_seed
from fct.phase_view import TEST_SEED_OFFSET
from fct.samples import SampleSet
from fct.train import (
    load_samples,
    loss_coefficients,
    make_net_from_config,
    make_weight_penalty,
    sample_net,
    train_hash,
)

CPU = torch.device("cpu")
MIN_POINTS = lv.MIN_POINTS_PER_CHAIN
SPEC = lv.ObservableSpec()


@pytest.fixture
def root(large_data_tiny_root, tmp_path):
    """A private copy of the trained root, for tests that write a cache or damage a file."""
    copy = tmp_path / "ld"
    shutil.copytree(large_data_tiny_root, copy)
    return copy


def _setting(root, i):
    return lv.large_data_settings(root)[i]


def _inputs(root, i, spec=SPEC, weight_penalty=None):
    """ObservableInputs rebuilt from the data alone, as the test's own reference."""
    setting = _setting(root, i)
    data = lv.setting_data(root, i, spec.n_test)
    return ld.observable_inputs(
        data.train.x,
        data.train.y,
        data.test.x,
        loss_coefficients(setting.cfg.train),
        n_dirs=spec.n_dirs,
        n_eigs=spec.n_eigs,
        weight_penalty=weight_penalty,
    )


# --------------------------------------------------------------------------- settings


def test_settings_list_index_sizes_and_realised_ratios(large_data_tiny_root):
    settings = lv.large_data_settings(large_data_tiny_root)
    assert [s.index for s in settings] == [0, 1]
    assert [(s.N, s.P, s.D) for s in settings] == [(8, 16, 8), (16, 32, 16)]
    for s in settings:
        assert s.nu == s.P / s.N and s.alpha == s.P / s.D
        assert s.done and s.status == "done"
        assert s.directory.is_dir()


def test_realised_ratios_are_the_sizes_of_the_data_actually_drawn(large_data_tiny_root):
    for s in lv.large_data_settings(large_data_tiny_root):
        train = lv.setting_data(large_data_tiny_root, s.index).train
        assert train.x.shape == (s.P, s.D)
        assert s.nu == train.x.shape[0] / s.N
        assert s.alpha == train.x.shape[0] / train.x.shape[1]


def test_an_experiment_without_large_data_is_refused(tmp_path):
    assert main(["exp", "init", str(tmp_path / "plain"), "--preset", "tiny"]) == 0
    with pytest.raises(ExpError, match="large_data"):
        lv.large_data_settings(tmp_path / "plain")


def test_an_index_out_of_range_is_refused(large_data_tiny_root):
    with pytest.raises(ExpError, match="index 2"):
        lv.loss_curves(large_data_tiny_root, 2)


def test_setting_json_that_disagrees_with_the_config_is_refused(root):
    path = _setting(root, 0).directory / "setting.json"
    text = path.read_text().replace('"P_over_N": 2.0', '"P_over_N": 3.0')
    path.write_text(text)
    with pytest.raises(ExpError, match="P_over_N"):
        lv.large_data_settings(root)


# --------------------------------------------------------------------------- data


def test_the_test_set_is_new_data_of_the_training_teacher_with_noise_free_targets(
    large_data_tiny_root,
):
    data = lv.setting_data(large_data_tiny_root, 0, n_test=40)
    train, test = data.train, data.test
    assert test.x.shape == (40, train.x.shape[1]) and test.y.shape == (40, train.y.shape[1])
    assert data.test_seed != 0 and not torch.equal(test.x[:16], train.x)
    for key in ("W_X", "W_Y"):
        torch.testing.assert_close(test.extras[key], train.extras[key])
    z = torch.stack([test.factors[f"z{k}"] for k in range(2)], dim=1)
    # the teacher has no label noise: the targets are exactly the teacher's linear map
    torch.testing.assert_close(test.y, z @ test.extras["W_Y"].T)
    torch.testing.assert_close(test.x, z @ test.extras["W_X"].T)


# --------------------------------------------------------------------------- unfinished settings


def test_a_setting_without_weights_is_reported_not_done(tmp_path):
    root = tmp_path / "untrained"
    assert main(["exp", "init", str(root), "--preset", "large_data_tiny"]) == 0
    settings = lv.large_data_settings(root)
    assert [(s.status, s.done) for s in settings] == [("missing", False)] * 2
    for read in (lv.loss_curves, lv.sample_observables, lv.setting_phi_summaries):
        with pytest.raises(lv.UnfinishedSettingError, match=r"setting 0.*missing"):
            read(root, 0)


def test_samples_without_a_final_model_are_not_read_as_complete(root):
    """A run killed after drawing every sample but before final.pt: the sample files exist, the
    setting is still not done."""
    train_dir = cache_paths(_setting(root, 1).directory).train
    (train_dir / "final.pt").unlink()
    assert (train_dir / "samples").is_dir()
    assert not _setting(root, 1).done
    with pytest.raises(lv.UnfinishedSettingError, match=r"setting 1.*missing"):
        lv.sample_observables(root, 1)
    with pytest.raises(lv.UnfinishedSettingError, match=r"setting 1"):
        lv.phi_by_setting(root)
    lv.sample_observables(root, 0)  # the other setting is unaffected


# --------------------------------------------------------------------------- loss curves


def test_loss_curves_are_the_history_per_chain(large_data_tiny_root):
    setting = _setting(large_data_tiny_root, 0)
    history = read_field(cache_paths(setting.directory).train / "final.pt", "history")
    curves = lv.loss_curves(large_data_tiny_root, 0)
    assert curves.epochs.tolist() == history["epoch"]
    assert curves.loss.shape == (4, len(history["epoch"]))
    np.testing.assert_array_equal(curves.loss, np.array(history["loss"]).T)
    assert curves.sample_epochs.tolist() == [100, 200, 300]


# --------------------------------------------------------------------------- sample observables


@pytest.fixture(scope="module")
def tiny_obs(large_data_tiny_root, tmp_path_factory):
    """sample_observables of both settings of a private copy (it writes the cache)."""
    copy = tmp_path_factory.mktemp("obs") / "ld"
    shutil.copytree(large_data_tiny_root, copy)
    return copy, [lv.sample_observables(copy, i) for i in range(2)]


def test_shapes_have_chains_then_samples_then_the_observable(tiny_obs):
    _, (small, _) = tiny_obs
    assert (small.B, small.S) == (4, 3) and small.epochs.tolist() == [100, 200, 300]
    spec = lv.ObservableSpec()
    shapes = {name: v.shape for name, v in small.observables.items()}
    assert shapes["loss"] == shapes["mse"] == shapes["phi_trace"] == shapes["test_mse"] == (4, 3)
    assert shapes["phi_top_eigs"] == (4, 3, spec.n_eigs)
    assert shapes["phi_proj"] == (4, 3, spec.n_dirs)
    assert "f_test" not in shapes  # B x n_test x D_out per sample, and nothing reads it
    assert all(v.shape == (4,) + shapes[k][2:] for k, v in small.initial.items())
    assert set(small.initial) == set(small.observables)


def test_everything_is_float64(tiny_obs):
    _, (small, _) = tiny_obs
    assert {v.dtype for v in small.observables.values()} == {np.dtype("float64")}
    assert {v.dtype for v in small.initial.values()} == {np.dtype("float64")}


@pytest.mark.parametrize("i", [0, 1])
@pytest.mark.parametrize("s", [0, 2])
def test_one_samples_observables_equal_large_data_observables_on_its_net(root, tiny_obs, i, s):
    """The reference is the library's own observables on `sample_net`, with the loss's weight
    penalty built by make_weight_penalty as in training."""
    _, obs = tiny_obs
    setting = _setting(root, i)
    net = sample_net(setting.cfg, load_samples(setting.directory, setting.cfg)[s])
    data = lv.setting_data(root, i)
    inputs = _inputs(root, i, weight_penalty=make_weight_penalty(setting.cfg, net))
    expected = ld.observables(net, inputs)
    expected.pop("f_test")
    assert set(obs[i].observables) == {*expected, "test_mse"}
    for name, value in expected.items():
        np.testing.assert_allclose(obs[i].observables[name][:, s], value.numpy(), rtol=1e-12)
    f = ld.observables(net, inputs)["f_test"].reshape(4, *data.test.y.shape)
    mse = ((f - data.test.y) ** 2).mean(dim=(-2, -1))
    np.testing.assert_allclose(obs[i].observables["test_mse"][:, s], mse.numpy(), rtol=1e-12)


def test_phi_summaries_equal_the_summary_of_the_explicit_phi_on_the_samples_net(root):
    summaries = lv.setting_phi_summaries(root, 1)
    setting = _setting(root, 1)
    data = lv.setting_data(root, 1)
    net = sample_net(setting.cfg, load_samples(setting.directory, setting.cfg)[1])
    expected = ld.phi_summary(ld.order_parameter(net, data.train.x))
    assert set(summaries) == set(expected)
    for name, value in expected.items():
        assert summaries[name].shape == (4, 3)
        atol = 1e-7 if name == "offdiag_std" else 1e-12
        np.testing.assert_allclose(summaries[name][:, 1], value, rtol=1e-9, atol=atol)
    # tr(Phi) / P is both an observable and a summary
    observed = lv.sample_observables(root, 1).observables["phi_trace"]
    np.testing.assert_allclose(summaries["diag_mean"], observed, rtol=1e-10)


@pytest.mark.parametrize("i", [0, 1])
def test_initial_observables_are_those_of_nets_built_from_member_seed(root, tiny_obs, i):
    """Chain b starts as the single network seeded with member_seed(net.seed, b): the stored
    initial observables of the batched ensemble equal that network's. The weights are the
    same float64 numbers; the batched and the single-network passes sum in different orders, so
    they agree to a few ulp (rtol 1e-12, atol 1e-15), not to the bit."""
    _, obs = tiny_obs
    setting = _setting(root, i)
    cfg, inputs = setting.cfg, _inputs(root, i)
    D_in, D_out = inputs.x.shape[1], inputs.y.shape[1]
    for b in range(4):
        net_cfg = cfg.net.model_copy(update={"B": 1, "seed": member_seed(cfg.net.seed, b)})
        net = make_net_from_config(
            cfg.model_copy(update={"net": net_cfg}), D_in, D_out, CPU, resolve_dtype(cfg.dtype)
        )
        expected = ld.observables(net, inputs)
        expected.pop("f_test")
        for name, value in expected.items():
            np.testing.assert_allclose(
                obs[i].initial[name][b], value.numpy(), rtol=1e-12, atol=1e-15, err_msg=name
            )


@pytest.mark.parametrize("i", [0, 1])
def test_the_initial_loss_is_the_first_loss_training_logged(root, tiny_obs, i):
    """An independent check of the rebuilt initial state: epoch 0's loss in final.pt's history
    is computed by training on the net it built, before the first step."""
    _, obs = tiny_obs
    history = read_field(cache_paths(_setting(root, i).directory).train / "final.pt", "history")
    assert history["epoch"][0] == 0
    np.testing.assert_allclose(obs[i].initial["loss"], history["loss"][0], rtol=1e-12)


def test_initial_state_differs_from_the_samples_and_between_chains(tiny_obs):
    _, (small, _) = tiny_obs
    loss0 = small.initial["loss"]
    assert len(set(loss0.round(10))) == 4  # four different starts
    assert not np.allclose(loss0[:, None], small.observables["loss"])


# --------------------------------------------------------------------------- the cache


def _count_loads(monkeypatch):
    loads = []
    original = SampleSet._load

    def counting(self, epoch, path):
        loads.append(epoch)
        return original(self, epoch, path)

    monkeypatch.setattr(SampleSet, "_load", counting)
    return loads


def test_a_second_call_reads_the_cache_and_loads_no_sample(root, monkeypatch):
    loads = _count_loads(monkeypatch)
    first = lv.sample_observables(root, 0)
    assert loads == [100, 200, 300]
    assert (cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE).exists()
    loads.clear()
    second = lv.sample_observables(root, 0)
    assert loads == []
    np.testing.assert_array_equal(second.epochs, first.epochs)
    for part in ("observables", "initial"):
        for name, value in getattr(first, part).items():
            np.testing.assert_array_equal(getattr(second, part)[name], value)


def _write_key(path, **changes):
    """Rewrite the cache file's key (and its hash, so only the key tells) with `changes`."""
    payload = torch.load(path, weights_only=True)
    payload.pop("config_hash")
    payload["key"] = {**payload["key"], **changes}
    from fct.cache import save_artefact

    save_artefact(path, payload, lv.key_digest(payload["key"]))


def test_a_cache_of_another_train_hash_is_refused_naming_it(root):
    lv.sample_observables(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE
    _write_key(path, train_hash="0123456789ab")
    with pytest.raises(StaleCacheError, match="train_hash"):
        lv.sample_observables(root, 0)


def test_a_cache_of_other_observable_settings_is_refused_naming_them(root):
    lv.sample_observables(root, 0)
    with pytest.raises(StaleCacheError, match="n_eigs"):
        lv.sample_observables(root, 0, spec=lv.ObservableSpec(n_eigs=2))


def test_a_cache_of_another_observable_definition_is_refused(root, monkeypatch):
    lv.sample_observables(root, 0)
    monkeypatch.setattr(lv, "OBSERVABLE_DEFINITION", lv.OBSERVABLE_DEFINITION + 1)
    with pytest.raises(StaleCacheError, match="definition"):
        lv.sample_observables(root, 0)


def test_the_key_holds_the_train_hash_of_the_setting(root):
    lv.sample_observables(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE
    assert read_field(path, "key")["train_hash"] == train_hash(_setting(root, 0).cfg)


def test_an_interrupted_write_leaves_no_cache_and_is_recomputed(root):
    """save_artefact writes `<name>.tmp` and renames it, so a crash mid-write leaves only the
    temporary file, which is never read."""
    analysis = cache_paths(_setting(root, 0).directory).analysis
    analysis.mkdir(exist_ok=True)
    (analysis / (lv.CACHE_FILE + ".tmp")).write_bytes(b"half a file")
    obs = lv.sample_observables(root, 0)
    assert obs.S == 3 and torch.load(analysis / lv.CACHE_FILE, weights_only=True)["key"]


def test_a_truncated_cache_is_refused_not_used(root):
    lv.sample_observables(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE
    path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(ValueError, match="unreadable"):
        lv.sample_observables(root, 0)


# --------------------------------------------------------------------------- laziness


def test_samples_are_read_one_at_a_time(root, monkeypatch):
    """Weak references to every loaded Sample: after each load at most the previous sample
    (still named by the loop variable while the next loads) and the new one are alive."""
    alive: list[weakref.ref] = []
    peaks = []
    original = SampleSet._load

    def tracking(self, epoch, path):
        sample = original(self, epoch, path)
        gc.collect()
        peaks.append(sum(ref() is not None for ref in alive) + 1)
        alive.append(weakref.ref(sample))
        return sample

    monkeypatch.setattr(SampleSet, "_load", tracking)
    lv.sample_observables(root, 0)
    assert len(peaks) == 3 and max(peaks) <= 2


# --------------------------------------------------------------------------- mixing summary


def _synthetic(B=6, S=60, k=2, rho=0.0, offset=0.0, seed=0) -> lv.SampleObservables:
    """k scalar observables ("a", "b") of B AR(1) chains with autocorrelation rho, each chain
    shifted by offset * its index, and initial values drawn independently."""
    rng = np.random.default_rng(seed)
    theta = np.zeros((B, S, k))
    theta[:, 0] = rng.standard_normal((B, k))
    for s in range(1, S):
        theta[:, s] = rho * theta[:, s - 1] + np.sqrt(1 - rho**2) * rng.standard_normal((B, k))
    theta += offset * np.arange(B)[:, None, None]
    names = (["a", "b"] + [f"o{j}" for j in range(2, k)])[:k]
    observables = {n: theta[..., j] for j, n in enumerate(names)}
    initial = {n: rng.standard_normal(B) for n in names}
    return lv.SampleObservables(np.arange(S), observables, initial)


def _row(table, name):
    return next(r for r in table if r.name == name)


def test_mixing_summary_equals_direct_calls_of_fct_mixing():
    obs = _synthetic(rho=0.5, seed=1)
    table = lv.mixing_summary(obs)
    assert [r.name for r in table] == ["a", "b"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", mixing.ShortChainWarning)
        for row in table:
            theta = obs.observables[row.name]
            np.testing.assert_array_equal(row.tau_int, mixing.integrated_autocorr_time(theta))
            np.testing.assert_array_equal(row.ess, mixing.effective_sample_size(theta))
            assert row.multichain_ess == mixing.multichain_ess(theta)
            assert row.rhat == mixing.rhat(theta)
            direct = mixing.cross_chain_correlation(theta)
            np.testing.assert_array_equal(row.cross_chain.pairs, direct.pairs)
            assert (row.cross_chain.mean, row.cross_chain.se) == (direct.mean, direct.se)
            init = mixing.initial_state_correlation(theta, obs.initial[row.name])
            np.testing.assert_array_equal(row.initial.r, init.r)
            np.testing.assert_array_equal(row.initial.se, init.se)
            assert row.undefined == {}


def test_vector_observables_are_expanded_by_component():
    obs = _synthetic(k=2)
    vector = np.stack([obs.observables["a"], obs.observables["b"]], axis=-1)
    obs = lv.SampleObservables(obs.epochs, {"v": vector}, {"v": np.zeros((6, 2))})
    names, theta, theta0 = lv.scalar_observables(obs)
    assert names == ["v[0]", "v[1]"] and theta.shape == (6, 60, 2) and theta0.shape == (6, 2)
    np.testing.assert_array_equal(theta[..., 1], vector[..., 1])


def test_independent_draws_give_rhat_near_1_and_ess_near_the_number_of_draws():
    obs = _synthetic(B=8, S=200, rho=0.0, seed=2)
    for row in lv.mixing_summary(obs):
        assert row.rhat.rhat < 1.03
        assert 0.7 * 8 * 200 < row.multichain_ess < 1.6 * 8 * 200
        assert abs(row.cross_chain.mean) < 3 * row.cross_chain.se + 0.05
        assert np.all(np.abs(row.initial.r) < 0.9)  # independent of the start
        assert row.undefined == {}


def test_chains_that_disagree_have_a_large_rhat_and_a_small_ess():
    obs = _synthetic(B=6, S=100, offset=3.0, seed=3)
    for row in lv.mixing_summary(obs):
        assert row.rhat.rhat > 1.5
        assert row.multichain_ess < 0.2 * 6 * 100


def test_chains_stuck_at_their_initial_state_correlate_fully_with_it():
    rng = np.random.default_rng(4)
    B, S = 8, 30
    theta0 = rng.standard_normal(B)
    theta = theta0[:, None] + 1e-3 * rng.standard_normal((B, S))
    obs = lv.SampleObservables(np.arange(S), {"a": theta}, {"a": theta0})
    (row,) = lv.mixing_summary(obs)
    assert np.all(row.initial.r > 0.99)


def test_short_chain_warnings_are_recorded_in_the_row_not_raised():
    obs = _synthetic(B=4, S=40, rho=0.9, seed=5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a ShortChainWarning escaping would fail here
        table = lv.mixing_summary(obs)
    for row in table:
        assert row.warnings and all("S / tau" in w or "floor" in w for w in row.warnings)
        assert row.tau_int is not None  # the measure is still reported


def test_long_chains_record_no_warnings():
    (row, _) = lv.mixing_summary(_synthetic(B=4, S=2000, rho=0.1, seed=6))
    assert row.warnings == ()


def test_other_warnings_are_not_swallowed(monkeypatch):
    def noisy(theta):
        warnings.warn("something else", RuntimeWarning, stacklevel=2)
        return mixing.cross_chain_correlation(theta)

    monkeypatch.setattr(lv, "cross_chain_correlation", noisy)
    with pytest.warns(RuntimeWarning, match="something else"):
        lv.mixing_summary(_synthetic(B=4, S=40))


@pytest.mark.parametrize(
    "B, S, undefined",
    [
        (6, 3, {"tau_int", "multichain_ess", "rhat"}),  # S < 4, 5, 10
        (6, 6, {"multichain_ess"}),  # a split needs S >= 10
        (2, 40, {"cross_chain", "initial"}),  # both need B >= 3
    ],
)
def test_undefined_measures_record_why_instead_of_raising(B, S, undefined):
    (row, _) = lv.mixing_summary(_synthetic(B=B, S=S, seed=7))
    assert set(row.undefined) == undefined
    assert all(len(reason) > 10 for reason in row.undefined.values())
    for measure in undefined:
        assert getattr(row, measure) is None
    assert (row.ess is None) == ("tau_int" in undefined)


def test_a_constant_observable_records_why_instead_of_raising():
    obs = lv.SampleObservables(np.arange(40), {"c": np.ones((5, 40))}, {"c": np.arange(5.0)})
    (row,) = lv.mixing_summary(obs)
    assert "constant" in row.undefined["tau_int"]
    assert row.rhat is None


def test_a_shape_error_raises_instead_of_being_reported_as_undefined():
    obs = _synthetic(B=6)
    bad = lv.SampleObservables(obs.epochs, obs.observables, {"a": np.zeros(7), "b": np.zeros(7)})
    with pytest.raises(ValueError, match="theta0 must have shape"):
        lv.mixing_summary(bad)


def test_non_finite_values_raise():
    obs = _synthetic()
    obs.observables["a"][0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        lv.mixing_summary(obs)


def test_the_tiny_run_reports_every_measure_as_a_value_or_a_reason(tiny_obs):
    _, obs = tiny_obs
    table = lv.mixing_summary(obs[0])
    assert "loss" in [r.name for r in table] and "phi_proj[2]" in [r.name for r in table]
    for row in table:
        # S = 3: no tau, ESS or R-hat; and each says why
        for measure in ("tau_int", "multichain_ess", "rhat"):
            assert measure in row.undefined and getattr(row, measure) is None
        assert row.ess is None
        for measure in ("cross_chain", "initial"):
            assert (measure in row.undefined) != (getattr(row, measure) is not None)


# --------------------------------------------------------------------------- energy p-values


def test_energy_pvalues_are_the_pairwise_energy_tests_in_row_major_pair_order():
    obs = _synthetic(B=5, S=30, seed=8)
    result = lv.energy_pvalues(obs, np.random.default_rng(0), n_permutations=99, thin=1)
    names, theta, _ = lv.scalar_observables(obs)
    pairs = [(b, c) for b in range(5) for c in range(b + 1, 5)]
    assert result.pairs.tolist() == [list(p) for p in pairs] and result.names == names
    assert (result.thin, result.n_points, result.undefined) == (1, 30, None)
    rng = np.random.default_rng(0)
    expected = [mixing.energy_test(theta[list(p)], rng, 99).pvalues[0] for p in pairs]
    np.testing.assert_array_equal(result.pvalues, expected)
    np.testing.assert_array_equal(result.qq_observed, np.sort(expected))
    np.testing.assert_allclose(result.qq_uniform, (np.arange(10) + 0.5) / 10)


def test_an_integer_thin_uses_every_thin_th_sample_from_the_first():
    obs = _synthetic(B=4, S=40, seed=11)
    result = lv.energy_pvalues(obs, np.random.default_rng(0), n_permutations=49, thin=4)
    _, theta, _ = lv.scalar_observables(obs)
    rng = np.random.default_rng(0)
    expected = [
        mixing.energy_test(theta[list(p)][:, ::4], rng, 49).pvalues[0] for p in result.pairs
    ]
    assert (result.thin, result.n_points) == (4, 10)
    np.testing.assert_array_equal(result.pvalues, expected)


def test_auto_thin_is_twice_the_largest_tau_over_chains_and_observables():
    obs = _synthetic(B=6, S=1500, rho=0.9, seed=12)
    _, theta, _ = lv.scalar_observables(obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", mixing.ShortChainWarning)
        taus = [mixing.integrated_autocorr_time(theta[..., j]).mean() for j in range(2)]
    assert lv.auto_thin(theta) == math.ceil(2 * max(taus))
    assert 25 <= lv.auto_thin(theta) <= 60  # tau_int = (1 + rho) / (1 - rho) = 19


def test_identically_distributed_autocorrelated_chains_are_not_rejected_with_auto_thin():
    """Ground truth: AR(1) chains with rho = 0.9 (tau_int = 19), all of one distribution. Over 10
    replicates of B = 6 chains (150 pairs) at most 10% of the pairs fall below the 5% level
    (nominal 5%; without thinning nearly all of them do)."""
    rejected = []
    for seed in range(10):
        obs = _synthetic(B=6, S=1500, k=1, rho=0.9, seed=100 + seed)
        result = lv.energy_pvalues(obs, np.random.default_rng(seed), n_permutations=99)
        assert result.undefined is None and result.n_points >= MIN_POINTS
        rejected.append(result.pvalues < 0.05)
    assert np.concatenate(rejected).mean() <= 0.10


def test_a_shifted_autocorrelated_chain_is_still_detected_after_thinning():
    obs = _synthetic(B=5, S=1500, k=1, rho=0.9, seed=13)
    shifted = {"a": obs.observables["a"].copy()}
    shifted["a"][0] += 3.0  # the chains' stationary sd is 1
    shifted_obs = lv.SampleObservables(obs.epochs, shifted, obs.initial)
    result = lv.energy_pvalues(shifted_obs, np.random.default_rng(1), n_permutations=199)
    with_zero = (result.pairs == 0).any(axis=1)
    assert result.thin > 1
    assert with_zero.sum() == 4 and np.all(result.pvalues[with_zero] <= 0.02)


def test_chains_too_short_for_their_autocorrelation_are_undefined_with_the_reason():
    """tau_int = 19 at S = 40: thinning by 2 tau leaves fewer than 5 points per chain."""
    obs = _synthetic(B=6, S=40, k=1, rho=0.9, seed=14)
    result = lv.energy_pvalues(obs, np.random.default_rng(0))
    assert result.pvalues is None and result.pairs is None and result.qq_observed is None
    assert result.thin >= 8 and result.n_points < MIN_POINTS
    assert "points per chain" in result.undefined and str(MIN_POINTS) in result.undefined
    assert result.warnings  # the short-chain warnings of the tau estimate are reported


def _ar1(B, S, k, rho, seed):
    return _synthetic(B=B, S=S, k=k, rho=rho, seed=seed)


def test_chains_with_tau_16_at_101_samples_are_undefined_and_tau_8_has_nominal_size():
    """AR(1), B = 8, S = 101, 10 observables (the largest tau is taken over them). At tau_int = 16 the automatic thin underestimates
    tau in about half the runs and the test would reject at 0.06 to 0.10 on exactly those, so it
    is not run (undefined in at least 90% of 30 replicates). At tau_int = 8 (7 points) it is
    defined in at least 90% and rejects at most 8% of its pairs (nominal 5%; 0.053 measured
    over 200 replicates)."""
    undefined, rejected, defined = 0, [], 0
    for seed in range(30):
        hard = lv.energy_pvalues(
            _ar1(8, 101, 10, 15 / 17, seed), np.random.default_rng(seed), n_permutations=99
        )
        undefined += hard.undefined is not None
        easy = lv.energy_pvalues(
            _ar1(8, 101, 10, 7 / 9, 1000 + seed), np.random.default_rng(seed), n_permutations=99
        )
        if easy.undefined is None:
            defined += 1
            rejected.append(easy.pvalues < 0.05)
    assert undefined >= 27 and defined >= 27
    assert np.concatenate(rejected).mean() <= 0.08


def test_the_warnings_of_a_tau_that_is_undefined_are_still_reported():
    """One observable is a short autocorrelated chain (its tau warns), another is constant (its
    tau is undefined): the result is undefined, with the first one's warnings."""
    obs = _synthetic(B=4, S=40, k=1, rho=0.9, seed=3)
    both = {"a": obs.observables["a"], "c": np.ones((4, 40))}
    result = lv.energy_pvalues(
        lv.SampleObservables(obs.epochs, both, {"a": obs.initial["a"], "c": np.arange(4.0)}),
        np.random.default_rng(0),
    )
    assert result.pvalues is None and "constant" in result.undefined
    assert result.warnings and all("S / tau" in w or "floor" in w for w in result.warnings)


def test_auto_thin_with_too_few_samples_for_tau_is_undefined_with_the_reason():
    result = lv.energy_pvalues(_synthetic(B=4, S=3), np.random.default_rng(0))
    assert result.pvalues is None and result.thin is None
    assert "tau_int" in result.undefined and "S >= 5" in result.undefined


@pytest.mark.parametrize("thin", [0, -1, 1.5, "none", True])
def test_a_bad_thin_is_refused(thin):
    with pytest.raises(ValueError, match="thin"):
        lv.energy_pvalues(_synthetic(B=4, S=30), np.random.default_rng(0), thin=thin)


def test_a_chain_from_another_distribution_gets_small_pvalues_with_every_other_chain():
    obs = _synthetic(B=5, S=40, seed=9)
    shifted = {k: v.copy() for k, v in obs.observables.items()}
    for v in shifted.values():
        v[0] += 4.0
    obs = lv.SampleObservables(obs.epochs, shifted, obs.initial)
    result = lv.energy_pvalues(obs, np.random.default_rng(1), n_permutations=199, thin=1)
    with_zero = (result.pairs == 0).any(axis=1)
    assert with_zero.sum() == 4 and np.all(result.pvalues[with_zero] <= 0.01)
    assert np.all(result.pvalues[~with_zero] > 0.01)


def test_max_pairs_draws_a_reproducible_subset_of_distinct_pairs():
    obs = _synthetic(B=6, S=20, seed=10)
    kw = {"n_permutations": 19, "thin": 1}
    a = lv.energy_pvalues(obs, np.random.default_rng(2), max_pairs=4, **kw)
    b = lv.energy_pvalues(obs, np.random.default_rng(2), max_pairs=4, **kw)
    assert a.pairs.shape == (4, 2) and len({tuple(p) for p in a.pairs}) == 4
    assert np.all(a.pairs[:, 0] < a.pairs[:, 1]) and a.pairs.max() < 6
    np.testing.assert_array_equal(a.pairs, b.pairs)
    np.testing.assert_array_equal(a.pvalues, b.pvalues)
    all_pairs = lv.energy_pvalues(obs, np.random.default_rng(2), max_pairs=99, **kw)
    assert len(all_pairs.pvalues) == 15  # more than exist: all of them


def test_energy_pvalues_on_the_tiny_run_are_undefined_with_the_reason(tiny_obs):
    """S = 3 samples per chain: below the 5 points per chain the test needs, thinned or not."""
    _, obs = tiny_obs
    auto = lv.energy_pvalues(obs[0], np.random.default_rng(3), n_permutations=49)
    assert auto.pvalues is None and "S >= 5" in auto.undefined
    unthinned = lv.energy_pvalues(obs[0], np.random.default_rng(3), n_permutations=49, thin=1)
    assert unthinned.pvalues is None and unthinned.n_points == 3
    assert "3 points per chain" in unthinned.undefined


# --------------------------------------------------------------------------- phi across settings


def test_phi_by_setting_gives_widths_and_summaries_over_chains_and_samples(root, tiny_obs):
    widths, summaries = lv.phi_by_setting(root)
    assert widths.tolist() == [8, 16]
    assert all(s["diag_mean"].shape == (4, 3) for s in summaries)
    np.testing.assert_array_equal(
        summaries[1]["fro_over_P"], lv.setting_phi_summaries(root, 1)["fro_over_P"]
    )


def test_two_widths_are_too_few_for_a_slope_and_the_error_says_so(large_data_tiny_root, tmp_path):
    root = tmp_path / "ld"
    shutil.copytree(large_data_tiny_root, root)
    with pytest.raises(ValueError, match=">= 3 points"):
        lv.phi_scaling(root)


def test_phi_scaling_is_phi_across_settings_of_the_per_setting_summaries(root, monkeypatch):
    _widths, summaries = lv.phi_by_setting(root)
    three = ([8, 16, 32], [*summaries, summaries[1]])
    monkeypatch.setattr(lv, "phi_by_setting", lambda r, d="cpu", indices=None: three)
    got = lv.phi_scaling(root)
    expected = ld.phi_scaling_from_summaries(*three)
    assert got.slopes == expected.slopes
    np.testing.assert_array_equal(got.values["diag_mean"], expected.values["diag_mean"])
    # the SE is over the B = 4 chain means, not the B S = 12 pooled (autocorrelated) entries
    means = summaries[0]["fro_over_P"].mean(axis=1)
    assert got.ses["fro_over_P"][0] == pytest.approx(means.std(ddof=1) / np.sqrt(4))


def test_phi_scaling_ses_are_the_true_se_for_autocorrelated_chains(root, monkeypatch):
    """Ground truth through the view: AR(1) summaries (rho = 0.9, B = 8, S = 101) at three
    widths; the mean over replicates of the squared SE is the exact variance of the mean over
    the chains, (1/S^2) sum_ij rho^|i-j| / B, within 10%."""
    B, S, rho, R = 8, 101, 0.9, 300
    idx = np.arange(S)
    true_var = np.sum(rho ** np.abs(idx[:, None] - idx[None, :])) / S**2 / B
    rng = np.random.default_rng(0)
    x = np.empty((R, B, S))
    x[..., 0] = rng.standard_normal((R, B))
    for t in range(1, S):
        x[..., t] = rho * x[..., t - 1] + np.sqrt(1 - rho**2) * rng.standard_normal((R, B))
    names = (*ld.POSITIVE_STATISTICS, *ld.SIGNED_STATISTICS)
    ses = []
    for r in range(R):
        summary = {n: 5.0 + x[r] for n in names}
        monkeypatch.setattr(
            lv,
            "phi_by_setting",
            lambda root, d="cpu", indices=None, s=summary: ([8, 16, 32], [s] * 3),
        )
        ses.append(lv.phi_scaling(root).ses["diag_mean"][0])
    assert np.sqrt(np.mean(np.square(ses))) == pytest.approx(np.sqrt(true_var), rel=0.1)


def test_phi_scaling_over_three_trained_widths_equals_phi_across_settings(tmp_path):
    """Three widths trained through the CLI: the slopes exist and the table equals
    `phi_across_settings` of the whole Phi of every sample, built independently here."""
    from fct.exp import ExpConfig, exp_text, preset

    dump = preset("large_data_tiny").model_dump()
    dump["axes"] = {"net.N": [8, 12, 16]}
    root = tmp_path / "three"
    root.mkdir()
    (root / "exp.json").write_text(exp_text(ExpConfig.model_validate(dump)))
    for i in range(3):
        assert main(["exp", "run", str(root), "--index", str(i)]) == 0
    got = lv.phi_scaling(root)
    phis = []
    for s in lv.large_data_settings(root):
        x = lv.setting_data(root, s.index).train.x
        samples = load_samples(s.directory, s.cfg)
        phis.append(
            torch.stack([ld.order_parameter(sample_net(s.cfg, smp), x) for smp in samples], dim=1)
        )  # (B, S, P, P)
    expected = ld.phi_across_settings([8, 12, 16], phis)
    assert set(got.slopes) == set(ld.POSITIVE_STATISTICS)
    for name in expected.values:
        np.testing.assert_allclose(got.values[name], expected.values[name], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(got.ses[name], expected.ses[name], rtol=1e-9, atol=1e-12)
    for name, (slope, se) in expected.slopes.items():
        assert got.slopes[name] == pytest.approx((slope, se), rel=1e-6)


# --------------------------------------------------------------------------- Phi cache, keys, dtype


def test_phi_summaries_do_not_depend_on_the_observable_spec(root):
    """Regression: observables computed under another spec, then the Phi summaries."""
    lv.sample_observables(root, 0, lv.ObservableSpec(n_test=16))
    summaries = lv.setting_phi_summaries(root, 0)
    assert all(v.shape == (4, 3) for v in summaries.values())
    widths, _ = lv.phi_by_setting(root)
    assert widths.tolist() == [8, 16]


def test_phi_summaries_have_a_cache_of_their_own_read_without_loading_samples(root, monkeypatch):
    first = lv.setting_phi_summaries(root, 0)
    assert (cache_paths(_setting(root, 0).directory).analysis / lv.PHI_CACHE_FILE).exists()
    loads = _count_loads(monkeypatch)
    second = lv.setting_phi_summaries(root, 0)
    assert loads == []
    for name, value in first.items():
        np.testing.assert_array_equal(second[name], value)


def test_a_phi_cache_of_another_train_hash_is_refused_naming_it(root):
    lv.setting_phi_summaries(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.PHI_CACHE_FILE
    _write_key(path, train_hash="0123456789ab")
    with pytest.raises(StaleCacheError, match="train_hash"):
        lv.setting_phi_summaries(root, 0)


def test_the_observables_key_names_the_dtype_the_held_out_seed_and_the_definition(root):
    lv.sample_observables(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE
    key = read_field(path, "key")
    assert key["dtype"] == "torch.float64" and key["definition"] == lv.OBSERVABLE_DEFINITION
    assert key["test_seed"] == _setting(root, 0).cfg.data.seed + TEST_SEED_OFFSET
    for field in ("test_seed", "dtype"):
        _write_key(path, **{field: "other"})
        with pytest.raises(StaleCacheError, match=field):
            lv.sample_observables(root, 0)
        _write_key(path, **{field: key[field]})
    lv.sample_observables(root, 0)  # restored: read again


def test_a_cache_with_a_field_the_key_lacks_is_refused(root):
    lv.sample_observables(root, 0)
    path = cache_paths(_setting(root, 0).directory).analysis / lv.CACHE_FILE
    _write_key(path, new_field=1)
    with pytest.raises(StaleCacheError, match="new_field"):
        lv.sample_observables(root, 0)


# Which functions' source the pin below covers: fct.large_data's hidden_features,
# order_parameter, observable_inputs, observables, phi_summary and phi_summary_from_features,
# and this module's _measure and _phi_of. It does not cover the other code whose values are
# cached: compute_loss, random_test_set, make_dataset, make_weight_penalty, the net builders
# and what the optimiser wrote. The source is normalised by tokenizing: comments, layout and
# docstrings are dropped, so the hash does not depend on the Python version (the ast dump does).
# When it fails, a change to these functions may have changed a cached value: if it did, bump
# OBSERVABLE_DEFINITION in fct/large_data_view.py (a cache from before is then refused); either
# way, update the pin.
PINNED_SOURCE_HASH = "f4410185b67c3240"
PINNED_FUNCTIONS = (
    ld.hidden_features,
    ld.order_parameter,
    ld.observable_inputs,
    ld.observables,
    ld.phi_summary,
    ld.phi_summary_from_features,
    lv._measure,
    lv._phi_of,
)


def _normalise(source: str) -> list[tuple[int, str]]:
    """The (token type, text) of `source` without comments, blank lines and the docstring (a
    string that is a whole statement)."""
    import io
    import textwrap
    import tokenize

    skip = {tokenize.COMMENT, tokenize.NL, tokenize.ENCODING, tokenize.ENDMARKER}
    tokens = [
        (t.type, t.string)
        for t in tokenize.generate_tokens(io.StringIO(textwrap.dedent(source)).readline)
        if t.type not in skip
    ]
    starts = {tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
    kept, drop_newline = [], False
    for i, (kind, text) in enumerate(tokens):
        if drop_newline:  # the line break that ended a removed docstring
            drop_newline = False
            continue
        at_start = i > 0 and tokens[i - 1][0] in starts
        whole_statement = i + 1 < len(tokens) and tokens[i + 1][0] == tokenize.NEWLINE
        if kind == tokenize.STRING and at_start and whole_statement:
            drop_newline = True
            continue
        kept.append((kind, text))
    return kept


def _normalised_source(fn) -> list[tuple[int, str]]:
    import inspect

    return _normalise(inspect.getsource(fn))


def _source_hash() -> str:
    import hashlib

    digest = hashlib.sha256()
    for fn in PINNED_FUNCTIONS:
        digest.update(repr((fn.__name__, _normalised_source(fn))).encode())
    return digest.hexdigest()[:16]


def test_the_normalised_source_ignores_docstrings_comments_and_layout():
    documented = (
        'def f(a, b):\n    """A docstring."""\n    # a comment\n    return (a +\n            b)\n'
    )
    plain = "def f(a, b):\n    return (a + b)  # other comment\n"
    assert _normalise(documented) == _normalise(plain)
    assert _normalise(plain) != _normalise(plain.replace("a + b", "a - b"))


def test_the_observable_definition_is_bumped_when_what_it_caches_changes():
    assert _source_hash() == PINNED_SOURCE_HASH, (
        f"the source of the observable functions changed (hash {_source_hash()}): if a cached "
        "value changes with it, bump OBSERVABLE_DEFINITION in fct/large_data_view.py; then set "
        "PINNED_SOURCE_HASH to the new hash"
    )


def test_a_float32_run_is_analysed_in_float64_and_its_initial_loss_is_the_logged_one(tmp_path):
    """Trained in float32; the weights and data are cast up, so the arrays are float64 and
    equal the float64 analysis of the same weights, and the rebuilt initial loss is the loss
    training logged at epoch 0 (up to float32 round-off of that log)."""
    from fct.exp import ExpConfig, exp_text, preset

    dump = preset("large_data_tiny").model_dump()
    dump.update(dtype="float32", axes={"net.N": [8]}, N=8)
    root = tmp_path / "f32"
    root.mkdir()
    (root / "exp.json").write_text(exp_text(ExpConfig.model_validate(dump)))
    assert main(["exp", "run", str(root), "--index", "0"]) == 0
    setting = _setting(root, 0)
    obs = lv.sample_observables(root, 0)
    assert {v.dtype for v in (*obs.observables.values(), *obs.initial.values())} == {
        np.dtype("float64")
    }
    net = sample_net(
        setting.cfg, load_samples(setting.directory, setting.cfg)[1], dtype=torch.float64
    )
    data = lv.setting_data(root, 0)
    assert data.train.x.dtype == torch.float64
    inputs = ld.observable_inputs(
        data.train.x, data.train.y, data.test.x, loss_coefficients(setting.cfg.train)
    )
    expected = ld.observables(net, inputs)["loss"].numpy()
    np.testing.assert_allclose(obs.observables["loss"][:, 1], expected, rtol=1e-12)
    history = read_field(cache_paths(setting.directory).train / "final.pt", "history")
    np.testing.assert_allclose(obs.initial["loss"], history["loss"][0], rtol=1e-5)


# --------------------------------------------------------------------------- unfinished: extension


def test_an_ensemble_awaiting_its_extension_is_refused(root):
    """extend_experiment grows B past the members final.pt holds: the setting is partial, and
    neither its (four-member) samples nor its final.pt are read as the larger ensemble."""
    extend_experiment(root, 2)
    setting = _setting(root, 0)
    assert setting.status == "partial"
    for read in (lv.sample_observables, lv.setting_phi_summaries, lv.loss_curves):
        with pytest.raises(lv.UnfinishedSettingError, match=r"setting 0.*partial"):
            read(root, 0)


# --------------------------------------------------------------------------- one network


def test_loss_curves_of_a_single_network_history_are_one_row():
    history = {"epoch": [0, 1, 2], "loss": [3.0, 2.0, 1.0]}
    curves = lv._curves_of(history, [1, 2])
    assert curves.loss.shape == (1, 3) and curves.loss.tolist() == [[3.0, 2.0, 1.0]]
    ensemble = {"epoch": [0, 1], "loss": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}
    assert lv._curves_of(ensemble, [1]).loss.shape == (3, 2)


def test_load_exp_of_the_session_root_is_the_tiny_preset(large_data_tiny_root):
    exp = load_exp(large_data_tiny_root)
    assert setting_config(exp, lv.expand(exp)[0]).net.B == 4
