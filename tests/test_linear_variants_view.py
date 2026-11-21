"""fct.linear_variants_view: known answers first, then the tiny trained ensembles.

Synthetic inputs with known answers check each analysis: the frame reproduces a net's kernel and
outputs, the debiased distance recovers a known distance, modular and mixed populations give the
modularity measures they must, rotations inside a degenerate span leave the pooled alignment at 1,
chains drawn about a known kernel agree with it, and on task (i) the commutator is 0 and the
ansatz equals the general mean field. The I/O layer is then checked on the tiny presets, trained
once per session, against `fct.large_data_view`'s independent per-sample observables."""

import math
import shutil

import numpy as np
import pytest
import torch

from fct import large_data_view as lv
from fct import linear_variants_view as vv
from fct.cache import StaleCacheError, cache_paths
from fct.data import make_dataset, task_dims
from fct.exp import expand, preset, setting_config
from fct.phase_view import random_test_set
from fct.train import make_net_from_config

CPU, F64 = torch.device("cpu"), torch.float64


def _cfg(name="linear_variants_finite_tiny", index=0):
    exp = preset(name)
    return setting_config(exp, expand(exp)[index])


def _dataset(cfg, dtype=F64):
    return make_dataset(cfg.data, CPU, dtype)


def _ensemble(cfg, D_in, D_out, seed=0):
    torch.manual_seed(seed)
    return make_net_from_config(cfg, D_in, D_out, CPU, F64)


# --------------------------------------------------------------------------- settings


@pytest.mark.parametrize(
    ("index", "task"),
    [(0, "(i)"), (1, "(i)"), (2, "(ii)"), (3, "(ii)"), (4, "(iii)"), (5, "(iii)")],
)
def test_the_task_label_is_read_from_the_config(index, task):
    assert vv.task_label(_cfg(index=index)) == task


def test_a_config_that_is_none_of_the_tasks_is_refused():
    cfg = _cfg(index=2)  # Gaussian, isotropic
    aniso = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(
                update={"latent_min": [-1, -0.7, -0.4], "latent_max": [1, 0.7, 0.4]}
            )
        }
    )
    with pytest.raises(ValueError, match="not a linear-variants task"):
        vv.task_label(aniso)
    uncentred = cfg.model_copy(update={"data": cfg.data.model_copy(update={"center": False})})
    with pytest.raises(ValueError, match="not a linear-variants task"):
        vv.task_label(uncentred)


def test_settings_read_task_regime_and_width_from_each_setting_config(
    linear_variants_finite_tiny_root, linear_variants_extensive_tiny_root
):
    for root, regime in (
        (linear_variants_finite_tiny_root, "finite"),
        (linear_variants_extensive_tiny_root, "extensive"),
    ):
        settings = vv.variant_settings(root)
        assert [s.task for s in settings] == ["(i)", "(i)", "(ii)", "(ii)", "(iii)", "(iii)"]
        assert [s.N for s in settings] == [8, 16] * 3
        assert {s.regime for s in settings} == {regime}
        assert all(s.done for s in settings)
        if regime == "extensive":
            assert [(s.P, s.D_in) for s in settings[:2]] == [(16, 8), (32, 16)]
        assert settings[4].half_widths == [1.0, 0.7, 0.4]
        assert list(vv.done_by_task(root)) == list(vv.TASKS)


# --------------------------------------------------------------------------- the frame


def test_the_frame_of_teacher_data_has_rank_K_and_reconstructs_the_inputs():
    cfg = _cfg()
    ds = _dataset(cfg)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    assert frame.rank == cfg.data.n_latents
    assert frame.residual < 1e-13
    # float32 data: its round-off singular values are not rank at float32's eps
    ds32 = _dataset(cfg, torch.float32)
    assert vv.data_frame(ds32.x.double(), torch.finfo(torch.float32).eps).rank == 3


def test_the_frame_reproduces_a_nets_kernel_and_outputs_on_train_and_held_out_points():
    cfg = _cfg("linear_variants_extensive_tiny", 3)
    ds = _dataset(cfg)
    net = _ensemble(cfg, ds.x.shape[1], ds.y.shape[1])
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    F, G = vv.net_on_frame(net, frame)
    H, out = net(ds.x)
    Phi = H[..., 0, :] @ H[..., 0, :].mT / net.N
    torch.testing.assert_close(
        vv.lift(frame, vv.frame_kernel(F, frame)), Phi, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(vv.predict(frame, G, ds.x), out, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(vv.rates_on(frame, F, ds.x), H[..., 0, :], rtol=1e-12, atol=1e-12)
    test = random_test_set(cfg.data, ds, 50).dataset
    torch.testing.assert_close(vv.predict(frame, G, test.x), net(test.x)[1], rtol=1e-12, atol=1e-12)
    vv.check_linear(net, ds.x, frame, G)  # passes


def test_a_nonlinear_or_mismatched_net_is_refused():
    cfg = _cfg()
    ds = _dataset(cfg)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    tanh_cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"phi": "tanh"})})
    with pytest.raises(ValueError, match="linear"):
        vv.net_on_frame(_ensemble(tanh_cfg, ds.x.shape[1], ds.y.shape[1]), frame)
    net = _ensemble(cfg, ds.x.shape[1], ds.y.shape[1])
    _, G = vv.net_on_frame(net, frame)
    with pytest.raises(ValueError, match="not linear"):
        vv.check_linear(net, ds.x, frame, G * 1.01)


def test_to_frame_reports_the_part_of_a_kernel_outside_the_frame():
    ds = _dataset(_cfg())
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    inside = ds.x @ ds.x.T
    assert vv.to_frame(frame, inside)[1] < 1e-13
    assert vv.to_frame(frame, inside + torch.eye(inside.shape[0]))[1] > 0.1


# --------------------------------------------------------------------------- 1. solved?


def test_the_debiased_square_distance_recovers_a_known_distance_and_its_spread():
    gen = torch.Generator().manual_seed(0)
    mu, target = torch.zeros(40), torch.zeros(40)
    mu[:4] = 0.3  # ||mu - target||^2 = 0.36
    sigma, B, reps = 0.5, 8, 2000
    chains = mu + sigma * torch.randn((reps, B, 40), generator=gen, dtype=F64)
    est = np.array([vv.debiased_square_distance(c, target) for c in chains])
    raw = ((chains.mean(1) - target) ** 2).sum(-1)
    assert abs(est[:, 0].mean() - 0.36) < 4 * est[:, 0].std() / math.sqrt(reps)
    assert raw.mean() == pytest.approx(0.36 + 40 * sigma**2 / B, rel=0.05)  # the bias removed
    # The jackknife SE is conservative where the noise dominates the distance (as here) ...
    assert est[:, 0].std() < np.median(est[:, 1]) < 1.5 * est[:, 0].std()
    # ... and accurate where the distance dominates.
    strong = (mu * 10) + sigma * torch.randn((reps, B, 40), generator=gen, dtype=F64)
    est = np.array([vv.debiased_square_distance(c, target) for c in strong])
    assert abs(est[:, 0].mean() - 36) < 4 * est[:, 0].std() / math.sqrt(reps)
    assert np.median(est[:, 1]) == pytest.approx(est[:, 0].std(), rel=0.15)
    with pytest.raises(ValueError, match="at least"):
        vv.debiased_square_distance(chains[0, :2], target)


def test_the_sample_mse_from_the_frame_gram_equals_the_direct_mse():
    cfg = _cfg("linear_variants_extensive_tiny", 1)
    ds = _dataset(cfg)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    G = torch.randn((4, 5, frame.rank, ds.y.shape[1]), dtype=F64)
    direct = ((vv.predict(frame, G, ds.x) - ds.y) ** 2).mean((-2, -1))
    torch.testing.assert_close(vv.sample_mse(frame, G, ds.x, ds.y), direct, rtol=1e-10, atol=1e-12)


def _summary(post_test, se=0.001):
    base = lv.Baseline(zero_train=0.3, zero_test=0.31, mean_train=0.3, mean_test=0.305)
    return vv.ErrorSummary(np.zeros((2, 2)), np.zeros((2, 2)), 0.0, 0.0, post_test, se, base)


def test_solved_means_the_posterior_mean_beats_the_training_mean_baseline():
    assert _summary(0.1).solved and _summary(0.1).margin_se == pytest.approx(205)
    assert not _summary(0.305).solved
    assert not _summary(0.4).solved and _summary(0.4).margin_se < 0


def test_the_posterior_mean_of_exact_chains_has_zero_error_and_of_zero_chains_the_zero_baseline():
    cfg = _cfg()
    ds = _dataset(cfg)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    # The teacher in the frame: y = x V G* with G* = pinv(X V) Y, exact for a linear teacher.
    G_star = torch.linalg.lstsq(ds.x @ frame.V, ds.y).solution
    G = G_star.expand(4, 3, *G_star.shape).clone()
    mse, _ = vv.posterior_mean_mse(frame, G, ds.x, ds.y)
    assert abs(mse) < 1e-20
    mse0, _ = vv.posterior_mean_mse(frame, torch.zeros_like(G), ds.x, ds.y)
    assert mse0 == pytest.approx(float((ds.y**2).mean()))


# --------------------------------------------------------------------------- 2. tuning


def _latents(P=2000, K=3, seed=0):
    gen = torch.Generator().manual_seed(seed)
    Z = 2 * torch.rand((P, K), generator=gen, dtype=F64) - 1
    return Z - Z.mean(0)


def test_latent_directions_recover_a_linear_units_tuning_exactly():
    Z = _latents()
    R = torch.randn((6, 3), dtype=F64)
    torch.testing.assert_close(vv.latent_directions(Z @ R.T, Z), R, rtol=1e-10, atol=1e-10)
    axis = torch.tensor([[2.0, 0, 0], [0, -1.0, 0], [1.0, 1.0, 1.0]], dtype=F64)
    torch.testing.assert_close(
        vv.axis_alignment(axis), torch.tensor([1.0, 1.0, 1 / math.sqrt(3)], dtype=F64)
    )


def test_block_contrast_of_a_block_matrix():
    labels = torch.tensor([0, 0, 1, 1])
    C = torch.tensor(
        [[1.0, 0.8, 0.1, 0.1], [0.8, 1.0, 0.1, 0.1], [0.1, 0.1, 1.0, 0.8], [0.1, 0.1, 0.8, 1.0]]
    )
    assert vv.block_contrast(C, labels) == pytest.approx(8.0)
    with pytest.raises(ValueError):
        vv.block_contrast(C, torch.zeros(4, dtype=torch.long))


def test_a_modular_population_scores_near_one_and_a_mixed_one_well_below_it():
    Z = _latents()
    modular_dirs = torch.eye(3, dtype=F64).repeat(10, 1)  # unit i reads latent i mod 3
    gen = torch.Generator().manual_seed(1)
    modular = Z @ modular_dirs.T + 1e-3 * torch.randn((Z.shape[0], 30), generator=gen, dtype=F64)
    mixed_dirs = torch.randn((30, 3), generator=gen, dtype=F64)
    mixed = Z @ mixed_dirs.T
    m = vv.chain_tuning(modular, Z)
    x = vv.chain_tuning(mixed, Z)
    assert m.report.mir_corrected > 0.9 and m.alignment.min() > 0.99
    np.testing.assert_array_equal(m.preferred, np.arange(30) % 3)
    assert m.mi_contrast > 5 and m.rate_contrast > 5
    # Random linear mixtures are far from modular, yet far above the shuffle chance level: the
    # MI of a unit is dominated by its largest component, so the prior's units (not shuffled
    # labels) are the reference for a linear network.
    assert x.report.mir_corrected < 0.8 and x.mi_contrast < m.mi_contrast / 2
    assert x.report.mir_corrected > x.report.mir_chance + 0.3
    # tuning_summary averages over chains
    summary = vv.tuning_summary([m, m, x])
    assert summary.mean["mir"] == pytest.approx((2 * m.report.mir + x.report.mir) / 3)
    rate, mi, order = vv.overlaps(modular, Z)
    assert rate.shape == mi.shape == (30, 30)
    assert sorted(order.tolist()) == list(range(30))
    assert (np.diff(m.preferred[order.numpy()]) >= 0).all()  # sorted by preferred latent


# --------------------------------------------------------------------------- 3. kernels


def test_span_groups_join_runs_of_small_relative_gaps():
    assert vv.span_groups([10.0, 9.9, 5.0, 1.0], 0.05) == [[0, 1], [2], [3]]
    assert vv.span_groups([10.0, 9.9, 9.8], 0.05) == [[0, 1, 2]]
    np.testing.assert_allclose(vv.relative_gaps([10.0, 5.0, 1.0]), [0.5, 0.8])


def test_a_rotation_inside_a_degenerate_span_keeps_the_pooled_alignment_at_one():
    Q, _ = torch.linalg.qr(torch.randn((20, 3), dtype=F64))
    c, s = math.cos(0.7), math.sin(0.7)
    R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]], dtype=F64)
    U_b = Q @ R
    np.testing.assert_allclose(vv.mode_alignment(Q, U_b), [c, c, 1.0], atol=1e-12)
    np.testing.assert_allclose(vv.span_alignment(Q, U_b, [[0, 1], [2]]), [1.0, 1.0], atol=1e-12)
    assert vv.span_alignment(Q, U_b, [[0], [1], [2]])[0] == pytest.approx(c**2)


def test_latent_loadings_of_a_normalised_latent_column_are_one_hot():
    Z = _latents(P=300)
    U = Z[:, [1]] / torch.linalg.vector_norm(Z[:, 1])
    loadings, in_span = vv.latent_loadings(U, Z)
    assert loadings[0, 1] == pytest.approx(1.0)
    assert abs(loadings[0, 0]) < 0.2 and in_span[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------- 5, 6. mean field


@pytest.mark.parametrize("index", [0, 1, 4, 5])
def test_on_orthonormal_tasks_the_commutator_is_zero_and_the_ansatz_is_the_general_solve(index):
    cfg = _cfg(index=index)  # float64 data: commuting to float64 round-off
    mf = vv.solve_meanfield(cfg, _dataset(cfg))
    assert mf.commutator < 1e-13
    for basis in ("xx", "yy"):
        assert mf.distance[basis].kernel.max() < 1e-8
        assert mf.distance[basis].predictor < 1e-8
    assert mf.gamma == pytest.approx(task_dims(cfg.data)[1] / cfg.net.N)


def test_on_the_gaussian_task_the_commutator_and_the_ansatz_distance_are_nonzero():
    cfg = _cfg(index=2)
    mf = vv.solve_meanfield(cfg, _dataset(cfg))
    assert mf.commutator > 1e-3
    assert mf.distance["xx"].kernel.max() > 1e-4


def test_the_mean_field_kernel_lies_in_the_data_frame():
    cfg = _cfg("linear_variants_extensive_tiny", 2)
    ds = _dataset(cfg)
    mf = vv.solve_meanfield(cfg, ds)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    assert vv.to_frame(frame, mf.general)[1] < 1e-10


def _reduction_about(target, prior, frame, B=8, S=20, sigma=0.05, seed=0):
    """Chains whose samples are target + symmetric noise in the frame."""
    gen = torch.Generator().manual_seed(seed)
    T, _ = vv.to_frame(frame, target)
    r = frame.rank
    noise = sigma * torch.randn((B, S, r, r), generator=gen, dtype=F64) * float(T.norm())
    phi = T + 0.5 * (noise + noise.mT)
    G = torch.zeros((B, S, r, 1), dtype=F64)
    F = torch.zeros((B, r, 4), dtype=F64)
    return vv.Reduction(frame, np.arange(S), phi, G, F, F, G[:, 0])


def test_chains_drawn_about_a_kernel_agree_with_it_within_their_noise():
    cfg = _cfg()
    ds = _dataset(cfg)
    mf = vv.solve_meanfield(cfg, ds)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    agree = vv.kernel_agreement(
        _reduction_about(mf.general, mf.prior, frame), mf.general, mf.prior, 0.1
    )
    assert agree.target_outside < 1e-10
    assert agree.distance_raw == pytest.approx(agree.noise, rel=0.5)  # all of it noise
    assert agree.distance < 3 * agree.noise
    mean, se = agree.trace
    assert abs(mean - agree.trace_target) < 4 * se
    for (m, s), t in zip(agree.group_trace, agree.group_trace_target):
        assert abs(m - t) < 4 * s
    assert sum(len(g) for g in agree.groups) == frame.rank


def test_chains_at_the_prior_are_one_learned_part_from_the_mean_field():
    cfg = _cfg()
    ds = _dataset(cfg)
    mf = vv.solve_meanfield(cfg, ds)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    red = _reduction_about(mf.prior, mf.prior, frame, sigma=1e-6)
    agree = vv.kernel_agreement(red, mf.general, mf.prior, 0.1)
    assert agree.of_learned == pytest.approx(1.0, rel=1e-3)
    assert agree.trace[0] == pytest.approx(agree.trace_prior, rel=1e-4)


def test_chain_modes_label_degenerate_spans_but_pool_them_to_one():
    Q, _ = torch.linalg.qr(torch.randn((12, 3), dtype=F64))
    frame = vv.Frame(Q, torch.ones(3, dtype=F64), torch.eye(3, dtype=F64)[:, :3], 0.0)
    ref = Q @ torch.diag(torch.tensor([1.0, 0.999, 0.3], dtype=F64)) @ Q.T
    # chains: rotated inside the near-degenerate top pair by different angles
    phis = []
    for angle in (0.3, 1.0, 2.0):
        c, s = math.cos(angle), math.sin(angle)
        R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1.0]], dtype=F64)
        phis.append(R @ torch.diag(torch.tensor([1.0, 0.98, 0.3], dtype=F64)) @ R.T)
    phi = torch.stack(phis)[:, None]
    red = vv.Reduction(
        frame, np.arange(1), phi, phi[..., :1], phi[:, 0], phi[:, 0], phi[:, 0, :, :1]
    )
    modes = vv.chain_modes(red, ref, 0.05)
    assert modes.groups == [[0, 1], [2]]
    np.testing.assert_allclose(modes.pooled, 1.0, atol=1e-10)
    assert modes.labelled[:, 0].min() < 0.9  # labels are chain-specific
    np.testing.assert_allclose(modes.labelled[:, 2], 1.0, atol=1e-10)


# --------------------------------------------------------------------------- the tiny runs


@pytest.fixture
def finite_root(linear_variants_finite_tiny_root, tmp_path):
    copy = tmp_path / "lv"
    shutil.copytree(linear_variants_finite_tiny_root, copy)
    return copy


@pytest.fixture
def extensive_root(linear_variants_extensive_tiny_root, tmp_path):
    copy = tmp_path / "lv"
    shutil.copytree(linear_variants_extensive_tiny_root, copy)
    return copy


def test_the_reduction_agrees_with_the_large_data_views_independent_observables(extensive_root):
    """large_data_view reads large_data experiments only: the extensive preset is one."""
    for setting in vv.variant_settings(extensive_root):
        red = vv.setting_reduction(setting)
        data = vv.setting_data(setting, 128)  # the held-out set of large_data_view's spec
        obs = lv.sample_observables(extensive_root, setting.index)
        errors = vv.error_summary(red, data)
        np.testing.assert_allclose(errors.single_train, obs.observables["mse"], rtol=1e-9)
        np.testing.assert_allclose(errors.single_test, obs.observables["test_mse"], rtol=1e-9)
        trace = torch.diagonal(red.phi, dim1=-2, dim2=-1).sum(-1) / setting.P
        np.testing.assert_allclose(trace.numpy(), obs.observables["phi_trace"], rtol=1e-9)
        eigs = torch.linalg.eigvalsh(red.phi).flip(-1)
        np.testing.assert_allclose(
            eigs.numpy(), obs.observables["phi_top_eigs"], rtol=1e-8, atol=1e-12
        )
        assert red.frame.rank == 3 and red.B == setting.cfg.net.B


def test_the_reduction_is_cached_under_the_settings_analysis_directory(finite_root, monkeypatch):
    setting = vv.variant_settings(finite_root)[0]
    first = vv.setting_reduction(setting)
    path = cache_paths(setting.base.directory).analysis / vv.CACHE_FILE
    assert path.exists()

    def boom(*_args):
        raise AssertionError("recomputed")

    monkeypatch.setattr(vv, "_compute_reduction", boom)
    again = vv.setting_reduction(setting)
    torch.testing.assert_close(again.phi, first.phi)
    torch.testing.assert_close(again.frame.V, first.frame.V)
    monkeypatch.setattr(vv, "VIEW_DEFINITION", vv.VIEW_DEFINITION + 1)
    with pytest.raises(StaleCacheError):
        vv.setting_reduction(setting)


def test_an_unfinished_setting_is_refused(finite_root):
    setting = vv.variant_settings(finite_root)[1]
    (setting.base.directory / "train" / "final.pt").unlink()
    setting = vv.variant_settings(finite_root)[1]
    with pytest.raises(lv.UnfinishedSettingError):
        vv.setting_reduction(setting)


def test_every_section_runs_on_a_tiny_setting_of_each_regime(
    linear_variants_finite_tiny_root, linear_variants_extensive_tiny_root, tmp_path
):
    for name, source in (
        ("f", linear_variants_finite_tiny_root),
        ("e", linear_variants_extensive_tiny_root),
    ):
        root = tmp_path / name
        shutil.copytree(source, root)
        for setting in vv.variant_settings(root):
            red = vv.setting_reduction(setting)
            data = vv.setting_data(setting, 256)
            errors = vv.error_summary(red, data)
            assert errors.single_test.shape == (4, 3)
            assert vv.example_predictions(red, data).f_test.shape == (4, 256, setting.cfg.data.D_in)
            tuning = vv.setting_tuning(red, data.test)
            prior = vv.setting_tuning(red, data.test, "init")
            assert len(tuning) == len(prior) == 4
            mf = vv.setting_meanfield(setting)
            kernels = vv.setting_kernels(red, data, mf.general)
            assert kernels.Phi.shape == (setting.P, setting.P)
            agree = vv.kernel_agreement(red, mf.general, mf.prior, 0.1)
            assert agree.target_outside < 1e-8
            vv.chain_modes(red, mf.general, 0.1)
            vv.predictor_agreement(red, mf.predictor)
            if setting.task != "(ii)":
                assert mf.distance["xx"].kernel.max() < 1e-8  # float64 tiny data


def test_the_mean_field_is_solved_on_every_training_point_whatever_exp_json_records(finite_root):
    """Experiments initialised before the exact solve took all points record n_points = 100."""
    import json

    path = finite_root / "exp.json"
    exp = json.loads(path.read_text())
    exp.setdefault("meanfield", {})["n_points"] = 20
    path.write_text(json.dumps(exp))
    setting = vv.variant_settings(finite_root)[0]
    assert setting.cfg.meanfield.n_points == 20
    mf = vv.setting_meanfield(setting)
    assert mf.general.shape == (setting.P, setting.P)


def test_kernel_agreement_refuses_kernels_on_a_subset_of_the_points():
    ds = _dataset(_cfg())
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    red = _reduction_about(ds.x @ ds.x.T, ds.x @ ds.x.T, frame)
    small = torch.eye(10, dtype=F64)
    with pytest.raises(ValueError, match="training points"):
        vv.kernel_agreement(red, small, small, 0.1)


def test_the_mean_field_commutator_is_that_of_the_data_spectra():
    """Regression: it was once taken of Φ0 Φ0ᵀ instead of XXᵀ, which squares XXᵀ."""
    from fct.large_data import data_spectra

    cfg = _cfg(index=2)
    ds = _dataset(cfg)
    expected = data_spectra(ds.x, ds.y).commutator_size
    assert vv.commutator_size(ds.x, ds.y) == pytest.approx(expected, rel=1e-10)
    assert vv.solve_meanfield(cfg, ds).commutator == pytest.approx(expected, rel=1e-10)


def test_samples_at_the_general_solve_are_closer_to_it_than_to_the_ansatz_on_the_gaussian_task():
    cfg = _cfg(index=2)
    ds = _dataset(cfg)
    mf = vv.solve_meanfield(cfg, ds)
    frame = vv.data_frame(ds.x, torch.finfo(F64).eps)
    red = _reduction_about(mf.general, mf.prior, frame, sigma=1e-4)
    general = vv.kernel_agreement(red, mf.general, mf.prior, 0.1)
    ansatz = vv.kernel_agreement(red, mf.ansatz["xx"], mf.prior, 0.1)
    assert general.distance < 1e-3 < ansatz.distance
    assert ansatz.distance_raw == pytest.approx(
        float(torch.linalg.matrix_norm(mf.general - mf.ansatz["xx"]))
        / float(torch.linalg.matrix_norm(mf.ansatz["xx"])),
        rel=0.05,
    )
