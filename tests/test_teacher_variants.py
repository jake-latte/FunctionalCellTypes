"""The linear teacher's `center` and `orthonormal_scale` options: exact centring on the training
mean, orthonormal maps scaled to the Gaussian teacher's feature variance, their hashing, and the
linear theory's treatment of scaled maps."""

import dataclasses
import hashlib
import json

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from fct import linear_theory as lt
from fct.config import Config, DataConfig, load_config
from fct.data import make_dataset
from fct.exp import ExpConfig, exp_text, expand, preset, setting_config
from fct.spectrum import latent_basis
from fct.tasks import latent_lattice_dataset, resample
from tests.hash_helpers import drop_omitted_at_default
from tests.pinned_runs import LEGACY_CONFIG_FILE
from tests.test_linear_theory import SIG2, SMOKE, ring_config, with_field

CPU, F64 = torch.device("cpu"), torch.float64


def _cfg(**kw) -> DataConfig:
    base = {"task": "linear_teacher", "P": 64, "D_in": 12, "n_latents": 3, "seed": 5}
    return DataConfig(**{**base, **kw})


def _make(**kw):
    return make_dataset(_cfg(**kw), CPU, F64)


def _z(ds) -> torch.Tensor:
    return torch.stack([ds.factors[f"z{i}"] for i in range(len(ds.factors))], dim=1)


# --- defaults ------------------------------------------------------------------------------


def test_defaults_carry_no_extra_payload():
    assert set(_make(teacher="orthonormal").extras) == {"W_X", "W_Y"}


def test_the_uncentred_theory_is_bitwise_the_mean_direction_frame_and_unit_weights():
    """Uncentred, unit scale: U and s2 are `latent_basis`'s, sx2 = k0 s2 / m and sy2 = s2 / k1
    with no scale factor, so the weights and the spectra d are bitwise those of the formulae
    that predate the options (the scale is read from the config, not estimated from the maps)."""
    cfg, ds = _theory_case("unit")
    tp = lt.theory_parameters(cfg, ds)
    basis = latent_basis(ds.factors)
    assert np.array_equal(tp.U, basis.U.numpy()) and np.array_equal(tp.s2, basis.s2.numpy())
    assert np.array_equal(tp.sx2, tp.k0 * tp.s2 / tp.m)
    assert np.array_equal(tp.sy2, tp.s2 / tp.k1)
    pred = lt.predicted_spectra(cfg, ds)
    for k in range(SMOKE["K"]):
        mode = lt.solve_mode(tp.lam, tp.k0 * tp.s2[k] / tp.m, tp.s2[k] / tp.k1, 0.0, tp.r, tp.delta)
        assert np.array_equal(pred.d[k], mode.d) and pred.c[k] == mode.c


# --- centring ------------------------------------------------------------------------------


@pytest.mark.parametrize("teacher", ["gaussian", "orthonormal"])
def test_center_gives_zero_mean_latents_inputs_and_outputs(teacher):
    ds = _make(teacher=teacher, center=True, latent_min=0.0, latent_max=1.0)
    assert _z(ds).mean(0).abs().max() < 1e-12
    assert ds.x.mean(0).abs().max() < 1e-12
    assert ds.y.mean(0).abs().max() < 1e-12


def test_center_subtracts_the_sample_mean_and_nothing_else():
    raw = _make(latent_min=0.0, latent_max=1.0)
    ds = _make(latent_min=0.0, latent_max=1.0, center=True)
    mean = _z(raw).mean(0)
    torch.testing.assert_close(_z(ds), _z(raw) - mean, atol=1e-14, rtol=0)
    torch.testing.assert_close(ds.extras["z_mean"], mean, atol=1e-14, rtol=0)
    for key in ("W_X", "W_Y"):
        assert torch.equal(ds.extras[key], raw.extras[key])


def test_held_out_points_subtract_the_training_mean():
    cfg = _cfg(latent_min=0.0, latent_max=1.0, center=True)
    raw_cfg = cfg.model_copy(update={"center": False})
    train, raw_train = make_dataset(cfg, CPU, F64), make_dataset(raw_cfg, CPU, F64)
    test = resample(cfg, train, seed=99, device=CPU, dtype=F64)
    raw_test = resample(raw_cfg, raw_train, seed=99, device=CPU, dtype=F64)
    mean = _z(raw_train).mean(0)  # the TRAINING mean, not the held-out sample's
    assert (_z(raw_test).mean(0) - mean).abs().max() > 1e-3
    torch.testing.assert_close(_z(test), _z(raw_test) - mean, atol=1e-14, rtol=0)
    w_x, w_y = train.extras["W_X"], train.extras["W_Y"]
    torch.testing.assert_close(test.x, raw_test.x - mean @ w_x.T, atol=1e-13, rtol=0)
    torch.testing.assert_close(test.y, raw_test.y - mean @ w_y.T, atol=1e-13, rtol=0)


def test_lattice_points_subtract_the_training_mean():
    cfg = _cfg(latent_min=0.0, latent_max=1.0, center=True)
    raw_cfg = cfg.model_copy(update={"center": False})
    train, raw_train = make_dataset(cfg, CPU, F64), make_dataset(raw_cfg, CPU, F64)
    lattice = latent_lattice_dataset(cfg, train)
    raw_lattice = latent_lattice_dataset(raw_cfg, raw_train)
    mean = _z(raw_train).mean(0)
    torch.testing.assert_close(_z(lattice), _z(raw_lattice) - mean, atol=1e-14, rtol=0)
    expected_x = raw_lattice.x - mean @ train.extras["W_X"].T
    torch.testing.assert_close(lattice.x, expected_x, atol=1e-13, rtol=0)


# --- variance-matched orthonormal maps -----------------------------------------------------


@pytest.mark.parametrize("key", ["W_X", "W_Y"])
def test_variance_matched_gram_is_d_over_k_identity(key):
    ds = _make(D_in=12, teacher="orthonormal", orthonormal_scale="variance_matched")
    w = ds.extras[key]
    assert (w.T @ w - (12 / 3) * torch.eye(3, dtype=F64)).abs().max() < 1e-12


def test_variance_matched_maps_are_the_unit_maps_times_sqrt_d_over_k():
    unit = _make(teacher="orthonormal")
    scaled = _make(teacher="orthonormal", orthonormal_scale="variance_matched")
    for key in ("W_X", "W_Y"):
        torch.testing.assert_close(scaled.extras[key], unit.extras[key] * 2.0, atol=1e-13, rtol=0)


def test_feature_variance_matches_the_gaussian_teacher_at_d_1024():
    """Mean over features of the sample second moment of x. With S = Z^T Z / P (K x K), it is
    (1/D) sum_i w_i^T S w_i over the rows w_i of W_X. For the variance-matched map W^T W = (D/K) I
    makes it exactly tr(S) / K. For a Gaussian map each w_i^T S w_i has mean tr(S) / K and
    variance 2 tr(S^2) / K^2 (w_i ~ N(0, I/K)), independent over rows, so the mean over D rows has
    sd sqrt(2 tr(S^2) / (K^2 D)); the checks allow 4 sd."""
    D, K = 1024, 3
    kw = {"P": 4096, "D_in": D, "n_latents": K, "latent_min": -1.0, "latent_max": 1.0}
    gauss = _make(**kw)
    matched = _make(**kw, teacher="orthonormal", orthonormal_scale="variance_matched")
    unit = _make(**kw, teacher="orthonormal")
    z = _z(gauss)
    S = z.T @ z / z.shape[0]
    expected = torch.trace(S).item() / K
    sd = float((2 * torch.trace(S @ S) / (K**2 * D)) ** 0.5)

    def mean_sq(ds) -> float:
        return (ds.x**2).mean().item()

    assert mean_sq(matched) == pytest.approx(expected, rel=1e-10)
    assert abs(mean_sq(gauss) - expected) < 4 * sd
    assert abs(mean_sq(matched) - mean_sq(gauss)) < 4 * sd
    assert mean_sq(unit) == pytest.approx(expected * K / D, rel=1e-10)  # the factor K / D removed


def test_variance_matched_is_refused_with_a_gaussian_teacher():
    with pytest.raises(ValidationError, match="orthonormal_scale.*orthonormal"):
        _cfg(teacher="gaussian", orthonormal_scale="variance_matched")


def test_an_unknown_scale_is_rejected_naming_the_field():
    with pytest.raises(ValidationError, match="orthonormal_scale"):
        _cfg(teacher="orthonormal", orthonormal_scale="big")


# --- the commutator of the Gram matrices ----------------------------------------------------


def _relative_commutator(ds) -> float:
    xx, yy = ds.x @ ds.x.T, ds.y @ ds.y.T
    return ((xx @ yy - yy @ xx).abs().max() / (xx.norm() * yy.norm())).item()


@pytest.mark.parametrize("scale", ["unit", "variance_matched"])
@pytest.mark.parametrize("center", [False, True])
def test_orthonormal_gram_matrices_commute(scale, center):
    ds = _make(teacher="orthonormal", orthonormal_scale=scale, center=center)
    assert _relative_commutator(ds) < 1e-14  # XX^T = c_X ZZ^T and YY^T = c_Y ZZ^T: rounding only


def test_gaussian_gram_matrices_do_not_commute():
    assert _relative_commutator(_make(teacher="gaussian")) > 1e-4


# --- hashing --------------------------------------------------------------------------------

NEW_FIELDS = ("center", "orthonormal_scale")
HASHED_SECTIONS = [("data",), ("data", "net", "train"), ("data", "net", "train", "meanfield")]


def _data_hash_without_new_fields(cfg: Config) -> str:
    hashed = cfg.model_dump(include={"data", "dtype"})
    for name in NEW_FIELDS:
        del hashed["data"][name]
    if cfg.data.teacher == "gaussian":  # hashed only when orthonormal
        del hashed["data"]["teacher"]
    drop_omitted_at_default(cfg, hashed, keep=("teacher", "orthonormal_scale", "center"))
    return hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:12]


def _with_data(cfg: Config, **fields) -> Config:
    dump = cfg.model_dump()
    return Config.model_validate({**dump, "data": {**dump["data"], **fields}})


def test_the_new_fields_at_their_defaults_do_not_enter_the_hash():
    cfg = load_config(LEGACY_CONFIG_FILE)
    assert cfg.section_hash("data") == _data_hash_without_new_fields(cfg)
    ortho = _with_data(cfg, teacher="orthonormal")
    assert ortho.section_hash("data") == _data_hash_without_new_fields(ortho)


@pytest.mark.parametrize("sections", HASHED_SECTIONS)
@pytest.mark.parametrize(
    "fields",
    [{"center": True}, {"teacher": "orthonormal", "orthonormal_scale": "variance_matched"}],
)
def test_a_non_default_value_moves_every_hash_holding_the_data(sections, fields):
    cfg = load_config(LEGACY_CONFIG_FILE)
    base = _with_data(cfg, teacher=fields.get("teacher", "gaussian"))
    assert _with_data(cfg, **fields).section_hash(*sections) != base.section_hash(*sections)


def test_the_two_options_have_distinct_hashes():
    cfg = load_config(LEGACY_CONFIG_FILE)
    variants = [
        {},
        {"center": True},
        {"orthonormal_scale": "variance_matched"},
        {"center": True, "orthonormal_scale": "variance_matched"},
    ]
    hashes = {_with_data(cfg, teacher="orthonormal", **v).section_hash("data") for v in variants}
    assert len(hashes) == 4


def test_the_new_fields_do_not_enter_hashes_without_the_data():
    cfg = load_config(LEGACY_CONFIG_FILE)
    var = _with_data(cfg, teacher="orthonormal", orthonormal_scale="variance_matched", center=True)
    for sections in [("net",), ("train",), ("meanfield",), ("net", "train")]:
        assert var.section_hash(*sections) == cfg.section_hash(*sections)


# --- experiments ----------------------------------------------------------------------------


def _exp_with(name: str, monitor_kind: str | None = None, **teacher_fields) -> ExpConfig:
    dump = preset(name).model_dump()
    dump["linear_teacher"].update(teacher_fields)
    if monitor_kind is not None:
        dump["monitor_kind"] = monitor_kind
    return ExpConfig.model_validate(dump)


def test_exp_json_omits_the_fields_at_their_defaults():
    text = exp_text(preset("linear_ring_tiny"))
    assert "center" not in text and "orthonormal_scale" not in text


def test_exp_options_reach_every_setting_and_round_trip():
    # The spectrum monitor needs a mean direction that centred latents lack (next test).
    exp = _exp_with("linear_ring_tiny", "mir", center=True, orthonormal_scale="variance_matched")
    text = exp_text(exp)
    assert '"center": true' in text and '"variance_matched"' in text
    assert ExpConfig.model_validate_json(text) == exp
    for setting in expand(exp):
        data = setting_config(exp, setting).data
        assert data.center and data.orthonormal_scale == "variance_matched"


def test_exp_refuses_centred_latents_under_the_spectrum_monitor():
    with pytest.raises(ValidationError, match="mean direction"):
        _exp_with("linear_ring_tiny", center=True)


def test_exp_refuses_variance_matched_with_a_gaussian_teacher():
    with pytest.raises(ValidationError, match="orthonormal_scale.*orthonormal"):
        _exp_with("spatial_tiny", orthonormal_scale="variance_matched")


# --- the linear theory ----------------------------------------------------------------------


def _theory_case(scale: str, center: bool = False, teacher: str = "orthonormal"):
    cfg = with_field(ring_config(**SMOKE, beta=0.25, r=0.5), "data.orthonormal_scale", scale)
    cfg = with_field(cfg, "data.center", center)
    cfg = with_field(cfg, "data.teacher", teacher)
    return cfg, make_dataset(cfg.data, CPU, F64)


def test_theory_carries_the_map_scale_into_sx2_and_sy2():
    """XX^T = c_X ZZ^T and YY^T = c_Y ZZ^T for W^T W = c I, so sX2 = k0 c_X s2 / m and
    sY2 = c_Y s2 / k1, with c = D / K for the variance-matched maps."""
    tp = lt.theory_parameters(*_theory_case("variance_matched"))
    unit = lt.theory_parameters(*_theory_case("unit"))
    c = SMOKE["m"] / SMOKE["K"]
    np.testing.assert_allclose(tp.sx2, c * unit.sx2, rtol=1e-12)
    np.testing.assert_allclose(tp.sy2, c * unit.sy2, rtol=1e-12)
    np.testing.assert_allclose(tp.s2, unit.s2, rtol=1e-12)  # Z is the same


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("scale", ["unit", "variance_matched"])
def test_prediction_matches_the_ansatz_free_kernel_mode_by_mode(scale, center):
    """The ansatz-free kernel uses the actual Gram matrices, so it is the reference the per-mode
    solution with the scale carried in must reproduce: in the theory's own frame U the kernel is
    diagonal (off-diagonal ~ 0), its k-th eigenvalue is the k-th mode's c (unsorted), and the
    spectrum d rebuilt from that eigenvalue is the mode's d."""
    cfg, ds = _theory_case(scale, center)
    pred = lt.predicted_spectra(cfg, ds, sig2=SIG2)
    C = lt.ansatz_free_kernel(cfg, ds, sig2=SIG2)
    rot = pred.U.T @ C @ pred.U
    np.testing.assert_allclose(rot - np.diag(np.diag(rot)), 0, atol=1e-9 * np.abs(rot).max())
    np.testing.assert_allclose(np.diag(rot), pred.c, rtol=1e-8)
    tp = pred.params
    for k in range(SMOKE["K"]):
        pi = lt.prior_shrunk_variance(tp.lam, tp.sx2[k], tp.sig2, tp.r)
        c = rot[k, k]
        d = pi * c**2 / (c**2 - tp.sy2[k] * tp.lam * pi)
        np.testing.assert_allclose(d, pred.d[k], rtol=1e-7)
    unit = lt.predicted_spectra(*_theory_case("unit", center), sig2=SIG2)
    if scale == "variance_matched":
        assert not np.allclose(pred.d, unit.d, rtol=1e-2)  # the scale matters


def test_a_centred_frame_is_the_eigenbasis_of_the_data_gram():
    """Centred latents have no mean direction, so the frame is the eigenbasis of XX^T (equal to
    that of ZZ^T): U^T XX^T U is diagonal and the squared singular values are Z's, descending."""
    cfg, ds = _theory_case("variance_matched", center=True)
    tp = lt.theory_parameters(cfg, ds)
    XX = (ds.x @ ds.x.T).numpy()
    rot = tp.U.T @ XX @ tp.U
    np.testing.assert_allclose(rot - np.diag(np.diag(rot)), 0, atol=1e-10 * np.abs(rot).max())
    np.testing.assert_allclose(np.diag(rot), SMOKE["m"] / SMOKE["K"] * tp.s2, rtol=1e-10)
    assert np.all(np.diff(tp.s2) <= 0)
    np.testing.assert_allclose(tp.U.T @ tp.U, np.eye(SMOKE["K"]), atol=1e-12)


def test_the_uncentred_frame_is_still_the_mean_direction_frame():
    cfg, ds = _theory_case("unit")
    tp = lt.theory_parameters(cfg, ds)
    assert (tp.U.sum(axis=0) >= 0).all()  # 1^T u_k >= 0, latent_basis's signing


def test_a_centred_gaussian_teacher_is_still_refused_by_the_per_mode_theory():
    cfg, ds = _theory_case("unit", center=True, teacher="gaussian")
    with pytest.raises(ValueError, match=r'data.teacher="orthonormal".*deviates by \d'):
        lt.theory_parameters(cfg, ds)


def test_a_centred_config_with_uncentred_latents_is_refused():
    cfg, _ = _theory_case("unit", center=True)
    _, uncentred = _theory_case("unit", center=False)
    with pytest.raises(ValueError, match="center"):
        lt.theory_parameters(cfg, uncentred)


def test_degenerate_centred_latents_are_refused_not_framed_arbitrarily():
    """Equal singular values leave the frame arbitrary within their span: raise."""
    cfg, ds = _theory_case("unit", center=True)
    u, _, vt = np.linalg.svd(_z(ds).numpy(), full_matrices=False)
    z = u @ vt  # all singular values equal 1; still zero-mean (u is orthogonal to 1)
    w_x, w_y = ds.extras["W_X"].numpy(), ds.extras["W_Y"].numpy()
    factors = {f"z{i}": torch.from_numpy(z[:, i].copy()) for i in range(SMOKE["K"])}
    iso = dataclasses.replace(
        ds, x=torch.from_numpy(z @ w_x.T), y=torch.from_numpy(z @ w_y.T), factors=factors
    )
    with pytest.raises(ValueError, match="degenerate"):
        lt.theory_parameters(cfg, iso)


def test_a_gaussian_teacher_is_still_refused_by_the_per_mode_theory():
    cfg = with_field(ring_config(**SMOKE, beta=0.25), "data.teacher", "gaussian")
    ds = make_dataset(cfg.data, CPU, F64)
    with pytest.raises(ValueError, match=r'data.teacher="orthonormal".*deviates by \d'):
        lt.theory_parameters(cfg, ds)


def test_maps_that_disagree_with_the_configured_scale_are_refused():
    """The scale is the config's (1 or D / K); the maps are verified against it, so variance-
    matched maps under a config that says unit are refused, not silently accepted."""
    cfg, _ = _theory_case("unit")
    _, scaled = _theory_case("variance_matched")
    with pytest.raises(ValueError, match="orthonormal_scale"):
        lt.theory_parameters(cfg, scaled)


def test_the_centred_gaussian_refusal_names_centring():
    cfg, ds = _theory_case("unit", center=True, teacher="gaussian")
    with pytest.raises(ValueError, match="centr"):
        lt.theory_parameters(cfg, ds)


def test_the_prediction_reports_the_smallest_relative_singular_value_gap():
    for center in (False, True):
        cfg, ds = _theory_case("unit", center)
        pred = lt.predicted_spectra(cfg, ds)
        s = np.sqrt(pred.s2)
        np.testing.assert_allclose(pred.min_rel_gap, np.min((s[:-1] - s[1:]) / s[:-1]), rtol=1e-12)


def test_a_centred_frame_has_its_largest_latent_loading_positive():
    """The sign convention of the centred frame: in each mode the latent with the largest
    |<z_i, u_k>| has a positive overlap."""
    cfg, ds = _theory_case("variance_matched", center=True)
    tp = lt.theory_parameters(cfg, ds)
    overlap = _z(ds).numpy().T @ tp.U  # (K latents, K modes)
    top = overlap[np.abs(overlap).argmax(axis=0), np.arange(SMOKE["K"])]
    assert (top > 0).all()


def test_a_centred_frame_is_computed_from_x_and_agrees_with_z():
    """The frame comes from X (the eigenbasis of XX^T); for orthonormal maps it is also Z's."""
    cfg, ds = _theory_case("variance_matched", center=True)
    tp = lt.theory_parameters(cfg, ds)
    u_z, s_z, _ = np.linalg.svd(_z(ds).numpy(), full_matrices=False)
    np.testing.assert_allclose(np.abs(tp.U.T @ u_z), np.eye(SMOKE["K"]), atol=1e-9)
    np.testing.assert_allclose(tp.s2, s_z**2, rtol=1e-10)


def test_a_centred_latent_count_up_to_p_minus_one_is_framed():
    """Centred Z can have rank P - 1, so K = P - 1 is allowed."""
    cfg = with_field(ring_config(N=16, ell=2.0, P=6, m=8, K=5, beta=0.25), "data.center", True)
    ds = make_dataset(cfg.data, CPU, F64)
    assert lt.theory_parameters(cfg, ds).U.shape == (6, 5)


# --- the measurement side -------------------------------------------------------------------


def _centred_ring_law(**fields):
    from fct import linear_ring as lr

    dump = preset("linear_ring_tiny").model_dump()
    dump["linear_teacher"].update({"center": True, **fields})
    dump["monitor_kind"] = "mir"  # the spectrum monitor needs a mean direction
    return lr.predicted_law(ExpConfig.model_validate(dump), 3), lr


def test_a_centred_ring_law_uses_the_theorys_frame():
    law, _ = _centred_ring_law()
    pred = lt.predicted_spectra(law.cfg, law.dataset)
    np.testing.assert_array_equal(law.U.numpy(), pred.U)


def test_centred_angle_marks_are_refused_naming_the_view_item():
    law, lr = _centred_ring_law(n_latents=3)
    with pytest.raises(ValueError, match="centred.*linear-variants-view"):
        lr.angle_marks(law)


def test_a_centred_final_measurement_runs_with_the_angles_unavailable():
    """measure_final on a centred K = 3 law: every part but the angles is measured; the angles
    are None (unavailable), as at any K other than 3."""
    law, lr = _centred_ring_law(n_latents=3)
    B = 4
    gen = torch.Generator().manual_seed(0)
    spectra = torch.cat([law.D, torch.full((1, law.D.shape[1]), law.null_floor)])
    final = spectra[None] * (1 + 0.1 * torch.rand(B, *spectra.shape, generator=gen, dtype=F64))
    measured = lr.measure_final(law, final)
    assert measured.angles is None and measured.B == B
