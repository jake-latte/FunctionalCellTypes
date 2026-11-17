"""Per-latent uniform bounds of the linear teacher: `latent_min` / `latent_max` as a float or a
list of n_latents floats, in DataConfig, in the experiment's linear_teacher block, and in every
reader of the bounds."""

import json

import pytest
import torch

from fct.config import Config, DataConfig, load_config, save_config
from fct.data import make_dataset
from fct.exp import ExpConfig, expand, preset, setting_config, with_axes
from fct.phase_view import random_test_set
from fct.tasks import latent_lattice_dataset

CPU, F64 = torch.device("cpu"), torch.float64

# Config.section_hash("data") of the default config and of one with latent_min=0.0,
# latent_max=2.5, computed before per-latent bounds existed: scalar bounds must keep them.
PINNED_DEFAULT_DATA_HASH = "292f74b412b0"
PINNED_SCALAR_DATA_HASH = "d2ff861ddcbe"

LO, HI = [-2.0, 0.0, 1.0], [2.0, 0.5, 4.0]


def _cfg(**kw) -> DataConfig:
    return DataConfig(task="linear_teacher", **{"P": 50, "D_in": 6, "n_latents": 3, **kw})


def _latents(ds, k: int) -> torch.Tensor:
    return torch.stack([ds.factors[f"z{i}"] for i in range(k)], dim=1)


# --- scalar bounds are unchanged -----------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "seed, lo, hi", [(0, -1.0, 1.0), (3, 0.0, 1.0), (7, -0.3, 2.5), (11, 4.0, 4.5)]
)
def test_scalar_bounds_draw_bitwise_the_old_formula(seed, lo, hi, dtype):
    cfg = _cfg(seed=seed, latent_min=lo, latent_max=hi)
    ds = make_dataset(cfg, CPU, dtype)
    gen = torch.Generator().manual_seed(seed)
    z = lo + (hi - lo) * torch.rand((50, 3), dtype=dtype, generator=gen)
    w_x = torch.randn((6, 3), dtype=dtype, generator=gen) / 3**0.5
    w_y = torch.randn((6, 3), dtype=dtype, generator=gen) / 3**0.5
    assert torch.equal(_latents(ds, 3), z)
    assert torch.equal(ds.extras["W_X"], w_x) and torch.equal(ds.extras["W_Y"], w_y)


def test_scalar_bounds_dump_as_floats_and_keep_their_data_hash():
    cfg = Config(data=DataConfig(task="linear_teacher", latent_min=0.0, latent_max=2.5))
    dump = cfg.data.model_dump()
    assert dump["latent_min"] == 0.0 and dump["latent_max"] == 2.5
    assert not isinstance(dump["latent_min"], list)
    assert Config().section_hash("data") == PINNED_DEFAULT_DATA_HASH
    assert cfg.section_hash("data") == PINNED_SCALAR_DATA_HASH


# --- list bounds ---------------------------------------------------------------------------


def test_each_latent_lies_in_its_own_interval_with_the_uniform_moments():
    P = 40_000
    ds = make_dataset(_cfg(P=P, latent_min=LO, latent_max=HI), CPU, F64)
    z = _latents(ds, 3)
    for i, (lo, hi) in enumerate(zip(LO, HI)):
        col = z[:, i]
        assert col.min() >= lo and col.max() <= hi, i
        var = (hi - lo) ** 2 / 12
        se_mean = (var / P) ** 0.5
        se_var = var * (0.8 / P) ** 0.5  # sd of the sample variance of a uniform: var*sqrt(0.8/P)
        assert abs(col.mean().item() - (lo + hi) / 2) < 5 * se_mean, i
        assert abs(col.var().item() - var) < 5 * se_var, i


def test_mixed_scalar_and_list_bounds_broadcast():
    ds = make_dataset(_cfg(P=2000, latent_min=-1.0, latent_max=HI), CPU, F64)
    z = _latents(ds, 3)
    assert (z >= -1.0).all()
    assert (z.max(dim=0).values <= torch.tensor(HI, dtype=F64)).all()
    assert z[:, 1].max() < 0.5 and z[:, 2].max() > 3.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_list_of_equal_scalars_draws_the_scalar_dataset_bitwise(dtype):
    a = make_dataset(_cfg(latent_min=-1.0, latent_max=1.0), CPU, dtype)
    b = make_dataset(_cfg(latent_min=[-1.0] * 3, latent_max=[1.0] * 3), CPU, dtype)
    assert torch.equal(_latents(a, 3), _latents(b, 3))
    assert torch.equal(a.extras["W_X"], b.extras["W_X"])


def test_list_bounds_serialise_as_lists_and_round_trip_through_a_config_file(tmp_path):
    cfg = Config(data=_cfg(latent_min=LO, latent_max=HI), device="cpu")
    assert cfg.data.model_dump()["latent_min"] == LO
    save_config(cfg, tmp_path / "config.json")
    assert load_config(tmp_path / "config.json") == cfg
    scalar = Config(data=_cfg(latent_min=0.0, latent_max=1.0), device="cpu")
    assert cfg.section_hash("data") != scalar.section_hash("data")


# --- validation ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bounds, match",
    [
        ({"latent_min": [0.0, 0.0, 1.0], "latent_max": [1.0, 1.0, 1.0]}, r"latent 2.*latent_min"),
        ({"latent_min": [0.0, 2.0, 0.0], "latent_max": 1.0}, r"latent 1.*latent_min"),
        ({"latent_min": 0.0, "latent_max": [1.0, 1.0, -1.0]}, r"latent 2.*latent_max"),
        ({"latent_min": [0.0, 0.0], "latent_max": 1.0}, r"latent_min.*2.*n_latents.*3"),
        ({"latent_min": 0.0, "latent_max": [1.0] * 4}, r"latent_max.*4.*n_latents.*3"),
        ({"latent_min": [0.0, -1e308, 0.0], "latent_max": [1.0, 1e308, 1.0]}, r"latent 1.*finite"),
        ({"latent_min": [], "latent_max": 1.0}, r"latent_min.*0.*n_latents"),
    ],
)
def test_bad_per_latent_bounds_are_refused_naming_field_and_latent(bounds, match):
    with pytest.raises(ValueError, match=match):
        _cfg(**bounds)


def test_a_non_finite_entry_is_refused_naming_the_field():
    with pytest.raises(ValueError, match="latent_max"):
        _cfg(latent_min=0.0, latent_max=[1.0, float("inf"), 2.0])


def test_n_latents_must_match_a_list_whatever_the_task():
    with pytest.raises(ValueError, match="n_latents"):
        DataConfig(task="position", latent_min=[0.0, 0.0], latent_max=1.0)


# --- readers of the bounds -----------------------------------------------------------------


def test_the_lattice_uses_each_latents_own_ends_and_midpoint():
    cfg = _cfg(n_latents=2, latent_min=[-1.0, 0.0], latent_max=[1.0, 4.0])
    ds = latent_lattice_dataset(cfg, make_dataset(cfg, CPU, F64))
    expected = [[u, v] for u in (-1.0, 0.0, 1.0) for v in (0.0, 2.0, 4.0)]
    assert torch.equal(_latents(ds, 2), torch.tensor(expected, dtype=F64))


def test_random_test_set_draws_from_the_per_latent_intervals():
    cfg = _cfg(P=64, latent_min=LO, latent_max=HI)
    train = make_dataset(cfg, CPU, F64)
    z = _latents(random_test_set(cfg, train, 20_000, seed=5).dataset, 3)
    for i, (lo, hi) in enumerate(zip(LO, HI)):
        assert z[:, i].min() >= lo and z[:, i].max() <= hi
        assert z[:, i].mean().item() == pytest.approx((lo + hi) / 2, abs=0.05 * (hi - lo))


def test_random_test_set_refuses_per_latent_bounds_that_are_not_the_trainings():
    cfg = _cfg(P=64, latent_min=LO, latent_max=HI)
    train = make_dataset(cfg, CPU, F64)
    other = cfg.model_copy(update={"latent_max": [2.0, 0.5, 5.0]})
    with pytest.raises(ValueError, match="does not match"):
        random_test_set(other, train, 10, seed=5)


# --- the experiment ------------------------------------------------------------------------


def _with_teacher(exp: ExpConfig, **teacher) -> dict:
    dump = exp.model_dump()
    return {**dump, "linear_teacher": {**dump["linear_teacher"], **teacher}}


@pytest.fixture
def tiny() -> ExpConfig:
    return preset("tiny")


def test_per_latent_bounds_round_trip_through_exp_json_into_the_setting_config(tiny):
    k = tiny.linear_teacher.n_latents
    lo, hi = [-float(i) for i in range(k)], [1.0 + i for i in range(k)]
    exp = ExpConfig.model_validate(_with_teacher(tiny, latent_min=lo, latent_max=hi))
    reloaded = ExpConfig.model_validate(json.loads(exp.model_dump_json()))
    assert reloaded == exp
    setting = next(s for s in expand(reloaded) if s.task == "linear_teacher")
    data = setting_config(reloaded, setting).data
    assert (data.latent_min, data.latent_max) == (lo, hi)


def test_a_scalar_and_a_list_mix_passes_through_the_experiment(tiny):
    k = tiny.linear_teacher.n_latents
    exp = ExpConfig.model_validate(_with_teacher(tiny, latent_min=0.0, latent_max=[1.0] * k))
    setting = next(s for s in expand(exp) if s.task == "linear_teacher")
    data = setting_config(exp, setting).data
    assert (data.latent_min, data.latent_max) == (0.0, [1.0] * k)


@pytest.mark.parametrize(
    "bounds, match",
    [
        ({"latent_min": [0.0, 2.0, 0.0], "latent_max": 1.0}, r"latent 1.*latent_min"),
        ({"latent_min": [0.0], "latent_max": 1.0}, r"latent_min.*n_latents"),
    ],
)
def test_an_experiment_with_bad_per_latent_bounds_is_refused_at_load(tiny, bounds, match):
    with pytest.raises(ValueError, match=match):
        ExpConfig.model_validate(_with_teacher(tiny, **bounds))


def test_an_axis_of_n_latents_with_list_bounds_is_refused_naming_the_mismatch(tiny):
    k = tiny.linear_teacher.n_latents
    exp = ExpConfig.model_validate(_with_teacher(tiny, latent_min=[0.0] * k, latent_max=[1.0] * k))
    with pytest.raises(ValueError, match="n_latents"):
        with_axes(exp, {"data.n_latents": [k + 1]})


def test_the_spectrum_frame_check_judges_the_per_latent_latents(tiny):
    """The check builds each setting's dataset and applies latent_basis, so it follows per-latent
    bounds: symmetric intervals have no mean direction, non-negative ones do."""
    k = tiny.linear_teacher.n_latents
    axes = {"net.L": [1]}  # one linear_teacher setting: the other tasks have no latent frame

    def exp(lo, hi) -> ExpConfig:
        teacher = tiny.linear_teacher.model_copy(update={"latent_min": lo, "latent_max": hi})
        return tiny.model_copy(update={"monitor_kind": "spectrum", "linear_teacher": teacher})

    widths = [1.0 + i for i in range(k)]
    with pytest.raises(ValueError, match="symmetric"):
        with_axes(exp([-w for w in widths], widths), axes)
    with_axes(exp([0.0] * k, widths), axes)


def test_an_axis_repeating_a_scalar_as_a_list_is_refused(tiny):
    k = tiny.linear_teacher.n_latents
    with pytest.raises(ValueError, match="repeats a value"):
        with_axes(tiny, {"data.latent_min": [[-1.0] * k, -1.0]})
    with_axes(tiny, {"data.latent_min": [[-1.0] * k, [-2.0] + [-1.0] * (k - 1)]})
