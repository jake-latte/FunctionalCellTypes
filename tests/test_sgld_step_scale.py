"""`train.lr` is intensive: the SGLD step is N * lr (N = net.N), Adam's step is lr.

The ground truth is the optimiser itself: a run with lr must be, bit for bit, the plain SGLD
loop at step N * lr. The step checks bound the effective step, with and without a spatial
prior, and the hash tells a run of the old rule (step lr) from one of the new.
"""

import hashlib
import json

import pytest
import torch

from fct.config import (
    SGLD_STEP_VERSION,
    Config,
    DataConfig,
    NetConfig,
    TrainConfig,
    sgld_step,
)
from fct.data import make_dataset
from fct.exp import expand, preset, setting_config
from fct.model import make_net
from fct.sgld import SGLD
from fct.spatial import SpatialConfig
from fct.train import (
    _check_sgld_step_resolves_the_prior,
    compute_loss,
    loss_coefficients,
    make_net_from_config,
    make_weight_penalty,
    train,
)
from tests.report_helpers import QUIET

CPU, F64 = torch.device("cpu"), torch.float64


def _cfg(
    N: int,
    optimizer: str = "sgld",
    spatial: SpatialConfig | None = None,
    init: str = "standard",
    **train_kw,
) -> Config:
    train_kw = {
        "n_epochs": 6, "lr": 1e-3, "beta": 50.0, "weight_lambda": 1e-2, "rate_lambda": 1e-3,
        "log_int": 2, "save_int": 3, "seed": 4, "optimizer": optimizer, **train_kw,
    }  # fmt: skip
    return Config(
        data=DataConfig(P=12, D_in=4, d=2, embedding="linear", seed=1),
        net=NetConfig(N=N, L=2, g=1.0, phi="tanh", seed=2, init=init),
        train=TrainConfig(**train_kw),
        spatial=spatial,
        dtype="float64",
        device="cpu",
    )


def _reference_run(cfg: Config, step: float) -> torch.nn.Module:
    """The run `fct.train` makes of `cfg`, written as the plain SGLD loop at step `step`."""
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    penalty = make_weight_penalty(cfg, net)
    optim = SGLD(net.parameters(), lr=step, beta=cfg.train.beta)
    torch.manual_seed(cfg.train.seed)
    for _ in range(cfg.train.n_epochs):
        optim.zero_grad()
        compute_loss(net, ds.x, ds.y, loss_coefficients(cfg.train), penalty)[0].backward()
        optim.step()
    return net


def _trained(cfg: Config, cache_dir) -> torch.nn.Module:
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    return train(cfg, ds, net, cache_dir, **QUIET)[0]


def _same(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    return all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


# ---------------------------------------------------------------- the rule


@pytest.mark.parametrize("N", [1, 3, 6, 100])
def test_the_sgld_step_is_N_times_lr(N):
    assert sgld_step(TrainConfig(optimizer="sgld", lr=1e-3), N) == N * 1e-3


def test_adam_has_no_sgld_step():
    with pytest.raises(ValueError, match="adam"):
        sgld_step(TrainConfig(optimizer="adam"), 8)


@pytest.mark.parametrize("N", [3, 6, 8, 16])
def test_an_sgld_run_with_lr_is_the_plain_sgld_loop_at_step_N_lr(tmp_path, N):
    cfg = _cfg(N)
    assert _same(_trained(cfg, tmp_path), _reference_run(cfg, N * cfg.train.lr))


def test_the_optimiser_state_holds_the_effective_step(tmp_path):
    """A checkpoint's SGLD state is the step the run took, so `last_msd / (2 lr)` read with
    the optimiser's own lr stays the effective temperature."""
    cfg = _cfg(6)
    _trained(cfg, tmp_path)
    final = torch.load(tmp_path / "train" / "final.pt", weights_only=True)
    assert final["optim_state_dict"]["param_groups"][0]["lr"] == 6 * cfg.train.lr


def test_adam_steps_by_lr_whatever_N(tmp_path):
    cfg = _cfg(16, optimizer="adam", lr=1e-2)
    ds = make_dataset(cfg.data, CPU, F64)
    ref = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    optim = torch.optim.Adam(ref.parameters(), lr=cfg.train.lr)
    for _ in range(cfg.train.n_epochs):
        optim.zero_grad()
        compute_loss(ref, ds.x, ds.y, loss_coefficients(cfg.train))[0].backward()
        optim.step()
    assert _same(_trained(cfg, tmp_path), ref)


# ---------------------------------------------------------------- the step checks


def _bound_cfg(N: int, lr: float, spatial: SpatialConfig | None = None, **kw) -> Config:
    # weight_lambda / (2 beta) = 1: the check value is N lr stiffness
    return _cfg(N, lr=lr, weight_lambda=2.0, beta=1.0, spatial=spatial, **kw)


@pytest.mark.parametrize("N", [4, 16])
def test_without_a_spatial_prior_a_step_beyond_the_prior_bound_is_refused(N):
    """The plain prior c |W|^2 has curvature 2 c = weight_lambda / beta along every weight, so
    N lr weight_lambda / (2 beta) >= 1 is refused, naming N, lr and the bound on lr."""
    ok, bad = _bound_cfg(N, 0.9 / N), _bound_cfg(N, 1.1 / N)
    ds = make_dataset(ok.data, CPU, F64)
    net = make_net(ok.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    assert make_weight_penalty(ok, net) is type(net).weight_l2
    message = rf"lr={bad.train.lr:g}.*N={N}.*weight prior.*lr < {1 / N:.3g}"
    with pytest.raises(ValueError, match=message):
        make_weight_penalty(bad, net)


def test_the_same_lr_passes_at_small_N_and_is_refused_at_large_N(tmp_path):
    lr = 0.1  # check value N lr = 0.4 at N = 4, 1.6 at N = 16
    small = _bound_cfg(4, lr)
    _trained(
        small.model_copy(update={"train": small.train.model_copy(update={"n_epochs": 1})}),
        tmp_path / "s",
    )
    with pytest.raises(ValueError, match="N=16"):
        _trained(_bound_cfg(16, lr), tmp_path / "l")
    assert not any((tmp_path / "l").rglob("*.pt"))


def test_adam_has_no_prior_step_bound():
    cfg = _cfg(16, optimizer="adam", lr=10.0, weight_lambda=2.0)
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    assert make_weight_penalty(cfg, net) is type(net).weight_l2


def test_the_prior_check_bounds_the_effective_step():
    tc = TrainConfig(optimizer="sgld", lr=0.05, weight_lambda=2.0, beta=1.0)  # coefficient 1
    _check_sgld_step_resolves_the_prior(4.0, "some prior", tc, N=4)  # 4 * 0.05 * 4 = 0.8
    with pytest.raises(ValueError, match=r"lr=0\.05 at N=8.*some prior.*= 1\.6\b"):
        _check_sgld_step_resolves_the_prior(4.0, "some prior", tc, N=8)


@pytest.mark.parametrize("parametrisation", ["penalty", "whitened"])
def test_under_a_spatial_prior_the_check_uses_N_lr(parametrisation):
    spatial = SpatialConfig(min_rel_eig=1e-2, parametrisation=parametrisation)
    init = "prior" if parametrisation == "whitened" else "standard"

    def penalty_at(lr: float):
        cfg = _bound_cfg(8, lr, spatial, init=init)
        ds = make_dataset(cfg.data, CPU, F64)
        net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
        return make_weight_penalty(cfg, net)

    # the stiffness is at least 1, so a check value N lr >= 1 is refused on either path
    with pytest.raises(ValueError, match=r"N=8.*spatial prior"):
        penalty_at(1.0 / 8)
    penalty_at(1e-6)


# ---------------------------------------------------------------- the hash


def test_an_sgld_hash_records_the_step_rule():
    cfg = _cfg(6)
    payload = cfg.model_dump(include={"data", "net", "train", "dtype"})
    payload |= {"model_version": 2, "loss_version": 5}
    del payload["net"]["B"], payload["net"]["init"], payload["data"]["teacher"]
    del payload["train"]["monitor_kind"]
    legacy = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    assert cfg.section_hash("data", "net", "train", sgld_step_version=1) == legacy
    payload["sgld_step_version"] = SGLD_STEP_VERSION
    new = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    assert cfg.section_hash("data", "net", "train") == new != legacy


def test_the_step_rule_does_not_enter_an_adam_hash():
    cfg = _cfg(6, optimizer="adam")
    for sections in [("train",), ("data", "net", "train"), ("data", "net", "train", "meanfield")]:
        legacy = cfg.section_hash(*sections, sgld_step_version=1)
        assert cfg.section_hash(*sections) == legacy


def test_the_step_rule_enters_only_hashes_with_the_train_section():
    cfg = _cfg(6)
    for sections in [("data",), ("net",), ("data", "net")]:
        assert cfg.section_hash(*sections) == cfg.section_hash(*sections, sgld_step_version=1)


def test_an_unknown_step_rule_is_refused():
    with pytest.raises(ValueError, match="sgld_step_version"):
        _cfg(6).section_hash("train", sgld_step_version=3)


# ---------------------------------------------------------------- the migrated presets

# Every SGLD preset with one N per setting, and the step it ran at before lr became intensive
# (per value of a train.lr axis). spatial_tiny and spatial_n_scan vary net.N, so one shared lr
# cannot keep their per-setting steps; they are left at their old lr (see the issue).
OLD_STEPS = {
    "linear_ring": {None: 0.96},
    "linear_ring_equivalence": {None: 9e-05},
    "linear_ring_tiny": {0: 0.0006, 1: 0.005},  # train.lr axis, by value index
    "phase_transition": {None: 0.01},
    "spatial_exp": {None: 0.01},
}


def _old_step(name: str, cfg: Config, exp) -> float:
    steps = OLD_STEPS[name]
    if None in steps:
        return steps[None]
    return steps[exp.axes["train.lr"].index(cfg.train.lr)]


@pytest.mark.parametrize("name", sorted(OLD_STEPS))
def test_every_setting_of_a_migrated_preset_keeps_its_step_exactly(name):
    exp = preset(name)
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        assert cfg.train.optimizer == "sgld"
        assert sgld_step(cfg.train, cfg.net.N) == _old_step(name, cfg, exp), setting.index


def _short(cfg: Config, n_epochs: int = 2) -> Config:
    """`cfg` cut to a short single-network run without a monitor."""
    train_cfg = cfg.train.model_copy(update={"n_epochs": n_epochs, "monitor_int": 0})
    net = cfg.net.model_copy(update={"B": 1})
    return cfg.model_copy(update={"train": train_cfg, "net": net, "device": "cpu"})


@pytest.mark.parametrize("name", sorted(OLD_STEPS))
def test_a_migrated_preset_runs_the_trajectory_of_its_old_step(tmp_path, name):
    exp = preset(name)
    settings = expand(exp)
    # the first and last settings: on linear_ring_tiny's diagonal, one per parametrisation
    for setting in {settings[0], settings[-1]}:
        cfg = _short(setting_config(exp, setting))
        ds = make_dataset(cfg.data, CPU, F64)
        net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
        got = train(cfg, ds, net, tmp_path / str(setting.index), **QUIET)[0]
        assert _same(got, _reference_run(cfg, _old_step(name, cfg, exp))), setting.index
