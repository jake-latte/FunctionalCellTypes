"""The output bias's 1/sqrt(N) scale and the Gaussian prior on the biases (`train.bias_var`).

With `net.bias` the readout is Z = c_r V^T phi(h^L) / N + c / sqrt(N), and the loss carries
bias_l2 = sum_l |b_l|^2 + |c|^2 with the coefficient 1 / (2 beta bias_var) (beta = 1 for Adam),
so the law exp(-beta L) holds the biases N(0, bias_var) at every beta. A bias-free config is
unchanged bit for bit (its hashes are pinned elsewhere)."""

import hashlib
import json
import math

import pytest
import torch
from pydantic import ValidationError

from fct.config import LOSS_VERSION, MODEL_VERSION, Config, DataConfig, NetConfig, TrainConfig
from fct.data import make_dataset
from fct.model import EnsembleMLP, make_net
from fct.train import (
    LossCoefficients,
    bias_prior_coefficient,
    compute_loss,
    loss_coefficients,
    make_net_from_config,
    make_weight_penalty,
    train,
)

CPU, F64 = torch.device("cpu"), torch.float64
QUIET = {"log": lambda _: None}


def _net(L: int = 2, N: int = 4, phi: str = "tanh", seed: int = 0, B: int = 1):
    return make_net(NetConfig(N=N, L=L, phi=phi, seed=seed, B=B, bias=True), 3, 2, CPU, F64)


def _x(P: int = 5, D: int = 3, seed: int = 123) -> torch.Tensor:
    return torch.randn(P, D, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _fill_biases(net, seed: int = 7) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        net.b.copy_(torch.randn(net.b.shape, dtype=F64, generator=gen))
        net.c.copy_(torch.randn(net.c.shape, dtype=F64, generator=gen))


# --------------------------------------------------------------- c / sqrt(N) in the forward pass


@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("N", [4, 9])
def test_the_output_bias_enters_divided_by_sqrt_n(L, N):
    net, x = _net(L, N), _x()
    _fill_biases(net)
    H, Z = net(x)
    readout = torch.tanh(H[:, -1]) @ net.V / N  # gain 1
    assert torch.allclose(Z, readout + net.c / math.sqrt(N))


def test_the_ensemble_output_bias_is_not_multiplied_by_the_readout_gain():
    """At readout "sqrt_D_over_N" (gain sqrt(2)) each member's c still enters as c / sqrt(N),
    in the ensemble as in the member read back."""
    ens = make_net(
        NetConfig(N=9, L=1, phi="tanh", B=3, bias=True, readout="sqrt_D_over_N"), 3, 2, CPU, F64
    )
    assert ens.readout_gain == pytest.approx(math.sqrt(2))
    _fill_biases(ens, seed=50)
    x = _x()
    H, Z = ens(x)
    for j in range(3):
        readout = math.sqrt(2) * torch.tanh(H[j, :, -1]) @ ens.V[j] / 9
        assert torch.allclose(Z[j], readout + ens.c[j] / 3.0)
        assert torch.allclose(Z[j], ens.member(j)(x)[1])


def test_the_ensemble_output_bias_enters_divided_by_sqrt_n():
    members = [_net(1, 9, seed=s) for s in range(3)]
    for s, m in enumerate(members):
        _fill_biases(m, seed=30 + s)
    ens, x = EnsembleMLP(members), _x()
    H, Z = ens(x)
    for j in range(3):
        readout = torch.tanh(H[j, :, -1]) @ ens.V[j] / 9
        assert torch.allclose(Z[j], readout + ens.c[j] / 3.0)
        assert torch.allclose(Z[j], members[j](x)[1])


# --------------------------------------------------------------- the prior term


def test_the_bias_prior_coefficient_is_one_over_two_beta_bias_var():
    adam = TrainConfig(optimizer="adam", beta=7.0, bias_var=0.5)
    sgld = TrainConfig(optimizer="sgld", beta=40.0, bias_var=0.5)
    assert bias_prior_coefficient(adam) == 1.0 / (2 * 1.0 * 0.5)  # Adam has no temperature
    assert bias_prior_coefficient(sgld) == 1.0 / (2 * 40.0 * 0.5)
    assert loss_coefficients(sgld).bias == bias_prior_coefficient(sgld)


def test_the_bias_var_default_is_one_and_must_be_positive():
    assert TrainConfig().bias_var == 1.0
    for bad in (0.0, -1.0):
        with pytest.raises(ValidationError, match="bias_var"):
            TrainConfig(bias_var=bad)


def test_the_bias_prior_term_and_its_gradient_match_a_hand_computation():
    net, x, y = _net(2), _x(), _x(5, 2, seed=9)
    _fill_biases(net)
    k = 0.3
    base = LossCoefficients(prior=0.1, rate=0.2)
    with_prior = LossCoefficients(prior=0.1, rate=0.2, bias=k)
    loss0, parts0 = compute_loss(net, x, y, base)
    grads0 = torch.autograd.grad(loss0, [net.b, net.c])
    loss1, parts1 = compute_loss(net, x, y, with_prior)
    grads1 = torch.autograd.grad(loss1, [net.b, net.c])

    hand = net.b.detach().square().sum() + net.c.detach().square().sum()
    assert torch.allclose(parts1["bias_l2"], hand)
    assert torch.allclose(parts0["bias_l2"], hand)  # the part does not depend on the coefficient
    assert torch.allclose(loss1 - loss0, k * hand)
    assert torch.allclose(grads1[0] - grads0[0], 2 * k * net.b.detach())
    assert torch.allclose(grads1[1] - grads0[1], 2 * k * net.c.detach())
    assert torch.equal(parts1["weight_l2"], parts0["weight_l2"])  # the weights' prior is bias-free


def test_the_ensemble_bias_prior_is_per_member():
    members = [_net(2, seed=s) for s in range(3)]
    for s, m in enumerate(members):
        _fill_biases(m, seed=40 + s)
    ens = EnsembleMLP(members)
    coefficients = LossCoefficients(prior=0.1, rate=0.2, bias=0.4)
    _, parts = compute_loss(ens, _x(), _x(5, 2, seed=9), coefficients)
    expected = torch.stack([m.b.square().sum() + m.c.square().sum() for m in members])
    assert parts["bias_l2"].shape == (3,)
    assert torch.allclose(parts["bias_l2"], expected.detach())


def test_the_beta_scaling_leaves_the_law_n_0_bias_var_for_sgld_and_a_ridge_for_adam():
    """beta L's bias term is |b|^2 / (2 bias_var) at every beta under SGLD; Adam's loss holds
    the same ridge (beta = 1)."""
    net = _net(1, phi="id")
    _fill_biases(net)
    with torch.no_grad():
        net.U.zero_()
        net.V.zero_()  # no data or rate gradient on c; with rate 0 none on b either
    x, y = _x(), torch.zeros(5, 2, dtype=F64)
    hand = net.b.detach().square().sum() + net.c.detach().square().sum()
    for beta in (1.0, 10.0, 300.0):
        tc = TrainConfig(optimizer="sgld", beta=beta, bias_var=2.5, rate_lambda=0.0)
        coefficients = loss_coefficients(tc)
        loss, _ = compute_loss(net, x, y, coefficients)
        # the mse of the zero net against y = 0 is |c|^2 / N per entry, so subtract it
        mse = (net.c.detach() / math.sqrt(net.N)).square().mean()
        prior = loss - 0.5 * net.N * mse
        assert torch.allclose(beta * prior, hand / (2 * 2.5))
    adam = loss_coefficients(TrainConfig(optimizer="adam", beta=50.0, bias_var=2.5))
    assert adam.bias == 1.0 / (2 * 2.5)


def test_the_history_holds_bias_l2_only_with_biases(tmp_path):
    plain_cfg, biased_cfg = _cfg(bias=False), _cfg(bias=True)
    ds = make_dataset(plain_cfg.data, CPU, F64)
    _, plain = train(
        plain_cfg, ds, make_net_from_config(plain_cfg, 3, 2, CPU, F64), tmp_path / "plain", **QUIET
    )
    _, biased = train(
        biased_cfg,
        ds,
        make_net_from_config(biased_cfg, 3, 2, CPU, F64),
        tmp_path / "biased",
        **QUIET,
    )
    assert "bias_l2" not in plain
    assert set(biased) - set(plain) == {"bias_l2"}
    assert len(biased["bias_l2"]) == len(biased["epoch"])
    assert biased["bias_l2"][0] == 0.0 and biased["bias_l2"][-1] > 0  # start at 0, then move
    # no bias-free loss part changes key
    _, parts = compute_loss(
        make_net(NetConfig(N=4, L=2), 3, 2, CPU, F64),
        _x(),
        _x(5, 2),
        loss_coefficients(TrainConfig()),
    )
    assert set(parts) == {"mse", "weight_l2", "rate_l2", "loss"}


# --------------------------------------------------------------- configs and hashes


def test_sgld_with_biases_and_no_rate_penalty_is_accepted_for_every_phi():
    for phi in ("id", "relu", "tanh"):
        Config(
            net=NetConfig(bias=True, phi=phi),
            train=TrainConfig(optimizer="sgld", rate_lambda=0.0),
        )


def test_bias_var_without_biases_is_refused():
    with pytest.raises(ValidationError, match="bias_var"):
        Config(train=TrainConfig(bias_var=2.0))
    Config(train=TrainConfig(bias_var=1.0))  # the default is not a setting


def test_bias_var_enters_the_hash_only_with_biases():
    sections = ("data", "net", "train")
    on = Config(net=NetConfig(bias=True))
    on_wide = Config(net=NetConfig(bias=True), train=TrainConfig(bias_var=4.0))
    assert on.section_hash(*sections) != on_wide.section_hash(*sections)
    assert on.section_hash("train") != on_wide.section_hash("train")
    # without biases bias_var stays at its default (refused otherwise) and is not hashed:
    # the pinned bias-free hashes (tests/test_exp_hashes.py, the train pins) did not move


def test_the_train_hash_of_a_biased_config_carries_the_bias_version_and_bias_var():
    """Built by hand: a train-only hash of a biased config holds bias_version 2 and bias_var at
    its default; the payload without either gives another hash."""
    cfg = Config(net=NetConfig(bias=True))
    payload = {
        **cfg.model_dump(include={"train", "dtype"}),
        "loss_version": LOSS_VERSION,
        "bias_version": 2,
    }
    del payload["train"]["optimizer"], payload["train"]["beta"]  # adam: SGLD fields not hashed
    for field in (
        "monitor_kind",
        "sample_start",
        "sample_int",
        "max_sample_bytes",
        "member_noise",
        "neg_lambda",
        "batch_size",
    ):  # not hashed at default (max_sample_bytes never)
        del payload["train"][field]
    assert payload["train"]["bias_var"] == 1.0  # the default, hashed because net.bias is true

    def digest(p) -> str:
        return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:12]

    assert cfg.section_hash("train") == digest(payload)
    assert cfg.section_hash("train") != digest(
        {k: v for k, v in payload.items() if k != "bias_version"}
    )
    without_var = {
        **payload,
        "train": {k: v for k, v in payload["train"].items() if k != "bias_var"},
    }
    assert cfg.section_hash("train") != digest(without_var)


def test_the_net_hash_of_a_biased_config_carries_the_bias_version():
    """Built by hand: the net section's dump without the fields omitted at their defaults,
    MODEL_VERSION and bias_version 2 (version 1, the unscaled c, is the key's absence)."""
    cfg = Config(net=NetConfig(bias=True))
    payload = {
        **cfg.model_dump(include={"net", "dtype"}),
        "model_version": MODEL_VERSION,
        "bias_version": 2,
    }
    del payload["net"]["B"], payload["net"]["init"], payload["net"]["readout"]
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    assert cfg.section_hash("net") == expected
    del payload["bias_version"]
    old = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    assert cfg.section_hash("net") != old


# --------------------------------------------------------------- the SGLD step check


def test_the_sgld_prior_check_covers_the_bias_prior():
    """N lr / (2 beta bias_var) >= 1 diverges on the bias prior alone; the weight prior is
    weak here, so only the biases trip the check."""

    def cfg(bias_var: float) -> Config:
        return Config(
            data=DataConfig(P=8, D_in=3, d=2, embedding="linear", seed=1),
            net=NetConfig(N=10, L=1, phi="id", bias=True),
            train=TrainConfig(
                optimizer="sgld", beta=1.0, lr=0.1, weight_lambda=1e-3, bias_var=bias_var
            ),
            dtype="float64",
            device="cpu",
        )

    # step N lr = 1; the bias prior's half-curvature 1 / (2 bias_var) must stay below 1
    stiff = cfg(0.4)
    with pytest.raises(ValueError, match="bias_var"):
        make_weight_penalty(stiff, make_net_from_config(stiff, 3, 2, CPU, F64))
    soft = cfg(1.0)
    make_weight_penalty(soft, make_net_from_config(soft, 3, 2, CPU, F64))


def _sgld_cfg(bias: bool, beta: float, lr: float, bias_var: float = 1.0) -> Config:
    return Config(
        data=DataConfig(P=8, D_in=3, d=2, embedding="linear", seed=1),
        net=NetConfig(N=10, L=1, phi="id", bias=bias),
        train=TrainConfig(
            optimizer="sgld", beta=beta, lr=lr, weight_lambda=1e-3, bias_var=bias_var
        ),
        dtype="float64",
        device="cpu",
    )


def test_the_bias_step_check_scales_with_beta():
    """At beta = 4 and step N lr = 4: N lr / (2 beta bias_var) is 1.25 at bias_var 0.4 (refused)
    and 0.5 at bias_var 1 (accepted)."""
    stiff = _sgld_cfg(True, beta=4.0, lr=0.4, bias_var=0.4)
    with pytest.raises(ValueError, match="bias_var"):
        make_weight_penalty(stiff, make_net_from_config(stiff, 3, 2, CPU, F64))
    soft = _sgld_cfg(True, beta=4.0, lr=0.4, bias_var=1.0)
    make_weight_penalty(soft, make_net_from_config(soft, 3, 2, CPU, F64))


def test_a_bias_free_net_is_not_checked_against_the_bias_prior():
    """Step N lr = 5 >= 2 beta = 4 would trip the bias check (1.25 at bias_var 1); without
    biases only the weak weight prior is checked, and it passes."""
    biased = _sgld_cfg(True, beta=2.0, lr=0.5)
    with pytest.raises(ValueError, match="bias_var"):
        make_weight_penalty(biased, make_net_from_config(biased, 3, 2, CPU, F64))
    plain = _sgld_cfg(False, beta=2.0, lr=0.5)
    make_weight_penalty(plain, make_net_from_config(plain, 3, 2, CPU, F64))


# --------------------------------------------------------------- training and resume


def _cfg(bias: bool, **train_kw) -> Config:
    train_kw = {"n_epochs": 6, "log_int": 2, "save_int": 3, "lr": 1e-2, "seed": 4, **train_kw}
    return Config(
        data=DataConfig(P=12, D_in=3, d=2, embedding="linear", seed=1),
        net=NetConfig(N=6, L=2, phi="tanh", bias=bias),
        train=TrainConfig(**train_kw),
        dtype="float64",
        device="cpu",
    )


class Interrupt(Exception):
    pass


@pytest.mark.parametrize("phi", ["relu", "tanh"])
def test_a_resumed_sgld_run_with_biases_and_no_rate_penalty_equals_an_uninterrupted_one(
    tmp_path, phi
):
    cfg = _cfg(True, optimizer="sgld", beta=50.0, lr=1e-3 / 6, rate_lambda=0.0, bias_var=0.5)
    cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"phi": phi})})
    ds = make_dataset(cfg.data, CPU, F64)
    whole, history = train(
        cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "a", **QUIET
    )

    def stop_at_four(line):
        if line.startswith("[00004"):
            raise Interrupt

    with pytest.raises(Interrupt):
        train(cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "b", log=stop_at_four)
    resumed, resumed_history = train(
        cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "b", **QUIET
    )
    for name, p in whole.named_parameters():
        assert torch.equal(dict(resumed.named_parameters())[name], p)
    assert resumed_history == history and "bias_l2" in history


# --------------------------------------------------------------- the prior lets c fit


def _affine_task(N: int, offset: float):
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, dtype=F64, generator=gen)
    x = x - x.mean(0)
    M = torch.randn(2, 3, dtype=F64, generator=gen)
    y = x @ M.T + offset * torch.tensor([1.0, -1.0], dtype=F64)
    return x, y


def _adam(net, x, y, coefficients: LossCoefficients, epochs: int, lr: float) -> dict:
    optim = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        optim.zero_grad()
        compute_loss(net, x, y, coefficients)[0].backward()
        optim.step()
    return compute_loss(net, x, y, coefficients)[1]


def test_a_linear_net_fits_an_offset_through_c_when_the_prior_is_weak_against_the_fit():
    """The data curvature on c is beta / D_out in the law, the prior's 1 / bias_var: c fits
    the offset to the fraction (beta / D_out) / (beta / D_out + 1 / bias_var). At beta = 1e4
    (the SGLD law's temperature written as an Adam loss) the offset is fitted to 2e-4, and the
    c it needs, offset sqrt(N), is O(1) per unit offset / sqrt(N)."""
    N, offset, beta = 16, 0.25, 1e4
    x, y = _affine_task(N, offset)
    net = make_net(NetConfig(N=N, L=1, phi="id", bias=True), 3, 2, CPU, F64)
    net.b.requires_grad_(False)  # the offset must come through c
    coefficients = LossCoefficients(prior=0.0, rate=0.0, bias=1.0 / (2 * beta * 1.0))
    parts = _adam(net, x, y, coefficients, 4000, 1e-2)
    shrink = (1 / beta) / (1 / 2 + 1 / beta)  # (1/bias_var) / (beta/D_out + 1/bias_var)
    c_fit = offset * math.sqrt(N) * (1 - shrink)
    assert torch.allclose(net.c.detach(), c_fit * torch.tensor([1.0, -1.0], dtype=F64), rtol=1e-6)
    assert parts["mse"].item() == pytest.approx((offset * shrink) ** 2, rel=1e-4)
    assert parts["mse"].item() < 1e-8


def test_under_adam_the_unit_prior_shrinks_c_to_the_ridge_optimum():
    """Adam's loss is the beta = 1 law: the data curvature on c is 1 / D_out against the prior's
    1 / bias_var, so with b frozen c reaches the ridge optimum offset sqrt(N) / (1 + D_out / bias_var)
    and the offset is fitted only to that fraction. This is the regime the PI's O(1) variance
    sets under Adam; see docs/issues/toy-bias-prior.md."""
    N, offset = 16, 0.25
    x, y = _affine_task(N, offset)
    net = make_net(NetConfig(N=N, L=1, phi="id", bias=True), 3, 2, CPU, F64)
    net.b.requires_grad_(False)
    coefficients = LossCoefficients(prior=0.0, rate=0.0, bias=0.5)  # bias_var 1, beta 1
    _adam(net, x, y, coefficients, 4000, 1e-2)
    c_ridge = offset * math.sqrt(N) / (1 + 2.0)
    assert torch.allclose(net.c.detach(), c_ridge * torch.tensor([1.0, -1.0], dtype=F64), rtol=1e-6)
