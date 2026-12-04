"""The negativity penalty neg_lambda / (2 beta) * sum min(phi(h), 0)^2 of the loss: its value
against a hand computation, its gradient, its hash rule, its place in Adam and SGLD runs and in
ensembles, and the mean-field solver's refusal of it."""

import math

import pytest
import torch

import fct.config
from fct.activations import get_phi
from fct.cache import cache_paths, latest_checkpoint, load_artefact
from fct.config import Config, DataConfig, NetConfig, TrainConfig
from fct.data import make_dataset
from fct.meanfield import _config_provenance, run_meanfield
from fct.model import MLP, EnsembleMLP, make_net
from fct.train import (
    LossCoefficients,
    compute_loss,
    load_trained,
    loss_coefficients,
    neg_coefficient,
    train,
)

CPU, F64 = torch.device("cpu"), torch.float64
QUIET = {"log": lambda s: None}

# One hidden layer, N = 3, D_in = 2, inputs x = I: the pre-activations are h = U^T / sqrt(2),
# so choosing U = sqrt(2) H^T makes them exactly the known matrix H (P = 2, N = 3).
H = torch.tensor([[1.0, -2.0, 0.5], [-0.5, 3.0, -1.5]], dtype=F64)
X = torch.eye(2, dtype=F64)
U = (H.T * math.sqrt(2)).contiguous()  # (N, D_in)
V = torch.tensor([[0.3], [-0.2], [0.1]], dtype=F64)
Y = torch.tensor([[0.2], [-0.1]], dtype=F64)
# sum of min(phi(h), 0)^2 over the entries of H, by hand: the negative entries are -2, -0.5, -1.5
NEG = {
    "id": 4.0 + 0.25 + 2.25,
    "tanh": math.tanh(2.0) ** 2 + math.tanh(0.5) ** 2 + math.tanh(1.5) ** 2,
    "relu": 0.0,
}


def _net(phi: str) -> MLP:
    return MLP.from_weights(U.clone(), [], V.clone(), 1.0, get_phi(phi))


@pytest.mark.parametrize("phi", ["id", "tanh", "relu"])
def test_the_penalty_matches_a_hand_computation(phi):
    net = _net(phi)
    _, parts = compute_loss(net, X, Y, LossCoefficients(prior=0.0, rate=0.0, neg=0.7))
    assert parts["neg_l2"].item() == pytest.approx(NEG[phi], rel=1e-12)
    mse = (Y - (get_phi(phi)(H) @ V) / 3).square().mean()
    assert parts["loss"].item() == pytest.approx(1.5 * mse.item() + 0.7 * NEG[phi], rel=1e-12)


def test_the_penalty_is_identically_zero_for_relu_and_so_is_its_gradient():
    net = _net("relu")
    loss, parts = compute_loss(net, X, Y, LossCoefficients(0.0, 0.0, neg=5.0))
    loss0, _ = compute_loss(net, X, Y, LossCoefficients(0.0, 0.0, neg=0.0))
    assert parts["neg_l2"].item() == 0.0
    assert torch.equal(torch.autograd.grad(loss, net.U)[0], torch.autograd.grad(loss0, net.U)[0])


@pytest.mark.parametrize("phi", ["id", "tanh"])
def test_the_gradient_matches_the_hand_formula_and_finite_differences(phi):
    net = _net(phi)
    c = 0.7
    loss, _ = compute_loss(net, X, Y, LossCoefficients(0.0, 0.0, neg=c))
    loss0, _ = compute_loss(net, X, Y, LossCoefficients(0.0, 0.0, neg=0.0))
    # the penalty's own gradient: the loss with it minus the loss without
    got = torch.autograd.grad(loss, net.U)[0] - torch.autograd.grad(loss0, net.U)[0]

    def penalty(u: torch.Tensor) -> torch.Tensor:
        h = (X @ u.T) / math.sqrt(2)
        return c * torch.clamp(get_phi(phi)(h), max=0.0).square().sum()

    u = U.clone().requires_grad_()
    assert torch.allclose(got, torch.autograd.grad(penalty(u), u)[0], rtol=1e-10, atol=1e-14)

    fd = torch.empty_like(U)
    eps = 1e-6
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            plus, minus = U.clone(), U.clone()
            plus[i, j] += eps
            minus[i, j] -= eps
            fd[i, j] = (penalty(plus) - penalty(minus)) / (2 * eps)
    assert torch.allclose(got, fd, rtol=1e-6, atol=1e-8)


def test_the_penalty_sums_over_every_hidden_layer():
    net = make_net(NetConfig(N=3, L=2, g=1.5, phi="id", seed=0), 2, 1, CPU, F64)
    _, parts = compute_loss(net, X, Y, LossCoefficients(0.0, 0.0, neg=1.0))
    h1 = (X @ net.U.T) / math.sqrt(2)
    h2 = (1.5 / math.sqrt(3)) * h1 @ net.J[0].T
    want = h1.clamp(max=0).square().sum() + h2.clamp(max=0).square().sum()
    assert parts["neg_l2"].item() == pytest.approx(want.item(), rel=1e-12)


def test_without_the_coefficient_the_loss_parts_are_those_of_before():
    net = _net("tanh")
    _, parts = compute_loss(net, X, Y, LossCoefficients(0.1, 0.2))
    assert set(parts) == {"mse", "weight_l2", "rate_l2", "loss"}
    assert torch.equal(
        parts["loss"], 0.5 * 3 * parts["mse"] + 0.1 * parts["weight_l2"] + 0.2 * parts["rate_l2"]
    )


# ----------------------------------------------------------------- the coefficient and the hash


@pytest.mark.parametrize(
    ("train_cfg", "want"),
    [
        (TrainConfig(optimizer="adam", beta=7.0, neg_lambda=0.4), 0.2),
        (TrainConfig(optimizer="sgld", beta=4.0, neg_lambda=0.4), 0.05),
        (TrainConfig(optimizer="sgld", beta=0.25, neg_lambda=0.4), 0.8),
    ],
)
def test_the_coefficient_is_neg_lambda_over_two_beta_like_the_rate_penalty(train_cfg, want):
    assert neg_coefficient(train_cfg) == pytest.approx(want)
    assert loss_coefficients(train_cfg).neg == pytest.approx(want)


def test_the_sgld_law_scaling_of_the_penalty_equals_the_rate_penaltys():
    # exp(-beta L) carries (neg_lambda / 2) sum min(phi, 0)^2 for every beta, as it does the rate
    # tilt: beta times the coefficient does not depend on beta
    for beta in (0.25, 4.0, 50.0):
        tc = TrainConfig(optimizer="sgld", beta=beta, neg_lambda=0.6, rate_lambda=0.6)
        assert beta * neg_coefficient(tc) == pytest.approx(0.3)
        assert neg_coefficient(tc) == pytest.approx(loss_coefficients(tc).rate)


def test_neg_lambda_is_a_nonnegative_field_defaulting_to_zero():
    assert TrainConfig().neg_lambda == 0.0
    with pytest.raises(ValueError):
        TrainConfig(neg_lambda=-1e-3)


SECTIONS = [("data", "net", "train"), ("data", "net", "train", "meanfield")]
BASES = [
    TrainConfig(rate_lambda=0.0),
    TrainConfig(rate_lambda=1e-3),
    TrainConfig(optimizer="sgld", beta=4.0, rate_lambda=0.0),
    TrainConfig(optimizer="sgld", beta=4.0, rate_lambda=0.2),
]


@pytest.mark.parametrize("base", BASES)
def test_a_config_without_the_penalty_hashes_as_before_and_with_it_differently(base):
    plain = Config(train=base)
    explicit = Config(train=base.model_copy(update={"neg_lambda": 0.0}))
    with_neg = Config(train=base.model_copy(update={"neg_lambda": 0.1}))
    other = Config(train=base.model_copy(update={"neg_lambda": 0.2}))
    for s in SECTIONS:
        assert plain.section_hash(*s) == explicit.section_hash(*s)
        assert with_neg.section_hash(*s) != plain.section_hash(*s)
        assert with_neg.section_hash(*s) != other.section_hash(*s)


def test_neg_lambda_is_hashed_only_off_its_default():
    assert fct.config.HASH_OMITTED_AT_DEFAULT["train.neg_lambda"] == 0.0


@pytest.mark.parametrize("rate_lambda", [0.0, 1e-3])
def test_the_loss_version_hashed_follows_the_rate_rule_whatever_neg_lambda(rate_lambda):
    plain = TrainConfig(rate_lambda=rate_lambda)
    with_neg = TrainConfig(rate_lambda=rate_lambda, neg_lambda=0.3)
    assert fct.config.hashed_loss_version(with_neg) == fct.config.hashed_loss_version(plain)


# ------------------------------------------------------------------------- runs and ensembles


def _cfg(optimizer: str, neg_lambda: float, B: int = 1, n_epochs: int = 6) -> Config:
    lr = 1e-2 / 8 if optimizer == "sgld" else 1e-2  # a step of 1e-2 (SGLD steps by N lr, N = 8)
    return Config(
        data=DataConfig(P=16, D_in=4, d=2, embedding="linear", seed=1),
        net=NetConfig(N=8, L=1, g=1.0, phi="id", seed=2, B=B),
        train=TrainConfig(
            n_epochs=n_epochs,
            log_int=2,
            save_int=2,
            rate_lambda=1e-3,
            lr=lr,
            optimizer=optimizer,
            beta=4.0,
            neg_lambda=neg_lambda,
        ),
        dtype="float64",
        device="cpu",
    )


class _Interrupt(Exception):
    pass


def _run(tmp_path, cfg):
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    return train(cfg, ds, net, tmp_path, **QUIET)


@pytest.mark.parametrize("optimizer", ["adam", "sgld"])
def test_a_run_with_the_penalty_logs_it_and_a_run_without_has_no_such_key(tmp_path, optimizer):
    _, with_neg = _run(tmp_path / "a", _cfg(optimizer, 0.5))
    _, without = _run(tmp_path / "b", _cfg(optimizer, 0.0))
    assert len(with_neg["neg_l2"]) == len(with_neg["epoch"])
    assert all(v > 0 for v in with_neg["neg_l2"])  # phi id: some h < 0 on this data
    assert "neg_l2" not in without
    assert set(with_neg) - {"neg_l2"} == set(without)
    assert with_neg["loss"] != without["loss"]  # the penalty is in the loss


@pytest.mark.parametrize("optimizer", ["adam", "sgld"])
def test_a_run_with_the_penalty_loads_back_with_its_history(tmp_path, optimizer):
    cfg = _cfg(optimizer, 0.5)
    _, history = _run(tmp_path, cfg)
    _, loaded = load_trained(tmp_path, cfg, CPU, F64)
    assert loaded == history


@pytest.mark.parametrize("optimizer", ["adam", "sgld"])
@pytest.mark.parametrize("B", [1, 3])
def test_a_run_interrupted_and_resumed_with_the_penalty_matches_the_uninterrupted_one(
    tmp_path, optimizer, B
):
    cfg = _cfg(optimizer, 0.5, B=B, n_epochs=8)
    _, ref = _run(tmp_path / "ref", cfg)

    def log_then_raise(line):
        if line.startswith("[00006/"):
            raise _Interrupt

    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    with pytest.raises(_Interrupt):
        train(cfg, ds, net, tmp_path / "run", log=log_then_raise)
    saved = load_artefact(
        latest_checkpoint(cache_paths(tmp_path / "run").train),
        cfg.section_hash("data", "net", "train"),
        CPU,
    )
    assert 0 < saved["epoch"] < 8
    assert "neg_l2" in saved["history"]  # the checkpoint already carries the penalty's history
    net = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    _, resumed = train(cfg, ds, net, tmp_path / "run", **QUIET)
    assert resumed == ref
    assert len(resumed["neg_l2"]) == len(resumed["epoch"])


def test_an_ensemble_applies_the_penalty_per_member_and_sums_the_losses():
    ens = make_net(NetConfig(N=4, L=2, g=1.0, phi="tanh", seed=3, B=3), 2, 1, CPU, F64)
    assert isinstance(ens, EnsembleMLP)
    c = LossCoefficients(prior=0.1, rate=0.2, neg=0.3)
    loss, parts = compute_loss(ens, X, Y, c)
    assert parts["neg_l2"].shape == (3,)
    for b in range(3):
        single = compute_loss(ens.member(b), X, Y, c)[1]
        assert parts["neg_l2"][b].item() == pytest.approx(single["neg_l2"].item(), rel=1e-12)
        assert parts["loss"][b].item() == pytest.approx(single["loss"].item(), rel=1e-12)
    assert loss.item() == pytest.approx(parts["loss"].sum().item())


def test_an_ensemble_run_logs_neg_l2_with_a_member_axis(tmp_path):
    _, history = _run(tmp_path, _cfg("sgld", 0.5, B=3))
    assert all(len(entry) == 3 for entry in history["neg_l2"])


# ------------------------------------------------------------------------------- mean field


def test_the_mean_field_solve_refuses_a_negativity_penalty(tmp_path):
    cfg = _cfg("sgld", 0.5)
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net(cfg.net, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    with pytest.raises(ValueError, match="neg_lambda"):
        run_meanfield(cfg, ds, net, tmp_path, log=lambda s: None)
    assert not list(tmp_path.iterdir())  # refused before any file is written
    with pytest.raises(ValueError, match="neg_lambda"):
        _config_provenance(cfg)


def test_the_mean_field_provenance_is_still_derived_without_it():
    _config_provenance(_cfg("sgld", 0.0))


def test_the_linear_theory_refuses_a_negativity_penalty():
    from fct.linear_theory import theory_rate

    assert theory_rate(_cfg("sgld", 0.0)) == 1e-3
    with pytest.raises(ValueError, match="neg_lambda"):
        theory_rate(_cfg("sgld", 0.5))
