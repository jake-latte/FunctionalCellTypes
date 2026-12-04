"""Optional biases of the network (`net.bias`): h^l = W phi(h^{l-1}) + b_l and
Z = c_r V^T phi(h^L) / N + c. Off by default, where every net, hash and loss is as before."""

import math

import pytest
import torch
from pydantic import ValidationError

from fct.config import (
    BiasUnsupportedError,
    Config,
    DataConfig,
    NetConfig,
    TrainConfig,
)
from fct.data import make_dataset
from fct.exp import EXP_JSON_OMITTED_AT_DEFAULT, expand, preset, setting_config
from fct.model import MLP, EnsembleMLP, effective_weights, make_net
from fct.sgld import SGLD
from fct.spatial import SpatialConfig
from fct.train import (
    LossCoefficients,
    compute_loss,
    load_samples,
    load_trained,
    make_net_from_config,
    sample_net,
    train,
)

CPU, F64 = torch.device("cpu"), torch.float64
QUIET = {"log": lambda _: None}


def _net(bias: bool, L: int = 2, phi: str = "tanh", N: int = 4, seed: int = 0, D=(3, 2)) -> MLP:
    return make_net(NetConfig(N=N, L=L, phi=phi, seed=seed, bias=bias), *D, CPU, F64)


def _x(P: int = 5, D_in: int = 3, seed: int = 123) -> torch.Tensor:
    return torch.randn(P, D_in, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _fill_biases(net, seed: int = 7) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        net.b.copy_(torch.randn(net.b.shape, dtype=F64, generator=gen))
        net.c.copy_(torch.randn(net.c.shape, dtype=F64, generator=gen))


# --------------------------------------------------------------- 1. off: nothing changes


def test_bias_is_off_by_default_and_enters_the_hash_only_when_on():
    assert NetConfig().bias is False
    base = Config()
    explicit = Config(net=NetConfig(bias=False))
    on = Config(net=NetConfig(bias=True), train=TrainConfig(rate_lambda=1e-3))
    for sections in (("net",), ("data", "net", "train")):
        assert explicit.section_hash(*sections) == base.section_hash(*sections)
        assert on.section_hash(*sections) != base.section_hash(*sections)


@pytest.mark.parametrize("L", [1, 3])
def test_a_net_without_bias_has_only_its_weights(L):
    net = _net(False, L)
    names = {name for name, _ in net.named_parameters()}
    assert names == {"U", "V", *(f"J.{k}" for k in range(L - 1))}
    assert net.b is None and net.c is None and not net.has_bias


@pytest.mark.parametrize("L", [1, 3])
def test_biases_start_at_zero_and_leave_the_weight_draw_and_the_function_unchanged(L):
    plain, biased = _net(False, L), _net(True, L)
    assert biased.b.shape == (L, 4) and biased.c.shape == (2,)
    assert torch.equal(biased.b, torch.zeros(L, 4, dtype=F64))
    assert torch.equal(biased.c, torch.zeros(2, dtype=F64))
    for name, p in plain.named_parameters():
        assert torch.equal(p, dict(biased.named_parameters())[name])
    H0, Z0 = plain(_x())
    H1, Z1 = biased(_x())
    assert torch.equal(H0, H1) and torch.equal(Z0, Z1)


def test_the_parameter_order_is_the_state_dict_order():
    # The module's own parameters come before its submodule's (J), in the state dict as in the
    # optimiser's indices, which `fct.train._append_optim` pairs up.
    net = _net(True, 3)
    names = [name for name, _ in net.named_parameters()]
    assert names == ["U", "V", "b", "c", "J.0", "J.1"] == list(net.state_dict())


# --------------------------------------------------------------- the forward pass


@pytest.mark.parametrize("L", [1, 3])
def test_each_hidden_bias_adds_to_its_pre_activation_and_c_to_the_output(L):
    net, x = _net(True, L, phi="tanh", N=4), _x()
    net.readout_gain = 1.7  # c is not scaled by the gain
    _fill_biases(net)
    H, Z = net(x)
    assert torch.allclose(H[:, 0], x @ net.U.T / math.sqrt(3) + net.b[0])
    for layer in range(L - 1):
        expected = net.g / math.sqrt(4) * torch.tanh(H[:, layer]) @ net.J[layer].T
        assert torch.allclose(H[:, layer + 1], expected + net.b[layer + 1])
    assert torch.allclose(Z, 1.7 * torch.tanh(H[:, -1]) @ net.V / 4 + net.c)


def test_effective_weights_are_the_weights_alone():
    net = _net(True, 2)
    assert set(effective_weights(net)) == {"U", "J.0", "V"}


def test_from_weights_takes_both_biases_or_neither():
    net = _net(True, 2)
    _fill_biases(net)
    args = (net.U, list(net.J), net.V, net.g, net.phi)
    copy = MLP.from_weights(*args, b=net.b, c=net.c)
    assert copy.b.data_ptr() == net.b.data_ptr() and copy.c.data_ptr() == net.c.data_ptr()
    assert torch.equal(copy(_x())[1], net(_x())[1])
    with pytest.raises(ValueError, match="both"):
        MLP.from_weights(*args, b=net.b)
    with pytest.raises(ValueError, match="shape"):
        MLP.from_weights(*args, b=net.b[:1], c=net.c)
    with pytest.raises(ValueError, match="shape"):
        MLP.from_weights(*args, b=net.b, c=torch.zeros(5, dtype=F64))


def test_from_weights_refuses_biases_of_another_dtype_or_device():
    net = _net(True, 2)
    args = (net.U, list(net.J), net.V, net.g, net.phi)
    with pytest.raises(ValueError, match="dtype"):
        MLP.from_weights(*args, b=net.b.float(), c=net.c)
    # the meta device stands in for a GPU: a device other than U's, present on every machine
    with pytest.raises(ValueError, match="device"):
        MLP.from_weights(*args, b=net.b, c=torch.zeros(net.c.shape, dtype=F64, device="meta"))


def test_a_whitened_net_refuses_biases():
    """The config validator refuses biases with a spatial prior; this is the net's own check."""
    net = _net(True, 1)
    N, D_in, D_out = net.U.shape[0], net.U.shape[1], net.V.shape[1]
    factors = {
        "U": (torch.eye(N, dtype=F64), torch.eye(D_in, dtype=F64)),
        "V": (torch.eye(N, dtype=F64), torch.eye(D_out, dtype=F64)),
    }
    with pytest.raises(ValueError, match="whitened net has no biases"):
        MLP.from_weights(net.U, [], net.V, net.g, net.phi, whitening=factors, b=net.b, c=net.c)


# --------------------------------------------------------------- 2. the biases are learned


def _adam_fit(net: MLP, x: torch.Tensor, y: torch.Tensor, epochs: int, lr: float) -> float:
    """MSE after `epochs` full-batch Adam steps on the plain MSE (no penalties)."""
    params = [p for p in net.parameters() if p.requires_grad]
    optim = torch.optim.Adam(params, lr=lr)
    no_penalty = LossCoefficients(prior=0.0, rate=0.0)
    for _ in range(epochs):
        optim.zero_grad()
        loss, _ = compute_loss(net, x, y, no_penalty)
        loss.backward()
        optim.step()
    return compute_loss(net, x, y, no_penalty)[1]["mse"].item()


def test_a_linear_net_with_biases_fits_an_affine_map():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(64, 3, dtype=F64, generator=gen)
    x = x - x.mean(0)
    M = torch.randn(2, 3, dtype=F64, generator=gen)
    y = x @ M.T + torch.tensor([1.5, -2.0], dtype=F64)
    biased = make_net(NetConfig(N=16, L=1, phi="id", bias=True), 3, 2, CPU, F64)
    plain = make_net(NetConfig(N=16, L=1, phi="id"), 3, 2, CPU, F64)
    assert _adam_fit(biased, x, y, 3000, 1e-2) < 1e-10
    # Without the output offset the mean of y is out of reach: mse >= |mean y|^2 / D_out.
    assert _adam_fit(plain, x, y, 3000, 1e-2) > 1.0


def test_relu_uses_its_hidden_bias_for_a_kink_away_from_zero():
    # x symmetric with mean zero; the target's kink at x = 0.3 needs neurons shifted off zero,
    # which no positively homogeneous relu(u x) can provide, with or without the output bias c.
    x = torch.linspace(-1.0, 1.0, 81, dtype=F64)[:, None]
    y = torch.relu(x - 0.3)
    free = make_net(NetConfig(N=32, L=1, phi="relu", bias=True, seed=1), 1, 1, CPU, F64)
    frozen = make_net(NetConfig(N=32, L=1, phi="relu", bias=True, seed=1), 1, 1, CPU, F64)
    frozen.b.requires_grad_(False)
    mse_free = _adam_fit(free, x, y, 3000, 1e-2)
    mse_frozen = _adam_fit(frozen, x, y, 3000, 1e-2)
    assert mse_free < 1e-4
    assert mse_frozen > 30 * mse_free
    assert free.b.abs().max() > 0.1 and torch.equal(frozen.b, torch.zeros_like(frozen.b))


# --------------------------------------------------------------- 3. the penalties


def test_weight_l2_excludes_the_biases():
    net = _net(True, 3)
    before = net.weight_l2()
    _fill_biases(net)
    weights = sum(p.square().sum() for name, p in net.named_parameters() if name not in ("b", "c"))
    assert torch.equal(net.weight_l2(), before)
    assert torch.allclose(net.weight_l2(), weights)
    net.weight_l2().backward()
    assert net.b.grad is None and net.c.grad is None


def test_the_rate_penalty_includes_the_hidden_bias_through_h():
    # U = 0 and J = 0: every pre-activation is its bias, so with phi = id the rate term is
    # P sum_l |b_l|^2, and its gradient reaches b. V = 0 keeps the fit's gradient off b.
    net, P = _net(True, 3, phi="id"), 5
    with torch.no_grad():
        net.U.zero_()
        net.V.zero_()
        for J in net.J:
            J.zero_()
    _fill_biases(net)
    rate_only = LossCoefficients(prior=0.0, rate=1.0)
    loss, parts = compute_loss(net, _x(P), torch.zeros(P, 2, dtype=F64), rate_only)
    assert torch.allclose(parts["rate_l2"], P * net.b.square().sum())
    loss.backward()
    assert torch.allclose(net.b.grad, 2 * P * net.b.detach())  # d/db of P |b|^2


# --------------------------------------------------------------- 4. ensembles


def test_ensemble_members_hold_independent_biases():
    members = [_net(True, 2, seed=s) for s in range(3)]
    for s, m in enumerate(members):
        _fill_biases(m, seed=10 + s)
    ens = EnsembleMLP(members)
    assert ens.b.shape == (3, 2, 4) and ens.c.shape == (3, 2)
    H, Z = ens(_x())
    for j, m in enumerate(members):
        Hm, Zm = m(_x())
        assert torch.allclose(H[j], Hm) and torch.allclose(Z[j], Zm)
        back = ens.member(j)
        assert torch.equal(back.b, m.b) and torch.equal(back.c, m.c)
    assert not torch.equal(ens.b[0], ens.b[1])
    assert torch.allclose(ens.weight_l2(), torch.stack([m.weight_l2() for m in members]))


def test_an_ensemble_gradient_on_a_bias_is_its_members_own():
    members = [_net(True, 2, seed=s) for s in range(2)]
    for s, m in enumerate(members):
        _fill_biases(m, seed=20 + s)
    ens, x, y = EnsembleMLP(members), _x(), _x(5, 2, seed=9)
    coefficients = LossCoefficients(prior=0.1, rate=0.2)
    compute_loss(ens, x, y, coefficients)[0].backward()
    for j, m in enumerate(members):
        compute_loss(m, x, y, coefficients)[0].backward()
        assert torch.allclose(ens.b.grad[j], m.b.grad) and torch.allclose(ens.c.grad[j], m.c.grad)


def test_an_ensemble_refuses_members_that_differ_in_having_biases():
    with pytest.raises(ValueError, match="bias"):
        EnsembleMLP([_net(True, 2), _net(False, 2, seed=1)])


def test_make_net_builds_ensemble_members_with_biases():
    ens = make_net(NetConfig(N=4, L=2, B=3, bias=True), 3, 2, CPU, F64)
    assert isinstance(ens, EnsembleMLP) and ens.has_bias
    assert ens.b.shape == (3, 2, 4) and ens.c.shape == (3, 2)


def test_sgld_moves_the_biases_with_their_gradient_and_noise():
    net = _net(True, 2)
    before = {name: p.detach().clone() for name, p in net.named_parameters()}
    optim = SGLD(net.parameters(), lr=1e-3, beta=10.0)
    loss, _ = compute_loss(net, _x(), _x(5, 2, seed=3), LossCoefficients(prior=0.1, rate=0.1))
    loss.backward()
    optim.step()
    for name in ("b", "c"):
        assert not torch.equal(dict(net.named_parameters())[name], before[name])


# --------------------------------------------------------------- 5. checkpoints and samples


def _biased_cfg(**train_kw) -> Config:
    train_kw = {"n_epochs": 6, "log_int": 2, "save_int": 3, "lr": 1e-2, "seed": 4, **train_kw}
    return Config(
        data=DataConfig(P=12, D_in=3, d=2, embedding="linear", seed=1),
        net=NetConfig(N=6, L=2, phi="tanh", bias=True),
        train=TrainConfig(**train_kw),
        dtype="float64",
        device="cpu",
    )


def test_a_trained_biased_net_round_trips_through_final_pt(tmp_path):
    cfg = _biased_cfg()
    ds = make_dataset(cfg.data, CPU, F64)
    net = make_net_from_config(cfg, 3, 2, CPU, F64)
    trained, _ = train(cfg, ds, net, tmp_path, **QUIET)
    assert trained.b.abs().sum() > 0 and trained.c.abs().sum() > 0  # Adam moved them
    loaded, _ = load_trained(tmp_path, cfg, CPU, F64)
    for name, p in trained.named_parameters():
        assert torch.equal(dict(loaded.named_parameters())[name], p)


class Interrupt(Exception):
    pass


@pytest.mark.parametrize("optimizer", ["adam", "sgld"])
def test_a_resumed_biased_run_equals_an_uninterrupted_one(tmp_path, optimizer):
    sgld = {"optimizer": "sgld", "beta": 50.0, "lr": 1e-3 / 6, "rate_lambda": 1e-2}
    cfg = _biased_cfg(**(sgld if optimizer == "sgld" else {}))
    ds = make_dataset(cfg.data, CPU, F64)
    whole, _ = train(cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "a", **QUIET)

    def stop_at_four(line):
        if line.startswith("[00004"):
            raise Interrupt

    with pytest.raises(Interrupt):
        train(cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "b", log=stop_at_four)
    resumed, _ = train(cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path / "b", **QUIET)
    for name, p in whole.named_parameters():
        assert torch.equal(dict(resumed.named_parameters())[name], p)


def test_samples_round_trip_the_biases(tmp_path):
    cfg = _biased_cfg(
        optimizer="sgld",
        beta=50.0,
        lr=1e-3 / 6,
        rate_lambda=1e-2,
        member_noise=True,
        sample_int=3,
    )
    cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"B": 2})})
    ds = make_dataset(cfg.data, CPU, F64)
    trained, _ = train(cfg, ds, make_net_from_config(cfg, 3, 2, CPU, F64), tmp_path, **QUIET)
    samples = load_samples(tmp_path, cfg)
    last = samples[-1]
    assert set(last.params) == {"U", "V", "J.0", "b", "c"}
    net = sample_net(cfg, last)
    for name in ("b", "c"):
        expected = dict(trained.named_parameters())[name].to(torch.float32).to(F64)
        assert torch.equal(dict(net.named_parameters())[name], expected)
    member = sample_net(cfg, last, member=1)
    assert torch.equal(member.c, net.c[1])


def test_a_bias_free_checkpoint_loads_without_bias_and_is_refused_with_it():
    plain_cfg = Config(net=NetConfig(N=4, L=2), dtype="float64", device="cpu")
    old_state = dict(make_net_from_config(plain_cfg, 3, 2, CPU, F64).state_dict())
    assert set(old_state) == {"U", "V", "J.0"}  # what every checkpoint so far holds
    make_net_from_config(plain_cfg, 3, 2, CPU, F64).load_state_dict(old_state)
    biased_cfg = Config(
        net=NetConfig(N=4, L=2, bias=True), train=TrainConfig(), dtype="float64", device="cpu"
    )
    with pytest.raises(RuntimeError, match="Missing key"):
        make_net_from_config(biased_cfg, 3, 2, CPU, F64).load_state_dict(old_state)


# --------------------------------------------------------------- 6. refusals


def test_sgld_with_biases_needs_a_rate_penalty():
    with pytest.raises(ValidationError, match="rate_lambda"):
        Config(
            net=NetConfig(bias=True),
            train=TrainConfig(optimizer="sgld", rate_lambda=0.0),
        )
    Config(net=NetConfig(bias=True), train=TrainConfig(optimizer="sgld", rate_lambda=1e-3))
    Config(net=NetConfig(bias=True), train=TrainConfig(optimizer="adam", rate_lambda=0.0))


def test_a_spatial_prior_refuses_biases():
    with pytest.raises(ValidationError, match="bias"):
        Config(net=NetConfig(bias=True), spatial=SpatialConfig())


def _linear_biased_cfg() -> tuple[Config, object]:
    cfg = Config(
        data=DataConfig(task="linear_teacher", P=8, D_in=6, n_latents=2, seed=0),
        net=NetConfig(N=8, L=1, phi="id", bias=True),
        train=TrainConfig(optimizer="sgld", beta=10.0, rate_lambda=1e-2, lr=1e-4),
        dtype="float64",
        device="cpu",
    )
    return cfg, make_dataset(cfg.data, CPU, F64)


def test_the_mean_field_refuses_biases(tmp_path):
    from fct.meanfield import config_linear_problem, run_meanfield, run_theory_meanfield

    cfg, ds = _linear_biased_cfg()
    with pytest.raises(BiasUnsupportedError, match="net.bias"):
        config_linear_problem(cfg, ds)
    with pytest.raises(BiasUnsupportedError, match="net.bias"):
        run_theory_meanfield(cfg, ds, tmp_path, log=QUIET["log"])
    with pytest.raises(BiasUnsupportedError, match="net.bias"):
        run_meanfield(cfg, ds, make_net_from_config(cfg, 6, 2, CPU, F64), tmp_path)
    assert not (tmp_path / "meanfield").exists()


def test_the_mean_field_solve_refuses_a_net_with_biases():
    from fct.activations import identity
    from fct.config import MeanFieldConfig
    from fct.meanfield import solve

    cfg, ds = _linear_biased_cfg()
    net = make_net_from_config(cfg, 6, 2, CPU, F64)
    with pytest.raises(BiasUnsupportedError, match="bias"):
        solve(ds.x, ds.y, 1, 1.0, 0.01, identity, 1.0, MeanFieldConfig(), net=net, gamma=0.25)


def _spatial_biased_cfg() -> tuple[Config, object]:
    """A biased net with a spatial prior. `model_copy` skips the validator that refuses this
    pair, so what is tested is each reader's own refusal."""
    cfg, ds = _linear_biased_cfg()
    return cfg.model_copy(update={"spatial": SpatialConfig()}), ds


def test_the_gibbs_sampler_refuses_biases():
    from fct.gibbs import problem_from_config

    cfg, ds = _spatial_biased_cfg()
    with pytest.raises(BiasUnsupportedError, match="the Gibbs sampler"):
        problem_from_config(cfg, ds)


def test_the_spatial_mean_field_inputs_refuse_biases():
    from fct.spatial_meanfield import spatial_meanfield_inputs

    cfg, ds = _spatial_biased_cfg()
    with pytest.raises(BiasUnsupportedError, match="the spatial mean field"):
        spatial_meanfield_inputs(cfg, ds)


def test_the_cli_reports_a_bias_refusal_in_one_line(tmp_path, monkeypatch, capsys):
    """run_setting is a stub raising the refusal, to test the CLI's mapping of it alone."""
    from fct import cli
    from fct.config import refuse_bias

    def refuse(*args, **kwargs):
        refuse_bias(NetConfig(bias=True), "the stub")

    monkeypatch.setattr(cli, "run_setting", refuse)
    monkeypatch.setattr(cli, "_load_exp", lambda root: None)
    assert cli.main(["exp", "run", str(tmp_path), "--index", "0", "--stage", "solve"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "net.bias" in err and "\n" not in err


def test_the_linear_theory_refuses_biases():
    from fct.linear_theory import network_parameters

    cfg, ds = _linear_biased_cfg()
    with pytest.raises(BiasUnsupportedError, match="net.bias"):
        network_parameters(cfg, ds)


def test_the_hidden_features_of_bare_weights_refuse_biases():
    from fct.large_data import hidden_features

    net = _net(True, 1)
    with pytest.raises(ValueError, match=r"got also \['b', 'c'\]"):
        hidden_features(dict(net.state_dict()), _x(), phi=torch.tanh)


# --------------------------------------------------------------- experiments


def test_an_experiment_passes_bias_to_its_settings_and_omits_it_at_the_default():
    assert EXP_JSON_OMITTED_AT_DEFAULT["bias"] is False
    exp = preset("tiny")
    assert not exp.bias
    assert not setting_config(exp, expand(exp)[0]).net.bias
    on = exp.model_copy(update={"bias": True})
    assert setting_config(on, expand(on)[0]).net.bias
