"""Online learning (`train.batch_size`): every step each member draws a fresh batch from the
task's law, with the reference dataset's fixed structure (S, M, the teacher maps); the loss is
the batch mean, an unbiased estimate of the population loss. The reference dataset (data.P
samples of data.seed) is the fixed evaluation set and is never trained on."""

import math

import pytest
import torch
from pydantic import ValidationError

import fct.online
import fct.train
from fct.cache import cache_paths, latest_checkpoint, load_artefact
from fct.config import (
    Config,
    DataConfig,
    NetConfig,
    OnlineUnsupportedError,
    TrainConfig,
)
from fct.data import make_dataset
from fct.model import EnsembleMLP, make_net
from fct.online import DataStreams, data_stream_seed, data_stream_seeds, make_data_streams
from fct.tasks import ONLINE_TASKS, draw_batch
from fct.train import (
    LossCoefficients,
    compute_loss,
    extend_trained,
    load_trained,
    loss_coefficients,
    train,
    with_ensemble_size,
)

CPU, F64 = torch.device("cpu"), torch.float64
QUIET = {"log": lambda s: None}
DIMS, RADII = [1, 2], [0.5, 1.0]
K = sum(DIMS)
LAMBDAS = [a**2 / (d + 2) for d, a in zip(DIMS, RADII, strict=True)]


def _toy_data(**kw) -> DataConfig:
    fields = {
        "task": "toy",
        "P": 64,
        "D_in": K,
        "toy_sector_dims": DIMS,
        "toy_sector_radii": RADII,
        "seed": 3,
    }
    return DataConfig(**{**fields, **kw})


def _teacher_data(**kw) -> DataConfig:
    fields = {"task": "linear_teacher", "P": 32, "D_in": 5, "n_latents": 2, "seed": 1}
    return DataConfig(**{**fields, **kw})


def _cfg(batch_size=16, optimizer="adam", B=1, n_epochs=6, data=None, **train_kw) -> Config:
    train_fields = {
        "n_epochs": n_epochs,
        "lr": 1e-2 if optimizer == "adam" else 1e-4,
        "weight_lambda": 1e-3,
        "rate_lambda": 1e-2,
        "log_int": 1,
        "save_int": 2,
        "optimizer": optimizer,
        "beta": 100.0,
        "batch_size": batch_size,
    }
    return Config(
        data=_toy_data() if data is None else data,
        net=NetConfig(N=6, L=1, phi="id", B=B, seed=2),
        train=TrainConfig(**{**train_fields, **train_kw}),
        dtype="float64",
        device="cpu",
    )


def _setup(cfg: Config):
    ds = make_dataset(cfg.data, CPU, F64)
    return ds, fct.train._net_for(cfg, ds)


# ------------------------------------------------------------------------------------ config
def test_batch_size_defaults_to_none_which_is_full_batch():
    tc = TrainConfig()
    assert tc.batch_size is None and not tc.online
    assert TrainConfig(batch_size=256).online
    assert loss_coefficients(tc).per_sample is False
    assert loss_coefficients(TrainConfig(batch_size=8)).per_sample is True


def test_batch_size_is_hashed_only_when_set():
    off = Config(data=_toy_data())
    explicit = Config(data=_toy_data(), train=TrainConfig(batch_size=None))
    on = Config(data=_toy_data(), train=TrainConfig(batch_size=256))
    sections = ("data", "net", "train")
    assert off.section_hash(*sections) == explicit.section_hash(*sections)
    assert off.section_hash(*sections) != on.section_hash(*sections)
    assert on.section_hash(*sections) != Config(
        data=_toy_data(), train=TrainConfig(batch_size=128)
    ).section_hash(*sections)


def test_batch_size_must_be_positive():
    with pytest.raises(ValidationError):
        TrainConfig(batch_size=0)


@pytest.mark.parametrize(
    "data",
    [
        DataConfig(task="position"),
        DataConfig(task="object_action", D_in=50),
        DataConfig(task="what_where", D_in=81),
    ],
)
def test_online_refuses_a_task_without_a_per_step_sampler(data):
    with pytest.raises(ValidationError, match="batch_size"):
        Config(data=data, train=TrainConfig(batch_size=8))
    Config(data=data)  # full batch is fine


def test_online_refuses_a_centred_linear_teacher():
    with pytest.raises(ValidationError, match="center"):
        Config(data=_teacher_data(center=True), train=TrainConfig(batch_size=8))


def test_the_online_tasks():
    assert set(ONLINE_TASKS) == {"toy", "linear_teacher"}


# ----------------------------------------------------------------------------------- sampler
def test_a_toy_batch_has_the_reference_s_and_m_and_the_ball_law():
    cfg = _toy_data()
    ref = make_dataset(cfg, CPU, F64)
    gen = torch.Generator().manual_seed(11)
    n = 100_000
    x, y = draw_batch(cfg, ref, n, gen)
    assert x.shape == (n, K) and y.shape == (n, K) and x.dtype == F64
    torch.testing.assert_close(y, x @ ref.extras["M"].T, rtol=0, atol=0)
    blocks = (x @ ref.extras["S"]).split(DIMS, dim=1)  # sector basis: z~ = S^T z
    for block, d, a, lam in zip(blocks, DIMS, RADII, LAMBDAS, strict=True):
        assert (block.norm(dim=1) <= a + 1e-12).all()
        assert block.norm(dim=1).max() > 0.99 * a  # the support is reached
        cov = block.T @ block / n
        # SE of a second moment <= sqrt(3 / n) lam (as in test_toy_task)
        tol = 5 * lam * math.sqrt(3 / n)
        assert (cov - lam * torch.eye(d, dtype=F64)).abs().max() <= tol
    cross = blocks[0].T @ blocks[1] / n
    assert cross.abs().max() <= 5 * math.sqrt(LAMBDAS[0] * LAMBDAS[1] / n)


def test_consecutive_batches_are_fresh_and_a_seed_replays_them():
    cfg = _toy_data()
    ref = make_dataset(cfg, CPU, F64)
    gen = torch.Generator().manual_seed(11)
    a, b = draw_batch(cfg, ref, 8, gen)[0], draw_batch(cfg, ref, 8, gen)[0]
    assert not torch.equal(a, b)
    again = torch.Generator().manual_seed(11)
    assert torch.equal(draw_batch(cfg, ref, 8, again)[0], a)


def test_a_linear_teacher_batch_uses_the_reference_maps_and_bounds():
    cfg = _teacher_data(latent_min=[-1.0, 0.0], latent_max=[1.0, 2.0])
    ref = make_dataset(cfg, CPU, F64)
    x, y = draw_batch(cfg, ref, 5000, torch.Generator().manual_seed(4))
    z = torch.linalg.lstsq(ref.extras["W_X"], x.T).solution.T  # W_X has full column rank
    torch.testing.assert_close(y, z @ ref.extras["W_Y"].T)
    assert (z[:, 0] >= -1 - 1e-9).all() and (z[:, 0] <= 1 + 1e-9).all()
    assert (z[:, 1] >= -1e-9).all() and (z[:, 1] <= 2 + 1e-9).all()
    assert z[:, 1].mean().item() == pytest.approx(1.0, abs=0.05)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# Sectors of dimension 3 and 5 make the ball's radius u^(1/d) a real power, which the CPU
# rounds by the element's place in a buffer if it runs on the stacked members; an odd n puts
# elements in a vectorised loop's scalar tail.
_ODD_TOY = _toy_data(D_in=9, toy_sector_dims=[1, 3, 5], toy_sector_radii=[0.5, 1.0, 2.0])


@pytest.mark.parametrize("dtype", [torch.float32, F64], ids=["f32", "f64"])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "data", [_toy_data(), _ODD_TOY, _teacher_data()], ids=["toy", "toy135", "teacher"]
)
def test_a_batched_draw_gives_each_member_exactly_its_own_draw(device, data, dtype):
    """Member b's samples from a draw of many members are those its generator gives alone,
    bit for bit, whatever the number of members, and the toy's are `_uniform_ball`'s."""
    from fct.tasks import _uniform_ball, draw_batches

    ref = make_dataset(data, torch.device(device), dtype)
    seeds = range(5, 12)

    def gens():
        return [torch.Generator(device=device).manual_seed(s) for s in seeds]

    for n in (7, 33):
        x, y = draw_batches(data, ref, n, gens())
        for b, g in enumerate(gens()):
            alone = draw_batch(data, ref, n, g)
            assert torch.equal(alone.x, x[b]) and torch.equal(alone.y, y[b]), (n, b)
    if data.task == "toy":  # the samples are the ball law's own draws, mapped by S
        g = torch.Generator(device=device).manual_seed(5)
        dims, radii = data.toy_sector_dims, data.toy_sector_radii
        blocks = [_uniform_ball(d, a, 7, g, dtype) for d, a in zip(dims, radii, strict=True)]
        x = draw_batch(data, ref, 7, torch.Generator(device=device).manual_seed(5)).x
        assert torch.equal(x, torch.cat(blocks, dim=1) @ ref.extras["S"].T)


def test_draw_batch_refuses_a_task_without_a_sampler():
    cfg = DataConfig(task="what_where", D_in=81, P=8)
    ref = make_dataset(cfg, CPU, F64)
    with pytest.raises(ValueError, match="what_where"):
        draw_batch(cfg, ref, 4, torch.Generator().manual_seed(0))


# ----------------------------------------------------------------------------------- streams
def test_stream_seeds_depend_on_the_data_seed_the_train_seed_and_the_member():
    seeds = {data_stream_seed(d, t, b) for d in (0, 1) for t in (0, 1) for b in (0, 1, 2)}
    assert len(seeds) == 12
    assert all(0 <= s < 2**32 for s in seeds)
    assert data_stream_seed(0, 0, 1) == data_stream_seed(0, 0, 1)


def test_stream_seeds_refuse_two_members_on_one_stream(monkeypatch):
    monkeypatch.setattr(fct.online, "data_stream_seed", lambda d, t, b: 7)
    with pytest.raises(ValueError, match="members 0 and 1"):
        data_stream_seeds(0, 0, range(2))


def test_stream_seeds_refuse_a_stream_that_replays_the_evaluation_set(monkeypatch):
    monkeypatch.setattr(fct.online, "data_stream_seed", lambda d, t, b: 5 + b)
    with pytest.raises(ValueError, match="evaluation set"):
        data_stream_seeds(6, 0, range(2))


def test_members_streams_are_independent_and_depend_on_the_member_alone():
    cfg = _cfg(B=3)
    ref = make_dataset(cfg.data, CPU, F64)
    whole = make_data_streams(cfg, ref, range(3), CPU, member_axis=True)
    x, y = whole.draw()
    assert x.shape == (3, 16, K) and y.shape == (3, 16, K)
    assert not torch.equal(x[0], x[1]) and not torch.equal(x[1], x[2])
    # member 2 alone (as an extension's staging run builds it) draws what it draws in the whole
    alone = make_data_streams(cfg, ref, range(2, 3), CPU, member_axis=True)
    assert torch.equal(alone.draw()[0][0], x[2])
    # a single network is member 0, without a member axis
    single = make_data_streams(cfg, ref, range(1), CPU, member_axis=False)
    assert torch.equal(single.draw()[0], x[0])


def test_a_stream_state_round_trips():
    cfg = _cfg(B=2)
    ref = make_dataset(cfg.data, CPU, F64)
    streams = make_data_streams(cfg, ref, range(2), CPU, member_axis=True)
    streams.draw()
    state = streams.state()
    expected = streams.draw()
    fresh = make_data_streams(cfg, ref, range(2), CPU, member_axis=True)
    fresh.load_state(state)
    assert all(torch.equal(a, b) for a, b in zip(fresh.draw(), expected, strict=True))
    with pytest.raises(ValueError, match="2 members"):
        fresh.load_state(state[:1])


def test_a_single_network_takes_one_stream():
    cfg = _cfg()
    ref = make_dataset(cfg.data, CPU, F64)
    gens = [torch.Generator().manual_seed(s) for s in (1, 2)]
    with pytest.raises(ValueError, match="one"):
        DataStreams(cfg.data, ref, 4, gens, member_axis=False)


# -------------------------------------------------------------------------------------- loss
# One hidden layer, N = 3, D_in = 2, inputs x = I: the pre-activations are h = U^T / sqrt(2),
# so U = sqrt(2) H^T makes them exactly H (P = 2, N = 3), as in test_neg_penalty.
H = torch.tensor([[1.0, -2.0, 0.5], [-0.5, 3.0, -1.5]], dtype=F64)
X = torch.eye(2, dtype=F64)
U = (H.T * math.sqrt(2)).contiguous()
V = torch.tensor([[0.3], [-0.2], [0.1]], dtype=F64)
Y = torch.tensor([[0.2], [-0.1]], dtype=F64)


def test_the_per_sample_loss_is_the_batch_mean_by_hand():
    from fct.model import MLP

    net = MLP.from_weights(U.clone(), [], V.clone(), 1.0, torch.tanh)
    c = LossCoefficients(prior=0.1, rate=0.2, neg=0.3, per_sample=True)
    _, parts = compute_loss(net, X, Y, c)
    rates = torch.tanh(H)
    rate_mean = rates.square().sum().item() / 2  # sum over neurons, mean over the 2 samples
    neg_mean = rates.clamp(max=0).square().sum().item() / 2
    mse = (Y - rates @ V / 3).square().mean().item()
    w2 = U.square().sum().item() + V.square().sum().item()
    assert parts["rate_l2"].item() == pytest.approx(rate_mean, rel=1e-12)
    assert parts["neg_l2"].item() == pytest.approx(neg_mean, rel=1e-12)
    assert parts["mse"].item() == pytest.approx(mse, rel=1e-12)
    expected = 1.5 * mse + 0.1 * w2 + 0.2 * rate_mean + 0.3 * neg_mean
    assert parts["loss"].item() == pytest.approx(expected, rel=1e-12)
    # the full-batch convention sums the rate over the samples
    _, summed = compute_loss(net, X, Y, LossCoefficients(prior=0.1, rate=0.2, neg=0.3))
    assert summed["rate_l2"].item() == pytest.approx(2 * rate_mean, rel=1e-12)


def _sigma_points(ref) -> torch.Tensor:
    """2K points +-sqrt(K) Sigma^{1/2} e_k: mean 0 and covariance Sigma, so the mean over them
    of any quadratic in x is its expectation under the toy law."""
    S = ref.extras["S"]
    lam = torch.repeat_interleave(ref.extras["lambdas"], ref.extras["sector_dims"])
    root = S @ torch.diag(lam.sqrt()) @ S.T
    return math.sqrt(K) * torch.cat([root, -root])


def test_the_batch_gradient_is_unbiased_for_the_population_loss():
    """For phi = id the loss is quadratic in x, so the population loss is the per-sample loss on
    the sigma points exactly; the mean of many batch gradients must match its gradient within
    Monte Carlo error."""
    cfg = _cfg()
    ref = make_dataset(cfg.data, CPU, F64)
    net = make_net(NetConfig(N=4, L=1, phi="id", seed=5, bias=True), K, K, CPU, F64)
    with torch.no_grad():  # biases away from 0, so their gradients are tested too
        net.b.normal_(generator=torch.Generator().manual_seed(1))
        net.c.normal_(generator=torch.Generator().manual_seed(2))
    coeffs = LossCoefficients(prior=0.05, rate=0.3, per_sample=True)

    def gradient(x, y) -> torch.Tensor:
        net.zero_grad()
        compute_loss(net, x, y, coeffs)[0].backward()
        return torch.cat([p.grad.flatten() for p in net.parameters()])

    points = _sigma_points(ref)
    population = gradient(points, points @ ref.extras["M"].T)
    gen = torch.Generator().manual_seed(9)
    draws = torch.stack([gradient(*draw_batch(cfg.data, ref, 32, gen)) for _ in range(800)])
    mean, se = draws.mean(0), draws.std(0) / math.sqrt(len(draws))
    assert ((mean - population).abs() <= 5 * se + 1e-12).all()


# ------------------------------------------------------------------------------ ensemble net
def test_an_ensemble_takes_one_batch_per_member():
    ens = make_net(NetConfig(N=5, L=2, phi="tanh", seed=1, B=3, bias=True), K, 2, CPU, F64)
    assert isinstance(ens, EnsembleMLP)
    x = torch.randn(3, 7, K, dtype=F64, generator=torch.Generator().manual_seed(0))
    H, Z = ens(x)
    assert H.shape == (3, 7, 2, 5) and Z.shape == (3, 7, 2)
    for b in range(3):
        h, z = ens.member(b)(x[b])
        torch.testing.assert_close(H[b], h)
        torch.testing.assert_close(Z[b], z)
    with pytest.raises(ValueError, match="B=3"):
        ens(x[:2])


# ---------------------------------------------------------------------------------- training
class _Interrupt(Exception):
    pass


def _record_batches(monkeypatch) -> list[torch.Tensor]:
    """The x of every loss the training steps compute, in order."""
    seen: list[torch.Tensor] = []
    real = fct.train.compute_loss

    def recording(net, x, y, coefficients, weight_penalty=None):
        seen.append(x)
        return real(net, x, y, coefficients, weight_penalty)

    monkeypatch.setattr(fct.train, "compute_loss", recording)
    return seen


@pytest.mark.parametrize("B", [1, 2])
def test_every_step_trains_on_a_fresh_batch_never_on_the_evaluation_set(tmp_path, monkeypatch, B):
    cfg = _cfg(B=B, n_epochs=5)
    ds, net = _setup(cfg)
    seen = _record_batches(monkeypatch)
    train(cfg, ds, net, tmp_path, **QUIET)
    assert len(seen) == 5
    streams = make_data_streams(cfg, ds, range(B), CPU, member_axis=B > 1)
    for x in seen:
        assert x.shape == ((B, 16, K) if B > 1 else (16, K))
        assert torch.equal(x, streams.draw()[0])  # the members' streams, in order
        assert x.untyped_storage().data_ptr() != ds.x.untyped_storage().data_ptr()
    flat = [tuple(row.tolist()) for x in seen for row in x.reshape(-1, K)]
    assert not {tuple(r.tolist()) for r in ds.x} & set(flat)  # no evaluation sample trained on
    assert len(set(flat)) == len(flat)  # every sample is new
    assert torch.equal(make_dataset(cfg.data, CPU, F64).x, ds.x)  # the evaluation set is fixed


def test_a_full_batch_run_trains_on_the_dataset(tmp_path, monkeypatch):
    cfg = _cfg(batch_size=None, n_epochs=3)
    ds, net = _setup(cfg)
    seen = _record_batches(monkeypatch)
    train(cfg, ds, net, tmp_path, **QUIET)
    assert len(seen) == 3 and all(x is ds.x for x in seen)
    final = cache_paths(tmp_path).train / "final.pt"
    assert "data_streams" not in load_artefact(final, fct.train.train_hash(cfg), CPU)["rng_state"]


def _same_parameters(a, b) -> None:
    for (name, p), (_, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert torch.equal(p, q), name


@pytest.mark.parametrize("optimizer", ["adam", "sgld"])
@pytest.mark.parametrize("B", [1, 2])
def test_an_interrupted_online_run_resumes_exactly(tmp_path, optimizer, B):
    cfg = _cfg(optimizer=optimizer, B=B, n_epochs=8)
    ds, net = _setup(cfg)
    ref_net, ref = train(cfg, ds, net, tmp_path / "ref", **QUIET)

    def log_then_raise(line):
        if line.startswith("[00005/"):
            raise _Interrupt

    _, net = _setup(cfg)
    with pytest.raises(_Interrupt):
        train(cfg, ds, net, tmp_path / "run", log=log_then_raise)
    saved = load_artefact(
        latest_checkpoint(cache_paths(tmp_path / "run").train), fct.train.train_hash(cfg), CPU
    )
    assert saved["epoch"] == 4 and len(saved["rng_state"]["data_streams"]) == B
    _, net = _setup(cfg)
    resumed_net, resumed = train(cfg, ds, net, tmp_path / "run", **QUIET)
    assert resumed == ref
    _same_parameters(ref_net, resumed_net)


def test_a_checkpoint_without_data_streams_is_refused_by_an_online_run(tmp_path):
    from fct.cache import write_checkpoint

    cfg = _cfg(n_epochs=4)
    ds, net = _setup(cfg)
    optim = fct.train._make_optimiser(net, cfg.train, range(1))
    streams = make_data_streams(cfg, ds, range(1), CPU, member_axis=False)
    payload = fct.train._payload(net, optim, fct.train._new_history(False, cfg.train), 2, streams)
    del payload["rng_state"]["data_streams"]
    write_checkpoint(cache_paths(tmp_path).train, "ckpt_", 2, payload, fct.train.train_hash(cfg))
    with pytest.raises(ValueError, match="data stream"):
        train(cfg, ds, net, tmp_path, **QUIET)


def test_an_ensemble_member_trains_as_the_single_network_on_its_own_stream(tmp_path):
    cfg = _cfg(B=2, n_epochs=6)
    ds, ens = _setup(cfg)
    ens, hist = train(cfg, ds, ens, tmp_path / "ens", **QUIET)
    single_cfg = with_ensemble_size(cfg, 1)
    _, net = _setup(single_cfg)
    net, single = train(single_cfg, ds, net, tmp_path / "one", **QUIET)
    torch.testing.assert_close(ens.U[0], net.U, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(ens.V[0], net.V, rtol=1e-10, atol=1e-12)
    assert hist["mse"][-1][0] == pytest.approx(single["mse"][-1], rel=1e-9)
    assert hist["mse"][-1][0] != hist["mse"][-1][1]  # the other member saw other data


@pytest.mark.parametrize(
    "optimizer, kw", [("adam", {}), ("sgld", {"member_noise": True})], ids=["adam", "sgld"]
)
def test_an_extended_online_ensemble_equals_a_from_scratch_one(tmp_path, optimizer, kw):
    big = _cfg(optimizer=optimizer, B=3, n_epochs=4, **kw)
    small = with_ensemble_size(big, 2)
    ds, net = _setup(small)
    train(small, ds, net, tmp_path / "ext", **QUIET)
    grown, grown_hist = extend_trained(big, ds, tmp_path / "ext", **QUIET)
    _, net = _setup(big)
    scratch, scratch_hist = train(big, ds, net, tmp_path / "scratch", **QUIET)
    _same_parameters(grown, scratch)
    assert grown_hist == scratch_hist
    final = cache_paths(tmp_path / "ext").train / "final.pt"
    payload = load_artefact(final, fct.train.train_hash(big), CPU)
    assert len(payload["rng_state"]["data_streams"]) == 3


@pytest.mark.parametrize("B, grown", [(2, 3), (2, 5)])
def test_an_extension_equals_a_from_scratch_run_with_real_power_radii(tmp_path, B, grown):
    """Regression: with a 3-dim sector and an odd batch on the CPU, a staging run of fewer
    members must still draw each member's batches exactly as the whole ensemble does."""
    data = _toy_data(D_in=4, toy_sector_dims=[3, 1], toy_sector_radii=[1.0, 0.5])
    big = _cfg(B=grown, n_epochs=4, batch_size=7, data=data)
    small = with_ensemble_size(big, B)
    ds, net = _setup(small)
    train(small, ds, net, tmp_path / "ext", **QUIET)
    extended, extended_hist = extend_trained(big, ds, tmp_path / "ext", **QUIET)
    _, net = _setup(big)
    scratch, scratch_hist = train(big, ds, net, tmp_path / "scratch", **QUIET)
    _same_parameters(extended, scratch)
    assert extended_hist == scratch_hist


def test_adam_online_learns_the_population_optimum_of_a_linear_toy(tmp_path):
    """phi = id, L = 1, no rate penalty and a negligible prior: the population optimum is the
    end-to-end map A = V^T U / (N sqrt(K)) = M, which fresh samples reach."""
    cfg = _cfg(
        n_epochs=1500,
        batch_size=64,
        lr=1e-2,
        rate_lambda=0.0,
        weight_lambda=1e-8,
        log_int=500,
        save_int=1500,
    )
    ds, net = _setup(cfg)
    net, _ = train(cfg, ds, net, tmp_path, **QUIET)
    A = net.V.T @ net.U / (cfg.net.N * math.sqrt(K))
    M = ds.extras["M"]
    assert (torch.linalg.norm(A - M) / torch.linalg.norm(M)).item() < 0.02
    with torch.no_grad():
        _, z = net(ds.x)  # the evaluation set, never trained on
    assert (ds.y - z).square().mean().item() < 1e-3 * ds.y.square().mean().item()


def test_an_sgld_online_run_stays_finite(tmp_path):
    cfg = Config(
        data=_toy_data(),
        net=NetConfig(N=8, L=1, phi="tanh", B=2, bias=True, seed=0),
        train=TrainConfig(
            n_epochs=60, lr=1e-4, beta=50.0, weight_lambda=1e-2, rate_lambda=1e-1,
            neg_lambda=1.0, optimizer="sgld", member_noise=True, batch_size=32, log_int=10,
            save_int=30,
        ),
        dtype="float64",
        device="cpu",
    )  # fmt: skip
    ds, net = _setup(cfg)
    net, hist = train(cfg, ds, net, tmp_path, **QUIET)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    assert all(math.isfinite(v) for key in ("loss", "grad_norm") for e in hist[key] for v in e)
    _, loaded = load_trained(tmp_path, cfg, CPU, F64)
    assert loaded == hist


def _biased_sgld_cfg(n_epochs: int) -> Config:
    return Config(
        data=_toy_data(),
        net=NetConfig(N=8, L=1, phi="relu", B=2, bias=True, seed=1),
        train=TrainConfig(
            n_epochs=n_epochs, lr=1e-4, beta=50.0, weight_lambda=1e-2, rate_lambda=1e-1,
            bias_var=0.5, optimizer="sgld", member_noise=True, batch_size=16, log_int=1,
            save_int=2,
        ),
        dtype="float64",
        device="cpu",
    )  # fmt: skip


def test_an_online_sgld_run_with_biases_is_finite_and_resumes_exactly(tmp_path):
    cfg = _biased_sgld_cfg(8)
    ds, net = _setup(cfg)
    ref_net, ref = train(cfg, ds, net, tmp_path / "ref", **QUIET)
    assert all(torch.isfinite(p).all() for p in ref_net.parameters())
    assert all(math.isfinite(v) for e in ref["bias_l2"] for v in e)

    def log_then_raise(line):
        if line.startswith("[00005/"):
            raise _Interrupt

    _, net = _setup(cfg)
    with pytest.raises(_Interrupt):
        train(cfg, ds, net, tmp_path / "run", log=log_then_raise)
    _, net = _setup(cfg)
    resumed_net, resumed = train(cfg, ds, net, tmp_path / "run", **QUIET)
    assert resumed == ref
    _same_parameters(ref_net, resumed_net)


def test_the_bias_prior_is_not_divided_by_the_samples_online():
    cfg = _biased_sgld_cfg(1)
    ds, net = _setup(cfg)
    with torch.no_grad():
        net.b.fill_(0.3)
        net.c.fill_(-0.2)
    online = loss_coefficients(cfg.train)
    full = loss_coefficients(cfg.train.model_copy(update={"batch_size": None}))
    _, per_sample = compute_loss(net, ds.x, ds.y, online)
    _, summed = compute_loss(net, ds.x, ds.y, full)
    torch.testing.assert_close(per_sample["bias_l2"], net.bias_l2().detach())
    torch.testing.assert_close(per_sample["bias_l2"], summed["bias_l2"])
    P = ds.x.shape[0]
    torch.testing.assert_close(per_sample["rate_l2"] * P, summed["rate_l2"])
    torch.testing.assert_close(per_sample["weight_l2"], summed["weight_l2"])


def _whitened_online_cfg() -> Config:
    from fct.spatial import SpatialConfig

    return Config(
        data=_teacher_data(),
        net=NetConfig(N=6, L=1, phi="id", init="prior"),
        train=TrainConfig(
            n_epochs=2, lr=1e-5, beta=10.0, weight_lambda=1.0, rate_lambda=1.0,
            optimizer="sgld", batch_size=8, log_int=1, save_int=2,
        ),
        spatial=SpatialConfig(parametrisation="whitened"),
        dtype="float64",
        device="cpu",
    )  # fmt: skip


def test_the_sgld_start_check_reads_the_per_sample_loss_on_the_evaluation_set(tmp_path):
    cfg = _whitened_online_cfg()
    ds, net = _setup(cfg)
    penalty = fct.train.make_weight_penalty(cfg, net)
    coeffs = loss_coefficients(cfg.train)
    assert coeffs.per_sample

    def lambda_max(c: LossCoefficients) -> float:
        return fct.train.largest_hessian_eigenvalue(
            lambda: compute_loss(net, ds.x, ds.y, c, penalty)[0], net.parameters()
        )

    expected = lambda_max(coeffs)
    # the full-batch (summed) rate term would give another lambda_max, so the check can tell
    summed = lambda_max(LossCoefficients(coeffs.prior, coeffs.rate, coeffs.neg))
    assert f"{summed:.3g}" != f"{expected:.3g}"
    lines: list[str] = []
    train(cfg, ds, net, tmp_path, log=lines.append)
    check = [line for line in lines if line.startswith("SGLD step check")]
    assert len(check) == 1 and f"lambda_max = {expected:.3g}" in check[0]


def _sgld_member_noise_cfg(B: int = 2) -> Config:
    return _cfg(optimizer="sgld", B=B, member_noise=True)


def test_a_stream_seed_equal_to_a_member_noise_seed_is_refused(monkeypatch):
    cfg = _sgld_member_noise_cfg()
    noise = fct.train.member_noise_seed
    monkeypatch.setattr(fct.online, "data_stream_seed", lambda d, t, b: noise(t, 1 - b))
    with pytest.raises(ValueError, match="member 1's noise seed"):
        fct.train._check_sample_setup(cfg, 10, QUIET["log"])


def test_a_stream_seed_equal_to_the_train_seed_is_refused(monkeypatch):
    cfg = _cfg(B=2, seed=5)  # data.seed is 3, so only train.seed is hit
    monkeypatch.setattr(fct.online, "data_stream_seed", lambda d, t, b: t + b)
    with pytest.raises(ValueError, match="train.seed = 5"):
        fct.train._check_sample_setup(cfg, 10, QUIET["log"])


def test_distinct_stream_and_noise_seeds_pass():
    fct.train._check_sample_setup(_sgld_member_noise_cfg(B=4), 10, QUIET["log"])


def test_an_extension_refuses_a_new_member_on_an_old_members_stream(tmp_path, monkeypatch):
    big = _cfg(B=3, n_epochs=2)
    small = with_ensemble_size(big, 2)
    ds, net = _setup(small)
    train(small, ds, net, tmp_path, **QUIET)
    monkeypatch.setattr(fct.online, "data_stream_seed", lambda d, t, b: 7 if b in (0, 2) else 8)
    with pytest.raises(ValueError, match="members 0 and 2"):
        extend_trained(big, ds, tmp_path, **QUIET)
    train_dir = cache_paths(tmp_path).train
    assert not any(p.name.startswith(fct.train.STAGING_PREFIX) for p in train_dir.iterdir())


# -------------------------------------------------------------------------------- refusals
def _online_linear_cfg(**kw) -> tuple[Config, object]:
    cfg = Config(
        data=_teacher_data(P=8, D_in=6),
        net=NetConfig(N=8, L=1, phi="id"),
        train=TrainConfig(optimizer="sgld", beta=10.0, rate_lambda=0.0, lr=1e-4, batch_size=4),
        dtype="float64",
        device="cpu",
        **kw,
    )
    return cfg, make_dataset(cfg.data, CPU, F64)


def test_the_mean_field_refuses_an_online_run_before_any_file_access(tmp_path):
    from fct.meanfield import config_linear_problem, run_meanfield, run_theory_meanfield

    cfg, ds = _online_linear_cfg()
    with pytest.raises(OnlineUnsupportedError, match="batch_size"):
        config_linear_problem(cfg, ds)
    with pytest.raises(OnlineUnsupportedError, match="batch_size"):
        run_theory_meanfield(cfg, ds, tmp_path, **QUIET)
    with pytest.raises(OnlineUnsupportedError, match="batch_size"):
        run_meanfield(cfg, ds, fct.train._net_for(cfg, ds), tmp_path, **QUIET)
    assert not any(tmp_path.iterdir())


def test_the_linear_theory_refuses_an_online_run():
    from fct.linear_theory import network_parameters, theory_rate

    cfg, ds = _online_linear_cfg()
    with pytest.raises(OnlineUnsupportedError, match="the linear theory"):
        network_parameters(cfg, ds)
    with pytest.raises(OnlineUnsupportedError, match="the linear theory"):
        theory_rate(cfg)


def test_the_spatial_theories_refuse_an_online_run():
    from fct.continuation import config_problem_maker
    from fct.gibbs import problem_from_config
    from fct.spatial import SpatialConfig
    from fct.spatial_meanfield import spatial_meanfield_inputs

    cfg, ds = _online_linear_cfg(spatial=SpatialConfig())
    with pytest.raises(OnlineUnsupportedError, match="the Gibbs sampler"):
        problem_from_config(cfg, ds)
    with pytest.raises(OnlineUnsupportedError, match="the spatial mean field"):
        spatial_meanfield_inputs(cfg, ds)
    with pytest.raises(OnlineUnsupportedError, match="batch_size"):
        config_problem_maker(cfg, ds, "beta")


def test_the_cli_reports_an_online_refusal_in_one_line(tmp_path, monkeypatch, capsys):
    from fct import cli
    from fct.config import refuse_online

    def refuse(*args, **kwargs):
        refuse_online(TrainConfig(batch_size=4), "the stub")

    monkeypatch.setattr(cli, "run_setting", refuse)
    monkeypatch.setattr(cli, "_load_exp", lambda root: None)
    assert cli.main(["exp", "run", str(tmp_path), "--index", "0", "--stage", "solve"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "batch_size" in err and "\n" not in err


# --------------------------------------------------------------------------- toy analysis
def test_the_population_law_is_the_configs_radii_and_ball_variances():
    from fct.toy_analysis import population_law

    lambdas, radii = population_law(_cfg(), CPU, F64)
    torch.testing.assert_close(lambdas, torch.tensor(LAMBDAS, dtype=F64))
    torch.testing.assert_close(radii, torch.tensor(RADII, dtype=F64))
    ref = make_dataset(_toy_data(), CPU, F64)
    torch.testing.assert_close(lambdas, ref.extras["lambdas"])  # fct.tasks' formula
    with pytest.raises(ValueError, match="toy"):
        population_law(Config(data=_teacher_data()), CPU, F64)


def test_the_online_prior_shift_has_no_sample_count():
    from fct.toy_analysis import prior_shift

    online = _cfg(weight_lambda=2e-3, rate_lambda=0.5)
    assert prior_shift(online) == pytest.approx(2e-3 * K / 0.5)
    full = _cfg(batch_size=None, weight_lambda=2e-3, rate_lambda=0.5)
    assert prior_shift(full) == pytest.approx(2e-3 * K / (0.5 * 64))


def test_the_online_prior_shift_matches_the_per_sample_loss():
    """One neuron on a 1-d sector, V = 0: prior + rate = (rate / 2 beta) w^2 (lambda + shift),
    with lambda the batch's mean square and no factor of the batch size."""
    from fct.model import MLP
    from fct.toy_analysis import prior_shift

    cfg = Config(
        data=DataConfig(task="toy", P=8, D_in=1, toy_sector_dims=[1], toy_sector_radii=[1.0]),
        train=TrainConfig(weight_lambda=3e-2, rate_lambda=0.4, batch_size=5),
    )
    x = torch.tensor([[0.3], [-0.8], [0.5], [0.1], [-0.2]], dtype=F64)
    w = 0.7  # the effective weight; U = sqrt(D_in) w with D_in = 1
    U, V = torch.tensor([[w]], dtype=F64), torch.zeros(1, 1, dtype=F64)
    net = MLP.from_weights(U, [], V, 1.0, lambda h: h)
    coeffs = loss_coefficients(cfg.train)
    _, parts = compute_loss(net, x, torch.zeros(5, 1, dtype=F64), coeffs)
    lam = x.square().mean().item()
    penalties = parts["loss"].item() - 0.5 * parts["mse"].item()
    assert penalties == pytest.approx(coeffs.rate * w**2 * (lam + prior_shift(cfg)), rel=1e-12)


def _measures(law):
    from fct.toy_analysis import toy_measures, toy_sectors

    ref = make_dataset(_toy_data(P=500), CPU, F64)
    sectors = toy_sectors(ref)
    W = torch.randn(5, K, dtype=F64, generator=torch.Generator().manual_seed(0))
    b = torch.ones(5, dtype=F64)
    return toy_measures(W, b, ref.x, sectors, lambda h: h, shift=0.1, law=law), ref, sectors, W


def test_toy_measures_predict_from_the_law_and_report_the_sample():
    from fct.toy_analysis import (
        effective_support,
        loading_norms,
        predicted_sector_weights,
        sector_data_stats,
    )

    law = (torch.tensor(LAMBDAS, dtype=F64), torch.tensor(RADII, dtype=F64))
    m, ref, sectors, W = _measures(law)
    assert m.prediction == "law"
    torch.testing.assert_close(m.predicted_weights, predicted_sector_weights(*law, 0.1))
    lambdas, _ = sector_data_stats(ref.x, sectors)
    sample = predicted_sector_weights(lambdas, effective_support(ref.x, sectors), 0.1)
    torch.testing.assert_close(m.predicted_weights_sample, sample)
    torch.testing.assert_close(m.lambdas, lambdas)  # the evaluation sample's values, reported
    torch.testing.assert_close(m.law_lambdas, law[0])
    torch.testing.assert_close(m.law_radii, law[1])
    torch.testing.assert_close(m.predicted_bias, loading_norms(W, sectors) @ law[1])
    floor = min(lam + a**2 for lam, a in zip(LAMBDAS, RADII, strict=True))
    assert m.shift_fraction == pytest.approx(0.1 / floor)
    q, q_pred = m.sector_weights, m.predicted_weights
    scale = (q @ q_pred / q_pred.square().sum()).item()
    assert m.weight_scale == pytest.approx(scale)
    torch.testing.assert_close(m.weight_ratios, q / (scale * q_pred))


def test_toy_measures_without_a_law_predict_from_the_sample():
    m, _, _, _ = _measures(None)
    assert m.prediction == "sample" and m.law_lambdas is None and m.law_radii is None
    torch.testing.assert_close(m.predicted_weights, m.predicted_weights_sample)
    torch.testing.assert_close(m.weight_ratios, m.weight_ratios_sample)


@pytest.mark.parametrize("batch_size", [8, None], ids=["online", "full"])
def test_load_toy_run_uses_the_law_for_an_online_run_only(tmp_path, batch_size):
    from fct.config import save_config
    from fct.toy_analysis import load_toy_run, population_law, prior_shift, run_measures
    from fct.train import train_from_config

    cfg = _cfg(batch_size=batch_size, n_epochs=2, save_int=2, B=2)
    train_from_config(cfg, make_dataset(cfg.data, CPU, F64), tmp_path, **QUIET)
    save_config(cfg, tmp_path / "config.json")
    run = load_toy_run(tmp_path)
    assert run.shift == pytest.approx(prior_shift(cfg))
    measures = run_measures(run)
    assert len(measures) == 2
    if batch_size is None:
        assert run.law is None
        assert all(m.prediction == "sample" for m in measures)
    else:
        for got, want in zip(run.law, population_law(cfg, CPU, F64), strict=True):
            torch.testing.assert_close(got, want)
        assert all(m.prediction == "law" for m in measures)
        torch.testing.assert_close(measures[1].law_radii, torch.tensor(RADII, dtype=F64))


# ------------------------------------------------------------------- experiment-level readers
def _online_exp(base: str = "tiny"):
    from fct.exp import ExpConfig, preset

    dump = preset(base).model_dump()
    dump["axes"] = {**(dump["axes"] or {}), "train.batch_size": [8]}
    return ExpConfig.model_validate(dump)


def test_lrtune_refuses_an_online_setting_before_any_file_access(tmp_path):
    from fct.exp import expand
    from fct.lrtune import evaluate_setting

    exp = _online_exp()
    with pytest.raises(OnlineUnsupportedError, match="train_mse"):
        evaluate_setting(tmp_path, exp, expand(exp)[0], held_out_seed=1)
    assert not any(tmp_path.iterdir())


def test_the_large_data_readers_refuse_an_online_experiment(tmp_path):
    from fct.exp import exp_text
    from fct.large_data_view import experiment_settings

    (tmp_path / "exp.json").write_text(exp_text(_online_exp()))
    with pytest.raises(OnlineUnsupportedError, match="nu = P / N"):
        experiment_settings(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["exp.json"]


def test_a_large_data_experiment_refuses_a_batch_size_axis():
    with pytest.raises(ValidationError, match="train.batch_size"):
        _online_exp("large_data_tiny")


def test_the_report_names_the_evaluation_set_of_an_online_run():
    from pathlib import Path

    from fct.exp import expand
    from fct.report import SettingResult

    setting = expand(_online_exp())[0]
    online = SettingResult(setting, "done", Path("s"), online=True)
    assert online.scored_on == "the evaluation set (online learning)"
    assert SettingResult(setting, "done", Path("s")).scored_on == "the training set"
