"""Several posterior samples from each SGLD chain (`train.sample_start`, `train.sample_int`): the
store CACHE_DIR/train/samples/sample_<epoch>.pt, its resume, its extension, the disk budget
and the readers. Tiny runs on the CPU (the pinned SGLD config: N = 6, 7 epochs, save_int 3)."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

import fct.config
import fct.samples
import fct.train
from fct import large_data
from fct.cache import StaleCacheError, cache_paths, save_artefact
from fct.config import Config, TrainConfig, sgld_step
from fct.data import make_dataset
from fct.exp import (
    ExpConfig,
    exp_text,
    expand,
    extend_experiment,
    load_exp,
    mark_sgld_step_rule,
    preset,
    run_setting,
    save_exp,
    setting_config,
    setting_dir,
)
from fct.model import MLP, EnsembleMLP
from fct.samples import ExtensionHashes, sample_epochs, sample_path
from fct.sgld import SGLD, MemberNoise
from fct.train import (
    extend_trained,
    load_samples,
    loss_coefficients,
    make_net_from_config,
    make_weight_penalty,
    member_noise_seed,
    member_noise_seeds,
    sample_net,
    train_from_config,
    train_hash,
    trained_member_count,
    uses_member_noise,
    with_ensemble_size,
)
from tests.pinned_training import pinned_config
from tests.test_ensemble import _member_noise, _single_noise

CPU, F64, F32 = torch.device("cpu"), torch.float64, torch.float32
QUIET = {"log": lambda s: None}


class Interrupt(Exception):
    pass


def _cfg(B: int = 2, sample_start: int = 1, sample_int: int = 3, L: int = 2, **train) -> Config:
    """The pinned SGLD run (7 epochs, checkpoints every 3) as an ensemble of B, drawing samples
    at sample_start, sample_start + sample_int, ...: by default at epochs 1, 4 and 7."""
    base = pinned_config("sgld", B=B).model_dump()
    fields = {"sample_start": sample_start, "sample_int": sample_int, "member_noise": True, **train}
    return Config.model_validate(
        {**base, "net": {**base["net"], "L": L}, "train": {**base["train"], **fields}}
    )


def _dataset(cfg: Config):
    return make_dataset(cfg.data, CPU, F64)


def _train(cfg: Config, cache_dir: Path, **kw):
    return train_from_config(cfg, _dataset(cfg), cache_dir, **(kw or QUIET))


def _samples_dir(cache_dir: Path) -> Path:
    return cache_paths(cache_dir).train / "samples"


def _files(cache_dir: Path) -> list[str]:
    return sorted(p.name for p in _samples_dir(cache_dir).iterdir())


def _read(path: Path) -> dict:
    return torch.load(path, weights_only=True)


def _same_payload(x: dict, y: dict) -> bool:
    if x.keys() != y.keys():
        return False
    for key, value in x.items():
        if isinstance(value, dict):
            if not _same_payload(value, y[key]):
                return False
        elif isinstance(value, torch.Tensor):
            if not (value.dtype == y[key].dtype and torch.equal(value, y[key])):
                return False
        elif value != y[key]:
            return False
    return True


def _assert_same_store(a: Path, b: Path) -> None:
    """The sample stores of two cache directories hold the same files, bit for bit."""
    assert _files(a) == _files(b)
    for name in _files(a):
        assert _same_payload(_read(_samples_dir(a) / name), _read(_samples_dir(b) / name)), name


def _member_params(net) -> int:
    return sum(
        p[0].numel() if isinstance(net, EnsembleMLP) else p.numel() for p in net.parameters()
    )


@contextmanager
def interrupted(monkeypatch, name: str, epoch: int) -> Iterator[None]:
    """Raise `Interrupt` right after `fct.train.<name>` (write_checkpoint or write_sample) has
    written the file of `epoch`, as a job killed then would."""
    write = getattr(fct.train, name)

    def write_then_stop(directory, *args, **kw):
        path = write(directory, *args, **kw)
        if f"{epoch:06d}" in Path(path).name:
            raise Interrupt
        return path

    with monkeypatch.context() as patch:
        patch.setattr(fct.train, name, write_then_stop)
        with pytest.raises(Interrupt):
            yield


# ---------------------------------------------------------------------------- the config
def test_the_schedule_starts_at_the_burn_in_and_steps_by_the_mixing_interval():
    assert sample_epochs(_cfg(sample_start=1, sample_int=3).train) == [1, 4, 7]
    assert sample_epochs(_cfg(sample_start=0, sample_int=3).train) == [0, 3, 6]
    assert sample_epochs(_cfg(sample_start=7, sample_int=5).train) == [7]
    assert sample_epochs(pinned_config("sgld").train) == []


def test_a_burn_in_without_a_mixing_interval_is_refused():
    with pytest.raises(ValidationError, match="sample_int"):
        _cfg(sample_start=2, sample_int=0)


def test_a_burn_in_past_the_last_epoch_is_refused():
    with pytest.raises(ValidationError, match="sample_start"):
        _cfg(sample_start=8, sample_int=1)


def test_samples_without_member_noise_are_refused_saying_how_to_fix_it():
    with pytest.raises(ValidationError, match="member_noise = true"):
        _cfg(member_noise=False)


def test_member_noise_under_adam_is_refused():
    """Adam draws no noise, so there is no stream to give each member."""
    with pytest.raises(ValidationError, match="SGLD"):
        TrainConfig(optimizer="adam", member_noise=True)


def test_member_noise_enters_the_hash_only_when_true():
    plain = pinned_config("sgld", B=2)
    streams = Config.model_validate(
        {**plain.model_dump(), "train": {**plain.train.model_dump(), "member_noise": True}}
    )
    assert train_hash(streams) != train_hash(plain)
    assert uses_member_noise(streams.train) and not uses_member_noise(plain.train)


def test_samples_under_adam_are_refused():
    with pytest.raises(ValidationError, match="SGLD"):
        TrainConfig(optimizer="adam", sample_int=2)


def test_the_samples_enter_the_hash_but_their_budget_never_does():
    plain = pinned_config("sgld", B=2)
    sampled = _cfg(B=2)
    assert train_hash(sampled) != train_hash(plain)
    assert train_hash(_cfg(B=2, max_sample_bytes=10**6)) == train_hash(sampled)
    budget = Config.model_validate(
        {**plain.model_dump(), "train": {**plain.train.model_dump(), "max_sample_bytes": 10**6}}
    )
    assert train_hash(budget) == train_hash(plain)


# ---------------------------------------------------------------------------- the store
@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Path:
    """The default sampled run (B = 2, samples at epochs 1, 4 and 7), trained once."""
    cache_dir = tmp_path_factory.mktemp("run")
    _train(_cfg(), cache_dir)
    return cache_dir


def test_a_run_writes_exactly_the_scheduled_samples(run):
    assert _files(run) == ["sample_000001.pt", "sample_000004.pt", "sample_000007.pt"]


def test_a_sample_holds_float32_parameters_with_a_member_axis_its_epoch_and_the_hash(run):
    payload = _read(sample_path(_samples_dir(run), 4))
    assert payload["epoch"] == 4 and payload["config_hash"] == train_hash(_cfg())
    state = payload["net_state_dict"]
    assert state.keys() == _read(cache_paths(run).train / "final.pt")["net_state_dict"].keys()
    assert all(t.dtype == F32 and t.shape[0] == 2 for t in state.values())


@pytest.mark.parametrize("epoch", [1, 4, 7])
def test_each_sample_is_the_final_state_of_a_run_that_stops_at_its_epoch(run, tmp_path, epoch):
    """A run of `epoch` epochs ends where the longer run was at `epoch`; its final.pt is
    written by another code path than the samples."""
    _train(_cfg(n_epochs=epoch), tmp_path)
    final = _read(cache_paths(tmp_path).train / "final.pt")["net_state_dict"]
    sample = _read(sample_path(_samples_dir(run), epoch))["net_state_dict"]
    for key, value in final.items():
        assert torch.equal(sample[key], value.to(F32)), key


def test_the_samples_are_a_plain_loop_with_one_noise_stream_per_member(run):
    """The chain written out by hand: member b steps with noise from its own generator seeded
    by `member_noise_seed(train.seed, b)`."""
    cfg = _cfg()
    ds = _dataset(cfg)
    net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    gens = [torch.Generator().manual_seed(member_noise_seed(cfg.train.seed, b)) for b in (0, 1)]
    step, beta = sgld_step(cfg.train, cfg.net.N), cfg.train.beta
    optim = SGLD(net.parameters(), step, beta, member_axis=True, noise=_member_noise(gens))
    penalty, coefficients = make_weight_penalty(cfg, net), loss_coefficients(cfg.train)
    want = {}
    for epoch in range(cfg.train.n_epochs + 1):
        if epoch in (1, 4, 7):
            want[epoch] = {k: v.detach().to(F32).clone() for k, v in net.state_dict().items()}
        if epoch < cfg.train.n_epochs:
            optim.zero_grad()
            fct.train.compute_loss(net, ds.x, ds.y, coefficients, penalty)[0].backward()
            optim.step()
    for epoch, state in want.items():
        got = _read(sample_path(_samples_dir(run), epoch))["net_state_dict"]
        for key, value in state.items():
            assert torch.equal(got[key], value), (epoch, key)


def test_a_single_network_stores_a_member_axis_of_one(tmp_path):
    cfg = _cfg(B=1)
    _train(cfg, tmp_path)
    state = _read(sample_path(_samples_dir(tmp_path), 7))["net_state_dict"]
    final = _read(cache_paths(tmp_path).train / "final.pt")["net_state_dict"]
    for key, value in final.items():
        assert state[key].shape == (1, *value.shape)
        assert torch.equal(state[key][0], value.to(F32))


def test_a_single_network_follows_its_own_noise_stream(tmp_path):
    cfg = _cfg(B=1)
    ds = _dataset(cfg)
    net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    gen = torch.Generator().manual_seed(member_noise_seed(cfg.train.seed, 0))
    optim = SGLD(net.parameters(), sgld_step(cfg.train, 6), 50.0, noise=_single_noise(gen))
    penalty, coefficients = make_weight_penalty(cfg, net), loss_coefficients(cfg.train)
    for _ in range(cfg.train.n_epochs):
        optim.zero_grad()
        fct.train.compute_loss(net, ds.x, ds.y, coefficients, penalty)[0].backward()
        optim.step()
    trained, _ = _train(cfg, tmp_path)
    for (name, p), q in zip(trained.named_parameters(), net.parameters(), strict=True):
        assert torch.equal(p, q), name


@pytest.mark.parametrize("name", ["sgld", "adam"])
def test_a_config_without_samples_writes_no_samples_directory(tmp_path, name):
    cfg = pinned_config(name, B=2)
    monitor = (lambda net: {"usum": [net.U.detach().sum().item()]}) if name == "adam" else None
    _train(cfg, tmp_path, log=lambda s: None, monitor=monitor)
    assert (cache_paths(tmp_path).train / "final.pt").exists()
    assert not _samples_dir(tmp_path).exists()


# ---------------------------------------------------------------------------- resuming
def _written_epochs(monkeypatch) -> list[int]:
    """Record the epoch of every sample `fct.train` writes from now on."""
    epochs: list[int] = []
    write = fct.train.write_sample

    def recording(directory, epoch, *args, **kw):
        epochs.append(epoch)
        return write(directory, epoch, *args, **kw)

    monkeypatch.setattr(fct.train, "write_sample", recording)
    return epochs


def test_a_run_interrupted_between_samples_resumes_to_the_same_store(run, tmp_path, monkeypatch):
    with interrupted(monkeypatch, "write_checkpoint", 3):  # samples at 1, 4, 7
        _train(_cfg(), tmp_path)
    assert _files(tmp_path) == ["sample_000001.pt"]
    written = _written_epochs(monkeypatch)
    _train(_cfg(), tmp_path)
    assert written == [4, 7]  # the sample before the checkpoint is kept, not rewritten
    _assert_same_store(tmp_path, run)


@pytest.mark.parametrize("after", ["write_checkpoint", "write_sample"])
def test_a_run_interrupted_at_a_sample_epoch_resumes_to_the_same_store(
    tmp_path, monkeypatch, after
):
    """Samples at 3 and 6, checkpoints at 3 and 6: stopped after the checkpoint of epoch 3 but
    before its sample, or after both; either way the resumed run writes the sample of 3."""
    cfg = _cfg(sample_start=3, sample_int=3)
    whole = tmp_path / "whole"
    _train(cfg, whole)
    broken = tmp_path / "broken"
    with interrupted(monkeypatch, after, 3):
        _train(cfg, broken)
    written = _written_epochs(monkeypatch)
    _train(cfg, broken)
    assert written == [3, 6]
    _assert_same_store(broken, whole)


def test_a_stale_sample_before_the_checkpoint_is_refused_on_resume(tmp_path, monkeypatch):
    with interrupted(monkeypatch, "write_checkpoint", 3):
        _train(_cfg(), tmp_path)
    path = sample_path(_samples_dir(tmp_path), 1)
    save_artefact(path, {k: v for k, v in _read(path).items() if k != "config_hash"}, "other")
    with pytest.raises(StaleCacheError, match="sample_000001"):
        _train(_cfg(), tmp_path)


def test_a_missing_sample_before_the_checkpoint_is_refused_on_resume(tmp_path, monkeypatch):
    with interrupted(monkeypatch, "write_checkpoint", 3):
        _train(_cfg(), tmp_path)
    sample_path(_samples_dir(tmp_path), 1).unlink()
    with pytest.raises(FileNotFoundError, match="sample_000001"):
        _train(_cfg(), tmp_path)


def test_a_file_off_the_schedule_is_refused(tmp_path):
    payload = {"epoch": 2, "net_state_dict": {}}
    save_artefact(sample_path(_samples_dir(tmp_path), 2), payload, train_hash(_cfg()))
    with pytest.raises(ValueError, match="sample_000002"):
        _train(_cfg(), tmp_path)


# ---------------------------------------------------------------------------- extending
@pytest.fixture(scope="module")
def extended(tmp_path_factory) -> dict:
    """The default run trained with B = 2, extended by 2; and a from-scratch run of B = 4."""
    root = tmp_path_factory.mktemp("extended")
    old, scratch = root / "old", root / "scratch"
    _train(_cfg(B=2), old)
    before = {name: _read(_samples_dir(old) / name) for name in _files(old)}
    extend_trained(_cfg(B=4), _dataset(_cfg()), old, **QUIET)
    _train(_cfg(B=4), scratch)
    return {"ext": old, "scratch": scratch, "before": before}


def test_an_extension_appends_the_new_members_samples(extended):
    for name, payload in extended["before"].items():
        merged = _read(_samples_dir(extended["ext"]) / name)
        assert merged["config_hash"] == train_hash(_cfg(B=4))
        for key, value in payload["net_state_dict"].items():
            assert merged["net_state_dict"][key].shape[0] == 4
            assert torch.equal(merged["net_state_dict"][key][:2], value)


def test_the_extended_store_equals_a_scratch_run_of_B_plus_K_bit_for_bit(extended):
    _assert_same_store(extended["ext"], extended["scratch"])


def test_under_member_noise_the_extended_net_is_a_scratch_runs_bit_for_bit(extended):
    ext = _read(cache_paths(extended["ext"]).train / "final.pt")
    scratch = _read(cache_paths(extended["scratch"]).train / "final.pt")
    assert _same_payload(ext["net_state_dict"], scratch["net_state_dict"])
    assert ext["history"] == scratch["history"]


def test_an_extension_interrupted_while_merging_samples_finishes_on_rerun(
    extended, tmp_path, monkeypatch
):
    _train(_cfg(B=2), tmp_path)
    merge = fct.train.merge_sample
    calls = []

    def merge_then_stop(*args, **kw):
        merge(*args, **kw)
        calls.append(1)
        if len(calls) == 2:
            raise Interrupt

    with monkeypatch.context() as patch:
        patch.setattr(fct.train, "merge_sample", merge_then_stop)
        with pytest.raises(Interrupt):
            extend_trained(_cfg(B=4), _dataset(_cfg()), tmp_path, **QUIET)
    extend_trained(_cfg(B=4), _dataset(_cfg()), tmp_path, **QUIET)
    _assert_same_store(tmp_path, extended["scratch"])


def _tiny_exp(B: int, max_sample_bytes: int | None = None) -> ExpConfig:
    tree = mark_sgld_step_rule(
        {**preset("tiny").model_dump(), "B": B, "optimizer": "sgld", "beta": 1e3}
    )
    tree |= {
        "lr": tree["lr"] / tree["N"],
        "sample_start": 2,
        "sample_int": 2,
        "member_noise": True,
    }
    if max_sample_bytes is not None:
        tree["max_sample_bytes"] = max_sample_bytes
    return ExpConfig.model_validate({**tree, "axes": {"net.L": [1, 2]}, "description": None})


def _exp_store(root: Path) -> Path:
    return setting_dir(root, expand(load_exp(root))[0])


def test_exp_extend_appends_samples_equal_to_a_scratch_experiment(tmp_path):
    root, scratch = tmp_path / "ext", tmp_path / "scratch"
    save_exp(_tiny_exp(2), root)
    run_setting(load_exp(root), 0, root, **QUIET)
    extend_experiment(root, 2)
    run_setting(load_exp(root), 0, root, **QUIET)
    save_exp(_tiny_exp(4), scratch)
    run_setting(load_exp(scratch), 0, scratch, **QUIET)
    assert _files(_exp_store(root)) == ["sample_000002.pt", "sample_000004.pt", "sample_000006.pt"]
    _assert_same_store(_exp_store(root), _exp_store(scratch))


# ---------------------------------------------------------------------------- the budget
def _store_bytes(cfg: Config) -> int:
    ds = _dataset(cfg)
    net = make_net_from_config(cfg, ds.x.shape[1], ds.y.shape[1], CPU, F64)
    return len(sample_epochs(cfg.train)) * cfg.net.B * _member_params(net) * 4


def test_the_store_size_is_logged_at_the_start(tmp_path):
    lines: list[str] = []
    _train(_cfg(), tmp_path, log=lines.append)
    assert any(f"{_store_bytes(_cfg())} bytes" in line for line in lines)


def test_a_store_over_budget_is_refused_with_its_size(tmp_path):
    size = _store_bytes(_cfg())
    with pytest.raises(ValueError, match=f"{size} bytes"):
        _train(_cfg(max_sample_bytes=size - 1), tmp_path)
    assert not cache_paths(tmp_path).train.exists()


def test_an_extension_is_budgeted_for_the_grown_ensemble(tmp_path):
    fits_two = _store_bytes(_cfg(B=2))
    _train(_cfg(B=2, max_sample_bytes=fits_two), tmp_path)
    with pytest.raises(ValueError, match=f"{_store_bytes(_cfg(B=4))} bytes"):
        extend_trained(_cfg(B=4, max_sample_bytes=fits_two), _dataset(_cfg()), tmp_path, **QUIET)


# ---------------------------------------------------------------------------- the readers
def test_load_samples_lists_the_epochs_and_yields_each_files_parameters(run):
    samples = load_samples(run, _cfg())
    assert samples.epochs == (1, 4, 7) and len(samples) == 3
    for sample in samples:
        stored = _read(sample_path(_samples_dir(run), sample.epoch))["net_state_dict"]
        assert _same_payload(sample.params, stored)


def test_load_samples_selects_members(run):
    sample = next(iter(load_samples(run, _cfg(), members=[1])))
    stored = _read(sample_path(_samples_dir(run), 1))["net_state_dict"]
    assert all(torch.equal(sample.params[k], v[[1]]) for k, v in stored.items())
    assert sample.members == (1,)


def test_load_samples_reads_one_file_at_a_time(run, monkeypatch):
    loads: list[str] = []
    load = fct.samples.load_artefact

    def counting(path, *args, **kw):
        loads.append(Path(path).name)
        return load(path, *args, **kw)

    monkeypatch.setattr(fct.samples, "load_artefact", counting)
    samples = load_samples(run, _cfg())
    assert loads == []
    it = iter(samples)
    next(it)
    assert loads == ["sample_000001.pt"]
    next(it)
    assert loads == ["sample_000001.pt", "sample_000004.pt"]


def test_load_samples_refuses_a_stale_file_when_opened(run, tmp_path):
    """A mixed store fails at the start, not partway through an iteration."""
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    path = sample_path(_samples_dir(copy), 4)
    save_artefact(path, {k: v for k, v in _read(path).items() if k != "config_hash"}, "other")
    with pytest.raises(StaleCacheError, match="sample_000004"):
        load_samples(copy, _cfg())


def test_a_sample_set_takes_slices_lazily(run):
    samples = load_samples(run, _cfg())
    assert samples[1:].epochs == (4, 7) and samples[::2].epochs == (1, 7)
    assert [s.epoch for s in samples[1:]] == [4, 7]
    assert samples[-1].epoch == 7
    with pytest.raises(TypeError, match="int or a slice"):
        samples["4"]


def _is_view_of(base: torch.Tensor, t: torch.Tensor) -> bool:
    """Whether `t` lives in the storage of `base` (a view, or the tensor itself)."""
    start = base.untyped_storage().data_ptr()
    return start <= t.untyped_storage().data_ptr() < start + base.untyped_storage().nbytes()


def test_the_view_check_tells_a_view_from_a_copy():
    base = torch.arange(12.0).reshape(3, 4)
    assert _is_view_of(base, base[1:]) and _is_view_of(base, base[0])
    assert not _is_view_of(base, base[torch.tensor([1, 0])])


def _selection_aliases_the_mapping(run, monkeypatch, members, load_sample=None) -> bool:
    """Read sample 1 of `run` for `members` through `SampleSet`, capturing the tensors that
    `fct.samples.load_artefact` maps for it, and say whether any selected tensor lives in their
    storage. `load_sample` replaces `SampleSet._load`."""
    mapped: list[dict] = []
    load = fct.samples.load_artefact

    def capturing(*args, **kw):
        payload = load(*args, **kw)
        mapped.append(payload["net_state_dict"])
        return payload

    with monkeypatch.context() as patch:
        patch.setattr(fct.samples, "load_artefact", capturing)
        if load_sample is not None:
            patch.setattr(fct.samples.SampleSet, "_load", load_sample)
        picked = load_samples(run, _cfg(), members=members)[0]
    assert len(mapped) == 1
    return any(_is_view_of(mapped[0][key], t) for key, t in picked.params.items())


def test_a_member_selection_matches_the_full_file(run):
    full = _read(sample_path(_samples_dir(run), 1))["net_state_dict"]
    picked = load_samples(run, _cfg(), members=[1, 0])[0]
    for key, value in full.items():
        assert torch.equal(picked.params[key], value[[1, 0]])


def test_a_member_selection_is_not_a_view_of_the_mapped_file(run, monkeypatch):
    """A view of the memory-mapped file would pin it open and read it lazily at use."""
    assert not _selection_aliases_the_mapping(run, monkeypatch, [1, 0])


def test_the_aliasing_check_fails_for_a_selection_that_slices_the_mapping(run, monkeypatch):
    def slicing_load(self, epoch, path):
        payload = fct.samples.load_artefact(path, self._hash, "cpu", mmap=True)
        state = {name: t[0:2] for name, t in payload["net_state_dict"].items()}
        return fct.samples.Sample(epoch, (0, 1), state)

    assert _selection_aliases_the_mapping(run, monkeypatch, [0, 1], slicing_load)


def test_load_samples_refuses_a_gap_in_the_schedule(run, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    sample_path(_samples_dir(copy), 4).unlink()
    with pytest.raises(ValueError, match="sample_000004"):
        load_samples(copy, _cfg())


def test_load_samples_reads_config_json_by_default(tmp_path):
    root = tmp_path / "exp"
    save_exp(_tiny_exp(2), root)
    run_setting(load_exp(root), 0, root, **QUIET)
    directory = _exp_store(root)
    assert load_samples(directory).epochs == (2, 4, 6)


def test_sample_net_builds_the_ensemble_or_one_member_in_the_config_dtype(run):
    cfg = _cfg()
    sample = load_samples(run, cfg)[1]
    ens = sample_net(cfg, sample)
    assert isinstance(ens, EnsembleMLP) and ens.B == 2 and ens.dtype == F64
    for name, p in ens.named_parameters():
        assert torch.equal(p, sample.params[name].to(F64))
    one = sample_net(cfg, sample, member=1)
    assert isinstance(one, MLP)
    for name, p in one.named_parameters():
        assert torch.equal(p, sample.params[name][1].to(F64))


def test_a_sample_net_feeds_the_large_data_observables(tmp_path):
    cfg = _cfg(L=1)  # the large-data observables are defined for one hidden layer
    _train(cfg, tmp_path)
    ds = _dataset(cfg)
    inputs = large_data.observable_inputs(ds.x, ds.y, ds.x[:4], loss_coefficients(cfg.train))
    sample = load_samples(tmp_path, cfg)[2]
    obs = large_data.observables(sample_net(cfg, sample), inputs)
    assert obs["phi_trace"].shape == (2,)
    single = large_data.observables(sample_net(cfg, sample, member=1), inputs)
    torch.testing.assert_close(obs["phi_trace"][1], single["phi_trace"])


# ---------------------------------------------------------------------------- the experiment
def test_exp_passes_the_sample_fields_to_every_setting():
    exp = _tiny_exp(2)
    exp = ExpConfig.model_validate({**exp.model_dump(), "max_sample_bytes": 10**9})
    for setting in expand(exp):
        train = setting_config(exp, setting).train
        assert (train.sample_start, train.sample_int, train.max_sample_bytes) == (2, 2, 10**9)
        assert train.member_noise


def test_exp_json_omits_the_sample_fields_at_their_defaults():
    text = exp_text(preset("tiny"))
    assert not any(
        f'"{key}"' in text
        for key in ("sample_start", "sample_int", "max_sample_bytes", "member_noise")
    )
    assert '"sample_int": 2' in exp_text(_tiny_exp(2))


def test_the_staging_run_of_an_extension_keeps_the_runs_noise_seed():
    """Member streams are indexed by the global member, so the staging run needs no seed of
    its own (`extension_seed` keeps the global stream's members apart)."""
    staging = fct.train._staging_config(_cfg(B=4), 2)
    assert staging.train.seed == _cfg().train.seed
    assert with_ensemble_size(staging, 4) == _cfg(B=4)


# ------------------------------------------------------------- budget, seeds, extension merge
def test_raising_the_budget_of_a_trained_setting_does_not_make_it_stale(tmp_path):
    """max_sample_bytes is unhashed so that it can change; exp must accept the change (and
    bring config.json to it) for a setting that already has a run, to rerun and to extend."""
    root = tmp_path / "exp"
    save_exp(_tiny_exp(2, max_sample_bytes=10**6), root)
    run_setting(load_exp(root), 0, root, **QUIET)
    save_exp(_tiny_exp(2, max_sample_bytes=10**9), root)
    run_setting(load_exp(root), 0, root, **QUIET)
    config = fct.config.load_config(_exp_store(root) / "config.json")
    assert config.train.max_sample_bytes == 10**9
    extend_experiment(root, 2)
    run_setting(load_exp(root), 0, root, **QUIET)
    assert trained_member_count(cache_paths(_exp_store(root)).train / "final.pt") == 4


def test_a_member_noise_seed_is_a_32_bit_value_the_generator_keeps_whole():
    seeds = [member_noise_seed(7, b) for b in range(50)]
    assert all(0 <= x < 2**32 for x in seeds) and len(set(seeds)) == 50
    for x in seeds:  # a CPU generator keeps only the low 32 bits: nothing is lost
        assert torch.Generator().manual_seed(x).initial_seed() == x


def test_member_noise_seeds_that_coincide_are_refused_naming_the_members(monkeypatch):
    assert len(set(member_noise_seeds(3, range(20)))) == 20
    monkeypatch.setattr(fct.train, "member_noise_seed", lambda seed, b: b // 2)
    with pytest.raises(ValueError, match=r"members 0 and 1.*same noise"):
        member_noise_seeds(3, range(8))


def _extend_and_scratch(root: Path, b0: int, B: int, make_cfg, **cfg_kw):
    """Train b0 members, extend to B, train B from scratch: their cache directories."""
    ext, scratch = root / "ext", root / "scratch"
    _train(make_cfg(b0, **cfg_kw), ext)
    extend_trained(make_cfg(B, **cfg_kw), _dataset(make_cfg(B, **cfg_kw)), ext, **QUIET)
    _train(make_cfg(B, **cfg_kw), scratch)
    return ext, scratch


@pytest.mark.parametrize("b0, B", [(2, 3), (2, 4), (3, 4), (3, 5)])
def test_an_extension_of_two_or_more_members_equals_a_scratch_run_bit_for_bit(tmp_path, b0, B):
    """Includes K = 1 (the staging run is a batch of one member) and K != b0, so the old run's
    hash and the staging run's differ and a swap of them in the merge would be caught."""
    ext, scratch = _extend_and_scratch(tmp_path, b0, B, _cfg)
    _assert_same_store(ext, scratch)
    for name in _files(ext):
        assert _read(_samples_dir(ext) / name)["config_hash"] == train_hash(_cfg(B=B))
    ours = _read(cache_paths(ext).train / "final.pt")
    theirs = _read(cache_paths(scratch).train / "final.pt")
    assert _same_payload(ours["net_state_dict"], theirs["net_state_dict"])
    assert ours["history"] == theirs["history"]


@pytest.mark.parametrize("B", [3, 4])
def test_extending_a_single_network_equals_a_scratch_run_to_round_off(tmp_path, B):
    """The original run is an MLP, whose forward pass is not the batched one: the new members
    are equal bit for bit, the first to round-off (float64 ~1e-15, a float32 ulp at most)."""
    ext, scratch = _extend_and_scratch(tmp_path, 1, B, _cfg)
    assert _files(ext) == _files(scratch)
    for name in _files(ext):
        ours = _read(_samples_dir(ext) / name)["net_state_dict"]
        theirs = _read(_samples_dir(scratch) / name)["net_state_dict"]
        for key, value in theirs.items():
            torch.testing.assert_close(ours[key], value, rtol=1.2e-7, atol=0.0)
            assert torch.equal(ours[key][1:], value[1:]), (name, key)
    ours = _read(cache_paths(ext).train / "final.pt")["net_state_dict"]
    theirs = _read(cache_paths(scratch).train / "final.pt")["net_state_dict"]
    for key, value in theirs.items():
        torch.testing.assert_close(ours[key], value, rtol=1e-12, atol=0.0)
        assert torch.equal(ours[key][1:], value[1:]), key


def test_adding_one_member_to_two_after_a_long_run_stays_bit_exact_in_float64(tmp_path):
    """K = 1 on a long run: the staging run's batch of one member keeps the batched forward
    pass, so no round-off from an unbatched one builds up over the 2000 epochs."""

    def cfg(B):
        return _streams(B, n_epochs=2000, save_int=10**6, log_int=10**6)

    ext, scratch = tmp_path / "ext", tmp_path / "scratch"
    _train(cfg(2), ext)
    extend_trained(cfg(3), _dataset(cfg(3)), ext, **QUIET)
    _train(cfg(3), scratch)
    ours = _read(cache_paths(ext).train / "final.pt")["net_state_dict"]
    theirs = _read(cache_paths(scratch).train / "final.pt")["net_state_dict"]
    assert _same_payload(ours, theirs)


def test_a_store_part_way_through_an_extension_is_not_advised_deleted(tmp_path, monkeypatch):
    _train(_cfg(B=2), tmp_path)
    merge = fct.train.merge_sample
    calls = []

    def merge_then_stop(*args, **kw):
        merge(*args, **kw)
        calls.append(1)
        raise Interrupt

    with monkeypatch.context() as patch:
        patch.setattr(fct.train, "merge_sample", merge_then_stop)
        with pytest.raises(Interrupt):
            extend_trained(_cfg(B=4), _dataset(_cfg()), tmp_path, **QUIET)
    with pytest.raises(StaleCacheError, match="extension .* pending") as err:
        load_samples(tmp_path, _cfg(B=4))
    assert "delete" not in str(err.value).replace("do not delete", "")
    extend_trained(_cfg(B=4), _dataset(_cfg()), tmp_path, **QUIET)
    assert len(load_samples(tmp_path, _cfg(B=4))) == 3


def test_merging_with_swapped_hashes_is_refused(tmp_path):
    old, staging = tmp_path / "old", tmp_path / "staging"
    _train(_cfg(B=1), old)
    _train(fct.train._staging_config(_cfg(B=3), 1), staging)
    right = ExtensionHashes(
        old=train_hash(_cfg(B=1)),
        staged=train_hash(fct.train._staging_config(_cfg(B=3), 1)),
        extended=train_hash(_cfg(B=3)),
    )
    swapped = right._replace(old=right.staged, staged=right.old)
    assert swapped.old != swapped.staged
    with pytest.raises(StaleCacheError):
        fct.samples.merge_sample(_samples_dir(old), _samples_dir(staging), 1, swapped, 3)
    fct.samples.merge_sample(_samples_dir(old), _samples_dir(staging), 1, right, 3)


# ---------------------------------------------------------------------------- the switch
def _streams(B: int, **train) -> Config:
    """The pinned SGLD run with member streams and no samples."""
    return _cfg(B=B, sample_start=0, sample_int=0, **train)


def test_without_the_switch_sgld_keeps_the_global_stream_and_member_noise_changes_the_chain(
    tmp_path,
):
    plain = pinned_config("sgld", B=2)
    a, _ = _train(plain, tmp_path / "plain")
    b, _ = _train(_streams(2), tmp_path / "streams")
    assert not torch.equal(a.U, b.U)  # the realisation changes, the law does not
    assert not _samples_dir(tmp_path / "streams").exists()
    assert not uses_member_noise(plain.train)


@pytest.mark.parametrize("b0, B", [(2, 4), (3, 5), (2, 3), (3, 4)])
def test_an_extension_under_member_noise_without_samples_equals_a_scratch_run(tmp_path, b0, B):
    ext, scratch = _extend_and_scratch(tmp_path, b0, B, _streams)
    ours = _read(cache_paths(ext).train / "final.pt")
    theirs = _read(cache_paths(scratch).train / "final.pt")
    assert _same_payload(ours["net_state_dict"], theirs["net_state_dict"])
    assert ours["history"] == theirs["history"]
    assert not _samples_dir(ext).exists()


def test_extending_a_single_network_under_member_noise_without_samples_is_close(tmp_path):
    ext, scratch = _extend_and_scratch(tmp_path, 1, 3, _streams)
    ours = _read(cache_paths(ext).train / "final.pt")["net_state_dict"]
    theirs = _read(cache_paths(scratch).train / "final.pt")["net_state_dict"]
    for key, value in theirs.items():
        torch.testing.assert_close(ours[key], value, rtol=1e-12, atol=0.0)
        assert torch.equal(ours[key][1:], value[1:]), key


def test_a_checkpoint_is_refused_under_the_other_value_of_the_switch(tmp_path, monkeypatch):
    with interrupted(monkeypatch, "write_checkpoint", 3):
        _train(_streams(2), tmp_path)
    with pytest.raises(StaleCacheError):  # the switch is in the hash
        _train(_streams(2, member_noise=False), tmp_path)


def test_restoring_member_noise_states_into_a_run_without_them_is_refused_and_the_other_way():
    """The guard under the hash: a payload written by the other noise rule."""
    param = torch.nn.Parameter(torch.zeros(2))
    global_stream = SGLD([param], lr=0.1, beta=1.0)
    streams = SGLD(
        [param], lr=0.1, beta=1.0, noise=MemberNoise([torch.Generator().manual_seed(1)], False)
    )
    with pytest.raises(ValueError, match="member noise"):
        fct.train._restore_member_noise({"member_noise": [torch.zeros(1)]}, global_stream)
    with pytest.raises(ValueError, match="member noise"):
        fct.train._restore_member_noise({}, streams)
