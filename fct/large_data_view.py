"""The computation behind the large-data notebook: an experiment ROOT of the `large_data` kind
(SGLD with `member_noise`, B chains, a sample schedule, `net.N` as the axis) turned into the
arrays its figures draw. Nothing here plots.

Layers:

- settings: `large_data_settings` lists the settings with their sizes, realised ratios and
  status; every reader below refuses one that is not done (`UnfinishedSettingError`);
- data: `setting_data` (the training set and a held-out set of the same noise-free teacher);
- reading (I/O): `loss_curves`, and `sample_observables`, which reads the samples one file at
  a time, measures `fct.large_data.observables` on each and caches the (B, S, ...) result beside
  the setting; `setting_phi_summaries` and `phi_by_setting` do the same for the Phi summaries,
  in a cache of their own (they do not depend on the observable choices);
- analysis (pure): `scalar_observables`, `mixing_summary`, `energy_pvalues`, `phi_scaling`;
- composed for the notebook: `setting_spectra`, `sample_predictions` (one sample's outputs
  against the teacher's) and `setting_mixing` (every mixing measure of a setting in one call).

Everything is computed in float64 (`ANALYSIS_DTYPE`) on the CPU unless a `device` is given.
Arrays have chains first, then samples: observable "loss" is (B, S), "phi_top_eigs" (B, S, k).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import warnings
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from fct import large_data as ld
from fct.cache import StaleCacheError, cache_paths, load_artefact, read_field, save_artefact
from fct.config import Config, refuse_online, resolve_dtype
from fct.data import make_dataset
from fct.exp import (
    ExpError,
    Status,
    expand,
    load_exp,
    read_setting,
    setting_config,
    setting_dir,
    setting_status,
)
from fct.mixing import (
    CrossChainCorrelation,
    InitialCorrelation,
    RHat,
    ShortChainWarning,
    UndefinedMeasureError,
    as_float64,
    autocorrelation,
    cross_chain_correlation,
    energy_test,
    initial_state_correlation,
    integrated_autocorr_time,
    multichain_ess,
    rhat,
)
from fct.phase_view import TEST_SEED_OFFSET, random_test_set
from fct.samples import sample_epochs
from fct.tasks import Dataset
from fct.train import (
    History,
    load_samples,
    loss_coefficients,
    make_net_from_config,
    make_weight_penalty,
    sample_net,
    train_hash,
)

CACHE_FILE = "sample_observables.pt"
PHI_CACHE_FILE = "phi_summaries.pt"
# The analysis runs in float64 whatever dtype the run trained in (the weights are cast up), on
# the CPU unless asked: the arrays are small next to the samples and the cost is the matmuls.
ANALYSIS_DTYPE = torch.float64
DEFAULT_DEVICE = "cpu"
# Bump when the set or meaning of the cached arrays changes, so older caches are refused.
OBSERVABLE_DEFINITION = 2


class UnfinishedSettingError(ExpError):
    """A reader was asked for a setting whose training is not done."""


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class LargeDataSetting:
    """One setting: its index, width N, sizes P and D, the realised ratios nu = P / N and
    alpha = P / D (they differ from the nominal ones by rounding), its cache directory, the
    status of its training (`fct.exp.setting_status`) and its config."""

    index: int
    N: int
    P: int
    D: int
    nu: float
    alpha: float
    directory: Path
    status: Status
    cfg: Config

    @property
    def done(self) -> bool:
        return self.status == "done"


def _check_record(directory: Path, exp, setting, nu: float, alpha: float) -> None:
    """ExpError unless setting.json (when the setting has run) records the ratios the config
    gives: the two come from the same sizes, so a difference means a foreign directory."""
    if not (directory / "setting.json").exists():
        return
    block = read_setting(directory, exp)["large_data"]
    for key, value in (("P_over_N", nu), ("P_over_D", alpha)):
        if not math.isclose(block[key], value):
            raise ExpError(
                f"{directory}/setting.json records {key} = {block[key]} but the config gives "
                f"{value}"
            )


def experiment_settings(root) -> list[LargeDataSetting]:
    """Every setting of the experiment at `root`, in index order, whatever its kind: the readers
    below need only a setting's config, directory and status, so experiments without a
    `large_data` block (fixed P and D) are read the same way. N, P and D come from the setting's
    config (`fct.exp.setting_config`), never from an axis key, so linked axes are read
    correctly; nu and alpha are the realised P / N and P / D. OnlineUnsupportedError, before any
    setting is read, for an online setting (train.batch_size): its data.P is the size of an
    evaluation set it never trained on, so nu, alpha and the training-set readers would be
    wrong."""
    exp = load_exp(Path(root))
    configs = [(setting, setting_config(exp, setting)) for setting in expand(exp)]
    for _, cfg in configs:
        refuse_online(cfg.train, "the large-data readers (nu = P / N, alpha = P / D)")
    settings = []
    for setting, cfg in configs:
        directory = setting_dir(Path(root), setting)
        P, D, N = cfg.data.P, cfg.data.D_in, cfg.net.N
        if exp.large_data is not None:
            _check_record(directory, exp, setting, P / N, P / D)
        status = setting_status(Path(root), exp, setting)
        settings.append(
            LargeDataSetting(setting.index, N, P, D, P / N, P / D, directory, status, cfg)
        )
    return settings


def large_data_settings(root) -> list[LargeDataSetting]:
    """`experiment_settings` of a large_data experiment. ExpError if it is not one (no
    `large_data` block)."""
    if load_exp(Path(root)).large_data is None:
        raise ExpError(f"{root} is not a large_data experiment (exp.json has no large_data block)")
    return experiment_settings(root)


def relaxation_epochs(cfg: Config) -> float:
    """The e-folding time 1 / r of a weight coordinate under the prior, beta / (N lr
    weight_lambda) epochs: the SGLD step is N lr, the prior's stiffness weight_lambda and the
    temperature 1 / beta, so a prior coordinate relaxes at the rate r = N lr weight_lambda /
    beta per epoch. It is expected to be the slowest mode whatever `net.readout` is: the
    readout scale stiffens the modes the data constrain, not the ones it leaves to the prior.
    The integrated autocorrelation time of an observable is about 2 / r for one linear in a coordinate and about 1 / r for a quadratic
    one (kernels, |W|^2). ValueError unless the optimiser is SGLD with weight_lambda > 0,
    where the rate is not defined."""
    tc = cfg.train
    if tc.optimizer != "sgld" or tc.weight_lambda <= 0:
        raise ValueError(
            "the relaxation time needs SGLD with weight_lambda > 0, got optimizer "
            f"{tc.optimizer!r} and weight_lambda {tc.weight_lambda}"
        )
    return tc.beta / (cfg.net.N * tc.lr * tc.weight_lambda)


def sampling_window_relaxations(cfg: Config) -> float:
    """The span of the sample epochs (first to last) in units of `relaxation_epochs`: how many
    relaxation times of the slowest mode the chains are sampled over. ValueError for a config
    that draws no samples."""
    schedule = sample_epochs(cfg.train)
    if not schedule:
        raise ValueError("the config draws no samples (train.sample_int is 0)")
    return (schedule[-1] - schedule[0]) / relaxation_epochs(cfg)


def _setting(root, index: int) -> LargeDataSetting:
    settings = large_data_settings(root)
    if not 0 <= index < len(settings):
        raise ExpError(f"index {index} is out of range; valid indices are 0..{len(settings) - 1}")
    return settings[index]


def _done_setting(root, index: int) -> LargeDataSetting:
    """The setting, or UnfinishedSettingError unless its training is done: the samples and
    final.pt of a run that is still going (or was killed) are not a complete record."""
    setting = _setting(root, index)
    if not setting.done:
        raise UnfinishedSettingError(
            f"setting {index} (N = {setting.N}) at {setting.directory} is not done: its "
            f"training status is {setting.status!r}; run it to completion first"
        )
    return setting


def done_settings(root) -> list[LargeDataSetting]:
    """The settings whose training is done, in index order. UnfinishedSettingError, listing
    every setting's status, if there are none: nothing could be read from the experiment."""
    settings = large_data_settings(root)
    done = [s for s in settings if s.done]
    if not done:
        statuses = {s.index: s.status for s in settings}
        raise UnfinishedSettingError(f"no setting is done at {root}; statuses: {statuses}")
    return done


# --------------------------------------------------------------------------- data


def _cast(t, device: torch.device, dtype: torch.dtype):
    """A floating tensor on `device` in `dtype`; integer tensors (labels) only moved."""
    return t.to(device, dtype) if t.is_floating_point() else t.to(device)


def _cast_dataset(ds: Dataset, device: torch.device, dtype: torch.dtype) -> Dataset:
    def cast_all(tensors):
        return None if tensors is None else {k: _cast(v, device, dtype) for k, v in tensors.items()}

    return replace(
        ds,
        x=_cast(ds.x, device, dtype),
        y=_cast(ds.y, device, dtype),
        Q=None if ds.Q is None else _cast(ds.Q, device, dtype),
        factors=cast_all(ds.factors),
        extras=cast_all(ds.extras),
    )


@dataclass(frozen=True)
class SettingData:
    """The training set, and `test`, new samples of the same teacher (same W_X, W_Y, fresh
    latents) drawn with data seed `test_seed`, both in float64 (`ANALYSIS_DTYPE`). The teacher
    has no label noise, so `test.y` are the noise-free targets: an error against them is the
    error against the teacher."""

    train: Dataset
    test: Dataset
    test_seed: int


def held_out_seed(cfg: Config) -> int:
    """The data seed of the held-out set: the training seed plus `TEST_SEED_OFFSET`."""
    return cfg.data.seed + TEST_SEED_OFFSET


def data_of(setting: LargeDataSetting, n_test: int, device: torch.device) -> SettingData:
    """The data are a pure function of the config and its dtype, so they are generated in the
    config's own dtype on the CPU, exactly as training saw them, and then cast to float64 on
    `device`. Nothing is read from or written into the setting's cache."""
    cfg = setting.cfg
    cpu = torch.device("cpu")
    train = make_dataset(cfg.data, cpu, resolve_dtype(cfg.dtype))
    test = random_test_set(cfg.data, train, n_test, seed=held_out_seed(cfg))
    return SettingData(
        _cast_dataset(train, device, ANALYSIS_DTYPE),
        _cast_dataset(test.dataset, device, ANALYSIS_DTYPE),
        test.seed,
    )


def setting_data(root, index: int, n_test: int = 128, device: str = DEFAULT_DEVICE) -> SettingData:
    """The training set and an `n_test`-point held-out set of setting `index` (`SettingData`)."""
    return data_of(_setting(root, index), n_test, torch.device(device))


def setting_spectra(root, index: int) -> ld.DataSpectra:
    """`fct.large_data.data_spectra` of the setting's training set: the singular values of X
    and Y and the commutator [XX^T, YY^T]. The data are a pure function of the config, so this
    needs no training and works for a setting that has not run. The data are generated in the
    run's dtype and only then cast to float64, so singular values at that dtype's round-off
    are not rank: the rank tolerance uses the eps of the run's dtype."""
    setting = _setting(root, index)
    train = data_of(setting, 1, torch.device(DEFAULT_DEVICE)).train
    return ld.data_spectra(train.x, train.y, eps=torch.finfo(resolve_dtype(setting.cfg.dtype)).eps)


# --------------------------------------------------------------------------- loss curves


@dataclass(frozen=True)
class LossCurves:
    epochs: np.ndarray  # (T,) the logged epochs
    loss: np.ndarray  # (B, T) each chain's loss; (1, T) for a single network
    sample_epochs: np.ndarray  # (S,) the epochs at which samples were drawn


def curves_of(history: History, schedule: list[int]) -> LossCurves:
    loss = np.asarray(history["loss"], dtype=np.float64)
    # an ensemble logs a list over members per epoch (T, B); a single network a number (T,)
    loss = loss.reshape(1, -1) if loss.ndim == 1 else loss.T
    return LossCurves(
        epochs=np.asarray(history["epoch"]), loss=loss, sample_epochs=np.asarray(schedule)
    )


def loss_curves(root, index: int) -> LossCurves:
    """Each chain's loss over training (from final.pt's history) and the sample epochs."""
    setting = _done_setting(root, index)
    history = read_field(cache_paths(setting.directory).train / "final.pt", "history")
    return curves_of(history, sample_epochs(setting.cfg.train))


# --------------------------------------------------------------------------- reading samples


@dataclass(frozen=True)
class ObservableSpec:
    """The choices behind the observables, which the cache is keyed on: the number of
    directions u_k that Phi is projected on, the number of top eigenvalues of Phi, and the
    number of held-out points the test error is measured on."""

    n_dirs: int = 3
    n_eigs: int = 3
    n_test: int = 128


@dataclass(frozen=True)
class SampleObservables:
    """`epochs` (S,) the sample epochs; `observables` maps each name of
    `fct.large_data.observables` but "f_test" (which is B x n_test x D_out per sample and
    nothing reads it), plus "test_mse", the mean squared error of f_test against the noise-free
    teacher, to an array (B, S, ...); `initial` the same at each chain's initial state,
    (B, ...)."""

    epochs: np.ndarray
    observables: dict[str, np.ndarray]
    initial: dict[str, np.ndarray]

    @property
    def B(self) -> int:
        return next(iter(self.observables.values())).shape[0]

    @property
    def S(self) -> int:
        return len(self.epochs)


def _check_ensemble(cfg: Config) -> None:
    if cfg.net.B < 2:
        raise ValueError(f"large_data_view reads ensembles, but net.B = {cfg.net.B}")


def initial_net(setting: LargeDataSetting, data: SettingData):
    """The ensemble as training builds it (each chain's weights from `member_seed`, drawn in
    the config's dtype on the CPU), then converted to float64 on the data's device."""
    cfg = setting.cfg
    cpu, dtype = torch.device("cpu"), resolve_dtype(cfg.dtype)
    net = make_net_from_config(cfg, data.train.x.shape[1], data.train.y.shape[1], cpu, dtype)
    return net.to(data.train.x.device, ANALYSIS_DTYPE)


def _stack(per_sample: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """(B, ...) per sample -> (B, S, ...)."""
    return {k: np.stack([d[k] for d in per_sample], axis=1) for k in per_sample[0]}


def _measure(net, inputs: ld.ObservableInputs, y_test: torch.Tensor) -> dict[str, np.ndarray]:
    """The observables of one net (an ensemble: leading axis B) as numpy arrays, "f_test"
    reduced to "test_mse" (the mean over the flattened test outputs, as compute_loss's mse)."""
    values = ld.observables(net, inputs)
    mse = (values.pop("f_test") - y_test.flatten()).square().mean(-1)
    return {k: v.cpu().numpy() for k, v in {**values, "test_mse": mse}.items()}


def _phi_of(net, x: torch.Tensor) -> dict[str, np.ndarray]:
    return ld.phi_summary_from_features(ld.hidden_features(net, x))


def sample_nets(setting: LargeDataSetting, device: torch.device):
    """Each sample as a float64 net on `device`, one file at a time: the previous sample is
    released before the next is loaded, so only one is in memory."""
    cfg = setting.cfg
    for sample in load_samples(setting.directory, cfg):
        yield sample_net(cfg, sample, device=device, dtype=ANALYSIS_DTYPE)


def _compute_observables(
    setting: LargeDataSetting, spec: ObservableSpec, device: torch.device
) -> Arrays:
    cfg = setting.cfg
    _check_ensemble(cfg)
    data = data_of(setting, spec.n_test, device)
    template = initial_net(setting, data)
    inputs = ld.observable_inputs(
        data.train.x,
        data.train.y,
        data.test.x,
        loss_coefficients(cfg.train),
        n_dirs=spec.n_dirs,
        n_eigs=spec.n_eigs,
        weight_penalty=make_weight_penalty(cfg, template),
    )
    measured = [_measure(net, inputs, data.test.y) for net in sample_nets(setting, device)]
    return {
        "meta": {"epochs": np.asarray(sample_epochs(cfg.train))},
        "observables": _stack(measured),
        "initial": _measure(template, inputs, data.test.y),
    }


def _compute_phi(setting: LargeDataSetting, device: torch.device) -> Arrays:
    _check_ensemble(setting.cfg)
    x = data_of(setting, 1, device).train.x
    summaries = [_phi_of(net, x) for net in sample_nets(setting, device)]
    return {
        "meta": {"epochs": np.asarray(sample_epochs(setting.cfg.train))},
        "phi": _stack(summaries),
    }


# --- the cache

# Named arrays by part ("meta" holds "epochs"), what a cache file stores.
Arrays = dict[str, dict[str, np.ndarray]]


def _base_key(setting: LargeDataSetting) -> dict:
    """What every cached array depends on: the train hash (weights, data, net, loss), the
    sample schedule, the observable definition (`OBSERVABLE_DEFINITION`) and the dtype of the
    computation. The device is not in it: it changes values only at float64 round-off."""
    return {
        "train_hash": train_hash(setting.cfg),
        "sample_epochs": sample_epochs(setting.cfg.train),
        "definition": OBSERVABLE_DEFINITION,
        "dtype": str(ANALYSIS_DTYPE),
    }


def cache_key(setting: LargeDataSetting, spec: ObservableSpec) -> dict:
    """The key of the observables cache: the base key, the spec, and the seed that fixes the
    held-out set."""
    return {
        **_base_key(setting),
        "n_dirs": spec.n_dirs,
        "n_eigs": spec.n_eigs,
        "n_test": spec.n_test,
        "test_seed": held_out_seed(setting.cfg),
    }


def phi_cache_key(setting: LargeDataSetting) -> dict:
    """The key of the Phi-summaries cache: the base key alone. Phi is measured on the training
    inputs, which the train hash fixes, so it does not depend on the observable spec."""
    return _base_key(setting)


def key_digest(key: dict) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _refuse_other_key(path: Path, stored, key: dict) -> None:
    if not isinstance(stored, dict):
        raise TypeError(f"{path} is not a sample cache (it has no key)")
    differing = [
        f"{k}: cached {stored.get(k)!r}, now {key[k]!r}" for k in key if stored.get(k) != key[k]
    ]
    extra = sorted(set(stored) - set(key))
    if extra:
        differing.append(f"fields only in the cache: {extra}")
    if differing:
        raise StaleCacheError(
            f"{path} was computed under other settings ({'; '.join(differing)}); delete it to "
            "recompute"
        )


def _tensors(arrays: Arrays) -> dict:
    return {
        part: {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in named.items()}
        for part, named in arrays.items()
    }


def _arrays(tensors: dict) -> Arrays:
    return {part: {k: v.numpy() for k, v in named.items()} for part, named in tensors.items()}


def cached(path: Path, key: dict, compute: Callable[[], Arrays]) -> Arrays:
    """The cache at `path` if there is one, else compute and save it. A cache of another key
    raises StaleCacheError naming the fields that differ, and one that cannot be read raises
    ValueError: neither is reused or overwritten. save_artefact renames a finished file into
    place, so an interrupted write leaves no cache (only a `.tmp` file, which is not read)."""
    if path.exists():
        _refuse_other_key(path, read_field(path, "key"), key)
        return _arrays(load_artefact(path, key_digest(key), "cpu")["arrays"])
    arrays = compute()
    save_artefact(path, {"key": key, "arrays": _tensors(arrays)}, key_digest(key))
    return arrays


def sample_observables(
    root, index: int, spec: ObservableSpec | None = None, device: str = DEFAULT_DEVICE
) -> SampleObservables:
    """The observables of every sample of setting `index` (`SampleObservables`), computed in
    float64 on `device` and cached in SETTING/analysis/sample_observables.pt.
    UnfinishedSettingError unless the setting is done; StaleCacheError for a cache computed
    under another train hash, `spec`, schedule, dtype, held-out seed or observable
    definition."""
    spec = ObservableSpec() if spec is None else spec
    setting = _done_setting(root, index)
    path = cache_paths(setting.directory).analysis / CACHE_FILE
    arrays = cached(
        path,
        cache_key(setting, spec),
        partial(_compute_observables, setting, spec, torch.device(device)),
    )
    return SampleObservables(arrays["meta"]["epochs"], arrays["observables"], arrays["initial"])


def setting_phi_summaries(root, index: int, device: str = DEFAULT_DEVICE) -> dict[str, np.ndarray]:
    """The `fct.large_data.phi_summary` statistics of Phi (on the training inputs) at every
    chain and sample of setting `index`, each (B, S), computed from the features without forming
    Phi (`fct.large_data.phi_summary_from_features`) in float64 and cached in
    SETTING/analysis/phi_summaries.pt, apart from the observables (they do not share a key)."""
    setting = _done_setting(root, index)
    path = cache_paths(setting.directory).analysis / PHI_CACHE_FILE
    arrays = cached(
        path, phi_cache_key(setting), partial(_compute_phi, setting, torch.device(device))
    )
    return arrays["phi"]


def phi_by_setting(
    root, device: str = DEFAULT_DEVICE, indices: Sequence[int] | None = None
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """(N, summaries): the widths of the settings `indices` (default all) and each one's
    `setting_phi_summaries`. UnfinishedSettingError if one of them is not done, ExpError for an
    index out of range."""
    settings = large_data_settings(root)
    chosen = settings if indices is None else [_setting(root, i) for i in indices]
    summaries = [setting_phi_summaries(root, s.index, device) for s in chosen]
    return np.array([s.N for s in chosen], dtype=float), summaries


def phi_scaling(
    root,
    weighted: bool = False,
    device: str = DEFAULT_DEVICE,
    indices: Sequence[int] | None = None,
) -> ld.PhiScaling:
    """`fct.large_data.phi_scaling_from_summaries` over the settings `indices` (default all) of
    the experiment: each statistic's mean over the chains and samples of each width, its SE over
    the B chains (the samples of a chain are autocorrelated: they are not pooled as independent
    draws) and the log-log slopes against N (needs >= 3 widths). `indices` lets a notebook fit
    the settings that are done while others are still running."""
    widths, summaries = phi_by_setting(root, device, indices)
    return ld.phi_scaling_from_summaries(widths, summaries, weighted)


# --------------------------------------------------------------------------- predictions


@dataclass(frozen=True)
class Predictions:
    """The outputs of every chain at one sample epoch against the teacher's noise-free targets:
    `f_train` (B, P, D_out) and `f_test` (B, n_test, D_out) the chains' outputs, `y_train` and
    `y_test` the targets, float64."""

    epoch: int
    f_train: np.ndarray
    y_train: np.ndarray
    f_test: np.ndarray
    y_test: np.ndarray


def sample_predictions(
    root, index: int, sample: int = -1, n_test: int = 128, device: str = DEFAULT_DEVICE
) -> Predictions:
    """The outputs of all chains at the `sample`-th sample (a negative index counts from the
    last; IndexError out of range) of setting `index`, on the training inputs and `n_test`
    held-out ones. Loads that one sample file; nothing is cached. UnfinishedSettingError unless
    the setting is done."""
    setting = _done_setting(root, index)
    _check_ensemble(setting.cfg)
    schedule = sample_epochs(setting.cfg.train)
    if not -len(schedule) <= sample < len(schedule):
        raise IndexError(f"sample {sample} is out of range for {len(schedule)} samples per chain")
    data = data_of(setting, n_test, torch.device(device))
    net = sample_net(
        setting.cfg,
        load_samples(setting.directory, setting.cfg)[sample],
        device=torch.device(device),
        dtype=ANALYSIS_DTYPE,
    )
    with torch.no_grad():
        f_train, f_test = net(data.train.x)[1], net(data.test.x)[1]
    return Predictions(
        epoch=schedule[sample],
        f_train=f_train.cpu().numpy(),
        y_train=data.train.y.cpu().numpy(),
        f_test=f_test.cpu().numpy(),
        y_test=data.test.y.cpu().numpy(),
    )


@dataclass(frozen=True)
class Baseline:
    """The errors of two predictors that ignore the inputs, on the training set and on the
    held-out set (mean squared error against the noise-free targets):

    - zero_*: predict 0 for every output, the mean of y^2: what the prior's mean output scores
      (the weight prior is symmetric, so a net drawn from it predicts 0 on average);
    - mean_*: predict each output's mean over the training set. The teacher is not zero-mean
      (its latents are positive), so this is lower than zero_*; the held-out score is the
      error of the best constant a fit could have learned from the data alone.

    A sample that has learned the task scores well below both; at them it has not."""

    zero_train: float
    zero_test: float
    mean_train: float
    mean_test: float


def baseline_mse(root, index: int, spec: ObservableSpec | None = None) -> Baseline:
    """`Baseline` of setting `index` on its training set and the held-out set of
    `spec.n_test` points that `sample_observables` with the same `spec` uses (default spec: the
    same 128). No training is needed."""
    spec = ObservableSpec() if spec is None else spec
    data = setting_data(root, index, spec.n_test)
    return baseline_of(data.train.y, data.test.y)


def baseline_of(y: torch.Tensor, y_test: torch.Tensor) -> Baseline:
    """`Baseline` of the targets `y` (P, D_out) of a training set and `y_test` of a held-out
    set: the training mean is taken over `y` only, as a fit to the data alone would."""
    centre = y.mean(dim=0)
    return Baseline(
        zero_train=float(y.square().mean()),
        zero_test=float(y_test.square().mean()),
        mean_train=float((y - centre).square().mean()),
        mean_test=float((y_test - centre).square().mean()),
    )


# --------------------------------------------------------------------------- mixing


def scalar_observables(obs: SampleObservables) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, theta (B, S, k), theta0 (B, k)): every observable, a vector one (B, S, d) as d
    components named "name[j]". ValueError unless every value is finite."""
    names, columns, initial = [], [], []
    for name, value in obs.observables.items():
        theta = as_float64(value, name, (2, 3))
        theta0 = as_float64(obs.initial[name], f"initial {name}", (1, 2))
        if theta.ndim == 2:
            theta, theta0 = theta[..., None], theta0[..., None]
            names.append(name)
        else:
            names.extend(f"{name}[{j}]" for j in range(theta.shape[-1]))
        columns.append(theta)
        initial.append(theta0)
    return names, np.concatenate(columns, axis=-1), np.concatenate(initial, axis=-1)


@contextmanager
def _recorded_warnings():
    """Yields a list that, on exit, holds the messages of the `ShortChainWarning`s raised in the
    block (which are not shown). Every other warning is re-issued: it is not ours to hide."""
    short: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield short
    for w in caught:
        if issubclass(w.category, ShortChainWarning):
            short.append(str(w.message))
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)


@dataclass(frozen=True)
class MixingRow:
    """The mixing measures of one scalar observable (`fct.mixing`). A measure that is undefined
    (too few samples or chains, a constant observable) is None, with the reason in
    `undefined[measure]`; `warnings` holds the messages of the `ShortChainWarning`s raised
    while computing the row (the estimates are then unreliable: see `fct.mixing`).

    tau_int and ess are (B,) per chain; multichain_ess is the split rank-normalised one; acf
    (B, S) the autocorrelation function of each chain (`fct.mixing.autocorrelation`), defined
    where tau_int is (the reason is then in `undefined["tau_int"]`)."""

    name: str
    tau_int: np.ndarray | None
    ess: np.ndarray | None
    multichain_ess: float | None
    rhat: RHat | None
    cross_chain: CrossChainCorrelation | None
    initial: InitialCorrelation | None
    undefined: dict[str, str]
    warnings: tuple[str, ...]
    acf: np.ndarray | None = None


def _attempt(undefined: dict[str, str], measure: str, compute: Callable):
    """compute(), or None with the reason recorded when `fct.mixing` says the measure is
    undefined for these arrays (`UndefinedMeasureError`: too few draws or chains, a constant).
    Any other error (a shape mismatch, non-finite values) is a bug or bad input and
    propagates."""
    try:
        return compute()
    except UndefinedMeasureError as err:
        undefined[measure] = str(err)
        return None


def _mixing_row(name: str, theta: np.ndarray, theta0: np.ndarray) -> MixingRow:
    undefined: dict[str, str] = {}
    with _recorded_warnings() as short:
        tau = _attempt(undefined, "tau_int", partial(integrated_autocorr_time, theta))
        ess = None if tau is None else theta.shape[1] / tau
        mc_ess = _attempt(undefined, "multichain_ess", partial(multichain_ess, theta))
        r_hat = _attempt(undefined, "rhat", partial(rhat, theta))
        cross = _attempt(undefined, "cross_chain", partial(cross_chain_correlation, theta))
        init = _attempt(undefined, "initial", partial(initial_state_correlation, theta, theta0))
    acf = None if tau is None else autocorrelation(theta)
    return MixingRow(name, tau, ess, mc_ess, r_hat, cross, init, undefined, tuple(short), acf)


def mixing_summary(obs: SampleObservables) -> list[MixingRow]:
    """One `MixingRow` per scalar observable (`scalar_observables`): tau_int and ESS per chain,
    the split multi-chain ESS, rank-normalised R-hat, the cross-chain correlation and the
    initial-state correlation, each exactly as `fct.mixing` gives it for that observable's
    (B, S) array. At small N and few samples most are undefined and say why."""
    names, theta, theta0 = scalar_observables(obs)
    return [_mixing_row(name, theta[..., j], theta0[:, j]) for j, name in enumerate(names)]


# Fewest points per chain, after thinning, that the energy test is run on. The automatic thin is
# ceil(2 tau_hat), tau_hat from the same samples, and S / tau_hat is biased low when it is
# small; the test then runs only on chains whose tau was underestimated, and rejects equal
# distributions too often (0.06 to 0.10 at the 5% level, at tau = 16 and S = 101). Requiring
# 6 points, S > 5 thin, that is S / tau_hat above 10, removes that selection: tau = 16 at S = 101
# is then undefined, tau = 8 stays defined with the nominal size (0.053).
MIN_POINTS_PER_CHAIN = 6


@dataclass(frozen=True)
class PairwiseEnergy:
    """The pairwise energy tests of `energy_pvalues`. `undefined` is None when they ran; else
    the reason they did not, and everything below it but `names` and `warnings` is None.
    `thin` is the stride between the samples used and `n_points` how many per chain that
    leaves."""

    names: list[str]  # the observables the distances are taken over
    thin: int | None
    n_points: int | None
    pairs: np.ndarray | None  # (n, 2) chain indices b < c
    pvalues: np.ndarray | None  # (n,) permutation p-value of each pair
    qq_uniform: np.ndarray | None  # (n,) uniform quantiles (i + 1/2) / n
    qq_observed: np.ndarray | None  # (n,) the sorted p-values, to plot against qq_uniform
    undefined: str | None
    warnings: tuple[str, ...]


def _pairs(B: int, max_pairs: int | None, rng: np.random.Generator) -> np.ndarray:
    every = np.array(list(itertools.combinations(range(B), 2)))
    if max_pairs is None or max_pairs >= len(every):
        return every
    chosen = np.sort(rng.choice(len(every), size=max_pairs, replace=False))
    return every[chosen]


def auto_thin(theta: np.ndarray) -> int:
    """ceil(2 tau) for theta (B, S, k): tau the largest, over the k observables, of the mean
    over chains of the integrated autocorrelation time (`fct.mixing`). Two tau between kept
    samples leaves them correlated by about exp(-4) for an AR(1) chain (rho^(2 tau) with
    tau = (1 + rho) / (1 - rho)), near enough to independent for the energy test's
    exchangeability. `UndefinedMeasureError` where tau is (S < 5
    or a constant observable)."""
    tau = max(integrated_autocorr_time(theta[..., j]).mean() for j in range(theta.shape[-1]))
    return math.ceil(2 * tau)


def _thin_of(theta: np.ndarray, thin: int | str) -> int:
    if thin == "auto":
        return auto_thin(theta)
    if not isinstance(thin, int) or isinstance(thin, bool) or thin < 1:
        raise ValueError(f"thin must be 'auto' or an int >= 1, got {thin!r}")
    return thin


def energy_pvalues(
    obs: SampleObservables,
    rng: np.random.Generator,
    n_permutations: int = 999,
    max_pairs: int | None = None,
    thin: int | str = "auto",
) -> PairwiseEnergy:
    """The energy-distance permutation p-value (`fct.mixing.energy_test`) of each pair of
    chains b < c, over all scalar observables at once (standardised within the pair). Under
    equal distributions the p-values are uniform: a QQ plot of `qq_observed` against
    `qq_uniform` shows departures. With `max_pairs` a random subset (drawn with `rng`, kept in
    row-major pair order) of that many pairs, since the cost is that of B (B - 1) / 2 tests;
    None: all.

    The test needs exchangeable points, and samples of one chain are autocorrelated, which
    makes it reject equal distributions far too often (99% of pairs at the 5% level at
    tau_int = 19). So every `thin`-th sample (from the first) is used: "auto" (default)
    takes `auto_thin` (ceil(2 tau_int)); an int is the stride. If fewer than
    `MIN_POINTS_PER_CHAIN` (6) points per chain remain, or tau is undefined for "auto", the
    result is `undefined` with the reason, and no p-values: the samples cannot support the test
    (at S = 101: tau_int of about 16 or more). Six points is S > 5 thin, that is S / tau_hat
    above 10: with fewer the test would run only where tau happened to be underestimated, and
    reject too often (see `MIN_POINTS_PER_CHAIN`). The
    p-values of the pairs share chains, so they are not independent. ValueError for a constant
    observable (explicit `thin`) or a bad `thin`."""
    names, theta, _ = scalar_observables(obs)
    step, no_tau = None, None
    with _recorded_warnings() as short:
        try:
            step = _thin_of(theta, thin)
        except UndefinedMeasureError as err:
            no_tau = f"thin='auto' needs tau_int: {err}"
    if step is None:
        return PairwiseEnergy(names, None, None, None, None, None, None, no_tau, tuple(short))
    kept = theta[:, ::step]
    n_points = kept.shape[1]
    if n_points < MIN_POINTS_PER_CHAIN:
        reason = (
            f"thinning by {step} leaves {n_points} points per chain, fewer than the "
            f"{MIN_POINTS_PER_CHAIN} the energy test needs (S = {theta.shape[1]} samples per "
            "chain); the chains are too short for their autocorrelation time"
        )
        return PairwiseEnergy(names, step, n_points, None, None, None, None, reason, tuple(short))
    pairs = _pairs(kept.shape[0], max_pairs, rng)
    pvalues = np.array([energy_test(kept[list(p)], rng, n_permutations).pvalues[0] for p in pairs])
    n = len(pvalues)
    qq_uniform, qq_observed = (np.arange(n) + 0.5) / n, np.sort(pvalues)
    return PairwiseEnergy(
        names, step, n_points, pairs, pvalues, qq_uniform, qq_observed, None, tuple(short)
    )


@dataclass(frozen=True)
class SettingMixing:
    """Everything the mixing figures of one setting draw: its observables, one `MixingRow` per
    scalar observable and the pairwise energy tests."""

    obs: SampleObservables
    rows: list[MixingRow]
    energy: PairwiseEnergy


def setting_mixing(
    root,
    index: int,
    seed: int = 0,
    n_permutations: int = 999,
    max_pairs: int | None = None,
    device: str = DEFAULT_DEVICE,
) -> SettingMixing:
    """`sample_observables`, `mixing_summary` and `energy_pvalues` of setting `index`. The
    permutations are drawn from `np.random.default_rng(seed)`, so the p-values repeat."""
    obs = sample_observables(root, index, device=device)
    energy = energy_pvalues(obs, np.random.default_rng(seed), n_permutations, max_pairs)
    return SettingMixing(obs, mixing_summary(obs), energy)
