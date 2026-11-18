"""The computation behind the large-data notebook: an experiment ROOT of the `large_data` kind
(SGLD with `member_noise`, B chains, a sample schedule, `net.N` as the axis) turned into the
arrays its figures draw. Nothing here plots.

Layers:

- settings: `large_data_settings` lists the settings with their sizes, realised ratios and
  status; every reader below refuses one that is not done (`UnfinishedSettingError`);
- data: `setting_data` (the training set and a held-out set of the same noise-free teacher);
- reading (I/O): `loss_curves`, and `sample_observables`, which reads the samples one file at
  a time, measures `fct.large_data.observables` on each and caches the (B, S, ...) result beside
  the setting; `setting_phi_summaries` and `phi_by_setting` read the Phi summaries from it;
- analysis (pure): `scalar_observables`, `mixing_summary`, `energy_pvalues`, `phi_scaling`.

Arrays have chains first, then samples: observable "loss" is (B, S), "phi_top_eigs" (B, S, k).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from fct import large_data as ld
from fct.cache import StaleCacheError, cache_paths, load_artefact, read_field, save_artefact
from fct.config import Config, resolve_device, resolve_dtype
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
    as_float64,
    cross_chain_correlation,
    energy_test,
    initial_state_correlation,
    integrated_autocorr_time,
    multichain_ess,
    rhat,
)
from fct.phase_view import random_test_set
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
# Bump when the set or meaning of the cached arrays changes, so older caches are refused.
OBSERVABLE_DEFINITION = 1
# Observables that are not scalars of the chain's state: a whole output vector, left out of
# the mixing diagnostics.
VECTOR_OBSERVABLES = ("f_test",)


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


def large_data_settings(root) -> list[LargeDataSetting]:
    """Every setting of the experiment at `root`, in index order. ExpError if it is not a
    large_data experiment (no `large_data` block)."""
    exp = load_exp(Path(root))
    if exp.large_data is None:
        raise ExpError(f"{root} is not a large_data experiment (exp.json has no large_data block)")
    settings = []
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        directory = setting_dir(Path(root), setting)
        P, D, N = cfg.data.P, cfg.data.D_in, cfg.net.N
        _check_record(directory, exp, setting, P / N, P / D)
        status = setting_status(Path(root), exp, setting)
        settings.append(
            LargeDataSetting(setting.index, N, P, D, P / N, P / D, directory, status, cfg)
        )
    return settings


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


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class SettingData:
    """The training set, and `test`, new samples of the same teacher (same W_X, W_Y, fresh
    latents) drawn with data seed `test_seed`. The teacher has no label noise, so `test.y` are
    the noise-free targets: an error against them is the error against the teacher."""

    train: Dataset
    test: Dataset
    test_seed: int


def _data_of(setting: LargeDataSetting, n_test: int) -> SettingData:
    """In memory, on the config's device and dtype: the data are a pure function of the
    config, so nothing is read from or written into the setting's cache."""
    cfg = setting.cfg
    train = make_dataset(cfg.data, resolve_device(cfg), resolve_dtype(cfg.dtype))
    test = random_test_set(cfg.data, train, n_test)
    return SettingData(train, test.dataset, test.seed)


def setting_data(root, index: int, n_test: int = 128) -> SettingData:
    """The training set and an `n_test`-point held-out set of setting `index` (`SettingData`)."""
    return _data_of(_setting(root, index), n_test)


# --------------------------------------------------------------------------- loss curves


@dataclass(frozen=True)
class LossCurves:
    epochs: np.ndarray  # (T,) the logged epochs
    loss: np.ndarray  # (B, T) each chain's loss
    sample_epochs: np.ndarray  # (S,) the epochs at which samples were drawn


def _curves_of(history: History, schedule: list[int]) -> LossCurves:
    return LossCurves(
        epochs=np.asarray(history["epoch"]),
        loss=np.asarray(history["loss"], dtype=np.float64).T,
        sample_epochs=np.asarray(schedule),
    )


def loss_curves(root, index: int) -> LossCurves:
    """Each chain's loss over training (from final.pt's history) and the sample epochs."""
    setting = _done_setting(root, index)
    history = read_field(cache_paths(setting.directory).train / "final.pt", "history")
    return _curves_of(history, sample_epochs(setting.cfg.train))


# --------------------------------------------------------------------------- sample observables


@dataclass(frozen=True)
class ObservableSpec:
    """The choices behind the observables, which the cache is keyed on: the number of
    directions u_k that Phi is projected on, the number of top eigenvalues of Phi, and the
    number of held-out points. n_test sets the size of the cached "f_test" (B, S, n_test D_out)."""

    n_dirs: int = 3
    n_eigs: int = 3
    n_test: int = 128


@dataclass(frozen=True)
class SampleObservables:
    """`epochs` (S,) the sample epochs; `observables` maps each name of
    `fct.large_data.observables` (and "test_mse", the mean squared error of "f_test" against
    the noise-free teacher) to an array (B, S, ...); `initial` the same at each chain's
    initial state, (B, ...); `phi` maps each `fct.large_data.phi_summary` statistic of Phi on
    the training inputs to (B, S)."""

    epochs: np.ndarray
    observables: dict[str, np.ndarray]
    initial: dict[str, np.ndarray]
    phi: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def B(self) -> int:
        return next(iter(self.observables.values())).shape[0]

    @property
    def S(self) -> int:
        return len(self.epochs)


def _measure(net, inputs: ld.ObservableInputs, y_test: torch.Tensor) -> dict[str, np.ndarray]:
    """The observables of one net (an ensemble: leading axis B) as numpy arrays, with "test_mse"
    added (the mean over the flattened test outputs, as compute_loss's mse)."""
    values = ld.observables(net, inputs)
    mse = (values["f_test"] - y_test.flatten()).square().mean(-1)
    return {k: v.cpu().numpy() for k, v in {**values, "test_mse": mse}.items()}


def _phi_of(net, x: torch.Tensor) -> dict[str, np.ndarray]:
    return ld.phi_summary(ld.order_parameter(net, x))


def _initial_net(setting: LargeDataSetting, data: SettingData):
    """The ensemble as training builds it: each chain's weights from `member_seed`."""
    cfg = setting.cfg
    return make_net_from_config(
        cfg,
        data.train.x.shape[1],
        data.train.y.shape[1],
        resolve_device(cfg),
        resolve_dtype(cfg.dtype),
    )


def _stack(per_sample: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """(B, ...) per sample -> (B, S, ...)."""
    return {k: np.stack([d[k] for d in per_sample], axis=1) for k in per_sample[0]}


def _compute_observables(setting: LargeDataSetting, spec: ObservableSpec) -> SampleObservables:
    """Read the samples one by one (each file is loaded, measured and dropped before the next),
    so only the (B, ...) measurements of every sample are kept."""
    cfg = setting.cfg
    if cfg.net.B < 2:
        raise ValueError(f"large_data_view reads ensembles, but net.B = {cfg.net.B}")
    data = _data_of(setting, spec.n_test)
    template = _initial_net(setting, data)
    inputs = ld.observable_inputs(
        data.train.x,
        data.train.y,
        data.test.x,
        loss_coefficients(cfg.train),
        n_dirs=spec.n_dirs,
        n_eigs=spec.n_eigs,
        weight_penalty=make_weight_penalty(cfg, template),
    )
    samples = load_samples(setting.directory, cfg)
    measured, phis = [], []
    for sample in samples:
        net = sample_net(cfg, sample)
        measured.append(_measure(net, inputs, data.test.y))
        phis.append(_phi_of(net, data.train.x))
    return SampleObservables(
        epochs=np.asarray(samples.epochs),
        observables=_stack(measured),
        initial=_measure(template, inputs, data.test.y),
        phi=_stack(phis),
    )


# --- the cache


def cache_key(setting: LargeDataSetting, spec: ObservableSpec) -> dict:
    """What the cached arrays depend on: the train hash (weights, data, net, loss), the
    observable settings, the sample schedule and the observable definition."""
    return {
        "train_hash": train_hash(setting.cfg),
        "n_dirs": spec.n_dirs,
        "n_eigs": spec.n_eigs,
        "n_test": spec.n_test,
        "sample_epochs": sample_epochs(setting.cfg.train),
        "definition": OBSERVABLE_DEFINITION,
    }


def key_digest(key: dict) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def _refuse_other_key(path: Path, stored, key: dict) -> None:
    if not isinstance(stored, dict):
        raise TypeError(f"{path} is not a sample-observables cache (it has no key)")
    differing = [
        f"{k}: cached {stored.get(k)!r}, now {key[k]!r}" for k in key if stored.get(k) != key[k]
    ]
    if differing:
        raise StaleCacheError(
            f"{path} was computed under other settings ({'; '.join(differing)}); delete it to "
            "recompute"
        )


def _to_payload(obs: SampleObservables, key: dict) -> dict:
    as_tensors = lambda d: {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in d.items()}
    return {
        "key": key,
        "epochs": [int(e) for e in obs.epochs],
        "observables": as_tensors(obs.observables),
        "initial": as_tensors(obs.initial),
        "phi": as_tensors(obs.phi),
    }


def _from_payload(payload: dict) -> SampleObservables:
    as_arrays = lambda d: {k: v.numpy() for k, v in d.items()}
    return SampleObservables(
        epochs=np.asarray(payload["epochs"]),
        observables=as_arrays(payload["observables"]),
        initial=as_arrays(payload["initial"]),
        phi=as_arrays(payload["phi"]),
    )


def _cached(path: Path, key: dict, compute: Callable[[], SampleObservables]) -> SampleObservables:
    """The cache at `path` if there is one, else compute and save it. A cache of another key
    raises StaleCacheError naming the fields that differ, and one that cannot be read raises
    ValueError: neither is reused or overwritten. save_artefact renames a finished file into
    place, so an interrupted write leaves no cache (only a `.tmp` file, which is not read)."""
    if path.exists():
        _refuse_other_key(path, read_field(path, "key"), key)
        return _from_payload(load_artefact(path, key_digest(key), "cpu"))
    obs = compute()
    save_artefact(path, _to_payload(obs, key), key_digest(key))
    return obs


def sample_observables(root, index: int, spec: ObservableSpec | None = None) -> SampleObservables:
    """The observables of every sample of setting `index` (`SampleObservables`), cached in
    SETTING/analysis/sample_observables.pt. UnfinishedSettingError unless the setting is done;
    StaleCacheError for a cache computed under another train hash, `spec`, schedule or
    observable definition."""
    spec = ObservableSpec() if spec is None else spec
    setting = _done_setting(root, index)
    path = cache_paths(setting.directory).analysis / CACHE_FILE
    return _cached(path, cache_key(setting, spec), lambda: _compute_observables(setting, spec))


def setting_phi_summaries(root, index: int) -> dict[str, np.ndarray]:
    """The `fct.large_data.phi_summary` statistics of Phi at every chain and sample of setting
    `index`, each (B, S) (from the cached `sample_observables`)."""
    return sample_observables(root, index).phi


def phi_by_setting(root) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """(N, summaries): the widths of the settings and each one's `setting_phi_summaries`.
    UnfinishedSettingError if any setting is not done."""
    settings = large_data_settings(root)
    summaries = [setting_phi_summaries(root, s.index) for s in settings]
    return np.array([s.N for s in settings], dtype=float), summaries


def phi_scaling(root, weighted: bool = False) -> ld.PhiScaling:
    """`fct.large_data.phi_across_settings` over the settings of the experiment: each
    statistic's mean over the B S chain-samples of each width, its SE (which treats them as
    independent: thin or judge against `mixing_summary` first) and the log-log slopes against
    N (needs >= 3 widths)."""
    widths, summaries = phi_by_setting(root)
    return ld.phi_scaling_from_summaries(widths, summaries, weighted)


# --------------------------------------------------------------------------- mixing


def scalar_observables(obs: SampleObservables) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(names, theta (B, S, k), theta0 (B, k)): every scalar observable, a vector one (B, S, d)
    as d components named "name[j]". `VECTOR_OBSERVABLES` are left out. ValueError unless every
    value is finite."""
    names, columns, initial = [], [], []
    for name, value in obs.observables.items():
        if name in VECTOR_OBSERVABLES:
            continue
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


@dataclass(frozen=True)
class MixingRow:
    """The mixing measures of one scalar observable (`fct.mixing`). A measure that is undefined
    (too few samples or chains, a constant observable) is None, with the reason in
    `undefined[measure]`; `warnings` holds the messages of the `ShortChainWarning`s raised
    while computing the row (the estimates are then unreliable: see `fct.mixing`).

    tau_int and ess are (B,) per chain; multichain_ess is the split rank-normalised one."""

    name: str
    tau_int: np.ndarray | None
    ess: np.ndarray | None
    multichain_ess: float | None
    rhat: RHat | None
    cross_chain: CrossChainCorrelation | None
    initial: InitialCorrelation | None
    undefined: dict[str, str]
    warnings: tuple[str, ...]


def _attempt(undefined: dict[str, str], measure: str, compute: Callable):
    """compute(), or None with the reason recorded when `fct.mixing` says the measure is
    undefined for these arrays. Only ValueError is caught: it is what fct.mixing raises for
    too few samples or chains and for constants, and `scalar_observables` has already
    rejected non-finite values, the one other thing it raises on."""
    try:
        return compute()
    except ValueError as err:
        undefined[measure] = str(err)
        return None


def _mixing_row(name: str, theta: np.ndarray, theta0: np.ndarray) -> MixingRow:
    undefined: dict[str, str] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tau = _attempt(undefined, "tau_int", lambda: integrated_autocorr_time(theta))
        row = dict(  # noqa: C408
            tau_int=tau,
            ess=None if tau is None else theta.shape[1] / tau,
            multichain_ess=_attempt(undefined, "multichain_ess", lambda: multichain_ess(theta)),
            rhat=_attempt(undefined, "rhat", lambda: rhat(theta)),
            cross_chain=_attempt(undefined, "cross_chain", lambda: cross_chain_correlation(theta)),
            initial=_attempt(
                undefined, "initial", lambda: initial_state_correlation(theta, theta0)
            ),
        )
    short = tuple(str(w.message) for w in caught if issubclass(w.category, ShortChainWarning))
    for w in caught:  # anything else is not ours to hide
        if not issubclass(w.category, ShortChainWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return MixingRow(name=name, undefined=undefined, warnings=short, **row)


def mixing_summary(obs: SampleObservables) -> list[MixingRow]:
    """One `MixingRow` per scalar observable (`scalar_observables`): tau_int and ESS per chain,
    the split multi-chain ESS, rank-normalised R-hat, the cross-chain correlation and the
    initial-state correlation, each exactly as `fct.mixing` gives it for that observable's
    (B, S) array. At small N and few samples most are undefined and say why."""
    names, theta, theta0 = scalar_observables(obs)
    return [_mixing_row(name, theta[..., j], theta0[:, j]) for j, name in enumerate(names)]


@dataclass(frozen=True)
class PairwiseEnergy:
    names: list[str]  # the observables the distances are taken over
    pairs: np.ndarray  # (n, 2) chain indices b < c
    pvalues: np.ndarray  # (n,) permutation p-value of each pair
    qq_uniform: np.ndarray  # (n,) uniform quantiles (i + 1/2) / n
    qq_observed: np.ndarray  # (n,) the sorted p-values, to plot against qq_uniform


def _pairs(B: int, max_pairs: int | None, rng: np.random.Generator) -> np.ndarray:
    every = np.array(list(itertools.combinations(range(B), 2)))
    if max_pairs is None or max_pairs >= len(every):
        return every
    chosen = np.sort(rng.choice(len(every), size=max_pairs, replace=False))
    return every[chosen]


def energy_pvalues(
    obs: SampleObservables,
    rng: np.random.Generator,
    n_permutations: int = 999,
    max_pairs: int | None = None,
) -> PairwiseEnergy:
    """The energy-distance permutation p-value (`fct.mixing.energy_test`) of each pair of
    chains b < c, over all scalar observables at once (standardised within the pair). Under
    equal distributions the p-values are uniform: a QQ plot of `qq_observed` against
    `qq_uniform` shows departures. With `max_pairs` a random subset (drawn with `rng`, kept in
    row-major pair order) of that many pairs, since the cost is that of B (B - 1) / 2 tests;
    None: all. The p-values share chains, so they are not independent, and samples within a
    chain are autocorrelated (see `fct.mixing.energy_test`). ValueError for a constant
    observable."""
    names, theta, _ = scalar_observables(obs)
    pairs = _pairs(theta.shape[0], max_pairs, rng)
    pvalues = np.array([energy_test(theta[list(p)], rng, n_permutations).pvalues[0] for p in pairs])
    n = len(pvalues)
    return PairwiseEnergy(names, pairs, pvalues, (np.arange(n) + 0.5) / n, np.sort(pvalues))
