"""From a toy experiment ROOT (the `toy` preset) to what the toy notebook shows: the facet
selector, the read-only loader and the overview of every setting.

Two layers here, the third (the figures and their text) in `fct.toy_report`:

- Selection (pure): the experiment's two linked axes, the latent spectrum
  `data.toy_sector_dims+data.toy_sector_radii` and the activation `net.phi+train.neg_lambda`,
  are picked by short names ("iso", "two-lambda", "two-d"; "id", "relu", "tanh"), by a whole
  axis value, or by one field of a linked axis (`choose_toy_setting`). A name must match
  exactly; a number given for a numeric field snaps to that field's nearest value; an axis left
  out takes its first value; every snap and default is said in `choice_text`.
- I/O (read-only): `load_toy_setting` reads one setting, a done one from train/final.pt with all
  its chain samples, a partial one (a run cut by the walltime) from its latest checkpoint with
  the samples written so far, and says which in `load_text`. `load_overview` reads the end
  state of every setting. Nothing under ROOT is generated, cached or written: the dataset is
  read with `fct.cache.load_artefact`, never through `fct.data.get_dataset`, which would
  generate a missing file.
"""

import math
import numbers
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from fct.cache import cache_paths, load_artefact
from fct.config import Config, TrainConfig, resolve_dtype
from fct.exp import (
    AXIS_LINK,
    ExpConfig,
    Setting,
    axis_fields,
    expand,
    load_exp,
    same_value,
    setting_config,
    setting_dir,
    setting_status,
)
from fct.exp_view import snap_to_axis
from fct.model import Net
from fct.report import ROOT_ENV
from fct.tasks import Dataset
from fct.toy_analysis import ToyRun, check_toy_config, toy_encoders, toy_run
from fct.toy_stats import OVERVIEW_COLUMNS, setting_overview
from fct.train import load_latest_checkpoint, load_samples, load_trained, sample_net

SPECTRUM_AXIS = "data.toy_sector_dims+data.toy_sector_radii"
ACTIVATION_AXIS = "net.phi+train.neg_lambda"
ALIASES = {"spectrum": SPECTRUM_AXIS, "phi": ACTIVATION_AXIS}
DEFAULT_ROOT_NAME = "toy-exp"  # the toy experiment beside the package, in the project root
_COUNT_WORDS = {2: "two", 3: "three", 4: "four"}
CPU = torch.device("cpu")


# ------------------------------------------------------------------------------ names
def spectrum_name(dims: Sequence[int], radii: Sequence[float]) -> str:
    """The short name of a latent spectrum: "iso" for one sector; with M sectors, "M-d" when
    their dimensions differ, else "M-lambda" when their radii (so their variances) differ, else
    "M-sector"; M is a word up to four ("two-lambda")."""
    if len(dims) != len(radii) or not dims:
        raise ValueError(f"need one radius per sector, got dims {dims} and radii {radii}")
    if len(dims) == 1:
        return "iso"
    count = _COUNT_WORDS.get(len(dims), str(len(dims)))
    if len(set(dims)) > 1:
        return f"{count}-d"
    return f"{count}-lambda" if len(set(radii)) > 1 else f"{count}-sector"


def _short_field(field: str) -> str:
    return field.rsplit(".", 1)[-1]


def _format(value: Any) -> str:
    if isinstance(value, list | tuple):
        return "[" + ", ".join(map(_format, value)) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def value_label(axis: str, value: Any) -> str:
    """An axis value in full: "phi=id, neg_lambda=100000" for a linked axis."""
    fields = axis_fields(axis)
    values = value if len(fields) > 1 else [value]
    return ", ".join(f"{_short_field(f)}={_format(v)}" for f, v in zip(fields, values, strict=True))


def _preferred_name(axis: str, value: Any) -> str:
    if axis == SPECTRUM_AXIS:
        return spectrum_name(*value)
    if AXIS_LINK in axis:
        names = [v for v in value if isinstance(v, str)]
        return names[0] if names else value_label(axis, value)
    return _format(value)


def axis_names(axis: str, values: Sequence[Any]) -> list[str]:
    """The short name of each value of an axis: the spectrum's (`spectrum_name`), the name in a
    linked value (the activation's phi), or the value itself. If two values would share a name,
    every value is named in full (`value_label`), so a name always picks one value."""
    names = [_preferred_name(axis, v) for v in values]
    return names if len(set(names)) == len(names) else [value_label(axis, v) for v in values]


def _unique(values: Sequence[Any]) -> list:
    out: list = []
    for value in values:
        if not any(same_value(value, seen) for seen in out):
            out.append(value)
    return out


def experiment_axes(settings: Sequence[Setting]) -> dict[str, list]:
    """Each axis's values in index order. ValueError if the settings vary different axes."""
    axes = list(settings[0].axes)
    if any(list(s.axes) != axes for s in settings):
        raise ValueError("the settings do not all have the same axes")
    return {axis: _unique([s.axes[axis] for s in settings]) for axis in axes}


# ------------------------------------------------------------------------------ choosing
@dataclass(frozen=True)
class FacetPick:
    """The value chosen on one axis, its short name, and how it was reached: "chosen", a snap
    ("neg_lambda 90000 snapped to 100000") or "not chosen" (the axis's first value)."""

    axis: str
    value: Any
    name: str
    how: str


@dataclass(frozen=True)
class ToyChoice:
    setting: Setting
    picks: tuple[FacetPick, ...]


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _resolve_key(key: str, axes: Mapping[str, list]) -> tuple[str, int | None]:
    """(axis, field index or None for the whole value) that a FACETS key names."""
    if key in ALIASES and ALIASES[key] in axes:
        return ALIASES[key], None
    if key in axes:
        return key, None
    for axis in axes:
        fields = axis_fields(axis)
        if len(fields) > 1 and key in fields:
            return axis, fields.index(key)
    aliases = [a for a, axis in ALIASES.items() if axis in axes]
    fields = [f for axis in axes for f in axis_fields(axis) if len(axis_fields(axis)) > 1]
    raise ValueError(
        f"{key!r} is not a facet; use a short name {aliases}, an axis {list(axes)}, or a field "
        f"of a linked axis {fields}"
    )


def _matching(axis: str, values: list, request: Any) -> tuple[list[int], str]:
    """(indices of the values a whole-value request matches, how)."""
    names = axis_names(axis, values)
    if isinstance(request, str):
        found = [i for i, name in enumerate(names) if name == request]
    elif _is_number(request) and all(map(_is_number, values)):
        snapped = snap_to_axis(request, values)
        found = [i for i, v in enumerate(values) if same_value(v, snapped.value)]
        if not snapped.exact:
            how = f"{_short_field(axis)} {_format(request)} snapped to {_format(snapped.value)}"
            return found, how
    else:
        found = [i for i, v in enumerate(values) if same_value(v, request)]
    if not found:
        raise ValueError(
            f"{_short_field(axis)} {request!r} is not one of the names {', '.join(names)} "
            f"(values {[value_label(axis, v) for v in values]})"
        )
    return found, "chosen"


def _matching_field(axis: str, values: list, field: int, request: Any) -> tuple[list[int], str]:
    """(indices of the values whose field `field` a request matches, how): a number snaps to
    the field's nearest value, anything else must equal one."""
    name = _short_field(axis_fields(axis)[field])
    candidates = _unique([v[field] for v in values])
    how = "chosen"
    if _is_number(request) and all(map(_is_number, candidates)):
        snapped = snap_to_axis(request, candidates)
        if not snapped.exact:
            how = f"{name} {_format(request)} snapped to {_format(snapped.value)}"
        request = snapped.value
    found = [i for i, v in enumerate(values) if same_value(v[field], request)]
    if not found:
        raise ValueError(f"{name} {request!r} is not one of {[_format(c) for c in candidates]}")
    return found, how


def choose_toy_setting(settings: Sequence[Setting], facets: Mapping[str, Any]) -> ToyChoice:
    """The one setting that every FACETS entry picks (module docstring). ValueError for a key or
    value that is not in the experiment; LookupError when no value of an axis meets all the
    requests on it, or several do."""
    axes = experiment_axes(settings)
    allowed: dict[str, set[int]] = {axis: set(range(len(v))) for axis, v in axes.items()}
    notes: dict[str, list[str]] = {axis: [] for axis in axes}
    requested: dict[str, list[str]] = {axis: [] for axis in axes}
    for key, request in facets.items():
        axis, field = _resolve_key(key, axes)
        if field is None:
            found, how = _matching(axis, axes[axis], request)
        else:
            found, how = _matching_field(axis, axes[axis], field, request)
        allowed[axis] &= set(found)
        requested[axis].append(f"{key}={request!r}")
        if how != "chosen":
            notes[axis].append(how)
    picks = []
    for axis, values in axes.items():
        names = axis_names(axis, values)
        left = sorted(allowed[axis])
        if not requested[axis]:
            picks.append(FacetPick(axis, values[0], names[0], "not chosen"))
            continue
        if not left:
            raise LookupError(f"no value of {axis} meets all of {requested[axis]}")
        if len(left) > 1:
            raise LookupError(
                f"{requested[axis]} leave several values of {axis}: "
                f"{', '.join(names[i] for i in left)}; name one"
            )
        how = "; ".join(notes[axis]) or "chosen"
        picks.append(FacetPick(axis, values[left[0]], names[left[0]], how))
    matches = [s for s in settings if all(same_value(s.axes[p.axis], p.value) for p in picks)]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} settings match {[p.name for p in picks]}")
    return ToyChoice(matches[0], tuple(picks))


def _axis_title(axis: str) -> str:
    return next((alias for alias, a in ALIASES.items() if a == axis), axis)


def choice_text(choice: ToyChoice) -> str:
    """Which setting was selected, every value that was snapped, and every axis not chosen."""
    parts = [
        f"{_axis_title(p.axis)} **{p.name}** ({value_label(p.axis, p.value)})" for p in choice.picks
    ]
    text = f"Selected setting {choice.setting.index}: " + "; ".join(parts) + "."
    snapped = [p.how for p in choice.picks if p.how not in ("chosen", "not chosen")]
    if snapped:
        text += " Nearest values: " + "; ".join(snapped) + "."
    defaulted = [f"{_axis_title(p.axis)}={p.name}" for p in choice.picks if p.how == "not chosen"]
    if defaulted:
        text += " Axes not chosen take their first value: " + ", ".join(defaulted) + "."
    return text


def setting_name(setting: Setting, axes: Mapping[str, list]) -> str:
    """ "two-lambda / id": the short names (`axis_names` over the experiment's `axes`) of a
    setting's axis values, in axis order."""

    def name(axis: str, value: Any) -> str:
        index = next(i for i, v in enumerate(axes[axis]) if same_value(v, value))
        return axis_names(axis, axes[axis])[index]

    return " / ".join(name(axis, value) for axis, value in setting.axes.items())


# ------------------------------------------------------------------------------ I/O
def default_root() -> Path:
    """$FCT_EXP_ROOT if it is set, else toy-exp/ in the project root (beside fct/)."""
    env = os.environ.get(ROOT_ENV)
    return Path(env) if env else Path(__file__).resolve().parents[1] / DEFAULT_ROOT_NAME


def load_toy_exp(root: Path | str | None = None) -> tuple[Path, ExpConfig, list[Setting]]:
    """(ROOT, its experiment, its settings), ROOT defaulting to `default_root()`.
    FileNotFoundError if ROOT holds no exp.json."""
    root = default_root() if root is None else Path(root)
    exp = load_exp(root)
    return root, exp, expand(exp)


def _cpu_config(exp: ExpConfig, setting: Setting) -> Config:
    """The setting's config on the CPU; the device is in no hash."""
    return setting_config(exp, setting).model_copy(update={"device": "cpu"})


def read_dataset(directory: Path, cfg: Config) -> Dataset:
    """The setting's data/dataset.pt, checked against its data hash; FileNotFoundError if it is
    absent (it is never generated here)."""
    path = cache_paths(directory).data / "dataset.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; the notebook never generates data")
    payload = load_artefact(path, cfg.section_hash("data"), CPU)
    fields = Dataset.__dataclass_fields__
    return Dataset(**{name: payload[name] for name in fields})


@dataclass(frozen=True)
class ChainSamples:
    """The posterior samples of a setting: epochs (S,), encoders W (S, B, N, K) and hidden
    biases b (S, B, N) or None (`fct.toy_analysis.toy_encoders` of each sample).
    `left_out` counts the samples on disk after the loaded step, which are not read."""

    epochs: tuple[int, ...]
    W: Tensor
    b: Tensor | None
    left_out: int = 0

    def __len__(self) -> int:
        return len(self.epochs)


def read_chain(directory: Path, cfg: Config, up_to: int) -> ChainSamples | None:
    """The samples written at steps up to `up_to` (the step of the weights read beside them, so
    the chain and the end state never come from different moments of a running job), or None
    for a run that draws no samples or has none that early."""
    if cfg.train.sample_int == 0:
        return None
    samples = load_samples(directory, cfg)
    kept = [i for i, epoch in enumerate(samples.epochs) if epoch <= up_to]
    if not kept:
        return None
    encoders = [toy_encoders(sample_net(cfg, samples[i], device=CPU)) for i in kept]
    b = None if encoders[0][1] is None else torch.stack([e[1] for e in encoders])
    return ChainSamples(
        tuple(samples.epochs[i] for i in kept),
        torch.stack([e[0] for e in encoders]),
        b,
        left_out=len(samples) - len(kept),
    )


@dataclass(frozen=True)
class ToyData:
    """One setting as the notebook reads it: the end state (`run`, the toy analysis's view of
    the net, and `net` itself), the training `history` (every member), the chain samples, and
    where the run is (`step` of `n_steps`; a partial setting is its latest checkpoint)."""

    setting: Setting
    label: str
    status: str
    step: int
    n_steps: int
    run: ToyRun
    net: Net
    history: dict
    chain: ChainSamples | None

    @property
    def provisional(self) -> bool:
        return self.status != "done"

    @property
    def cfg(self) -> Config:
        return self.run.cfg

    @property
    def B(self) -> int:
        return self.run.W.shape[0]


class NoWeightsError(LookupError):
    """A setting with no weights to show; `status` is the status it was read under."""

    def __init__(self, message: str, status: str):
        super().__init__(message)
        self.status = status


def _final_exists(directory: Path) -> bool:
    return (cache_paths(directory).train / "final.pt").exists()


def _read_net(
    root: Path, exp: ExpConfig, setting: Setting, cfg: Config
) -> tuple[str, Net, dict, int]:
    """(status, net, history, epochs completed): final.pt for a done setting, the latest
    checkpoint for a partial one. A partial status with a final.pt beside it is asked again
    once, since a running job may have finished between the two reads; if it stays partial,
    the final.pt holds fewer members than net.B (an extension pending), which this notebook
    does not show. `NoWeightsError` for that and for any status without weights."""
    directory = setting_dir(root, setting)
    status = setting_status(root, exp, setting)
    if status == "partial" and _final_exists(directory):
        status = setting_status(root, exp, setting)
        if status == "partial" and _final_exists(directory):
            raise NoWeightsError(
                f"{directory}: train/final.pt holds fewer members than net.B (an ensemble "
                "extension is pending); this notebook does not show it",
                status,
            )
    dtype = resolve_dtype(cfg.dtype)
    if status == "done":
        net, history = load_trained(directory, cfg, CPU, dtype)
        return status, net, history, cfg.train.n_epochs
    if status == "partial":
        return status, *load_latest_checkpoint(directory, cfg, CPU, dtype)
    raise NoWeightsError(f"{directory} is {status}: there are no weights to show", status)


def load_toy_setting(root: Path, exp: ExpConfig, setting: Setting) -> ToyData:
    """Read one setting (read-only; module docstring). `NoWeightsError` (a LookupError) naming
    the status of a setting with no weights (missing, stale, extension pending)."""
    directory = setting_dir(root, setting)
    cfg = _cpu_config(exp, setting)
    check_toy_config(cfg, str(directory))
    status, net, history, step = _read_net(root, exp, setting, cfg)
    dataset = read_dataset(directory, cfg)
    return ToyData(
        setting=setting,
        label=setting_name(setting, experiment_axes(expand(exp))),
        status=status,
        step=step,
        n_steps=cfg.train.n_epochs,
        run=toy_run(cfg, dataset, net),
        net=net,
        history=history,
        chain=read_chain(directory, cfg, step),
    )


def no_samples_reason(tc: TrainConfig) -> str:
    """Why a run that draws no chain samples (train.sample_int 0) has none, for the texts of the
    sections that read the chain."""
    reason = "this run draws no chain samples (train.sample_int 0)"
    if tc.optimizer == "sgld":
        return reason
    return (
        f"{reason}: Adam converges to one point, the minimum of the loss (the mode of the law "
        "exp(-beta L) that SGLD samples), so there is no chain to read"
    )


def load_text(data: ToyData) -> str:
    """What was read: the setting, its status and progress, and the samples."""
    chain = "no chain samples" if data.chain is None else f"{len(data.chain)} chain samples"
    epochs = (
        "" if data.chain is None else f" (steps {data.chain.epochs[0]}..{data.chain.epochs[-1]})"
    )
    head = f"**{data.label}** (setting {data.setting.index}, `{data.setting.relpath}`)"
    later = data.chain.left_out if data.chain is not None else 0
    skipped = (
        f" {later} sample(s) written after step {data.step} are left out, so the chain ends "
        "where the weights were read."
        if later
        else ""
    )
    sampled = data.cfg.train.samples_on
    unsampled = "" if sampled else f" Note: {no_samples_reason(data.cfg.train)}."
    if data.provisional:
        read = (
            f"its latest checkpoint and the {chain}{epochs} up to it"
            if sampled
            else "its latest checkpoint"
        )
        return (
            f"{head}: **PARTIAL, step {data.step} of {data.n_steps}**. The run has not reached "
            "its end (no final.pt: it stopped, or is still running), so everything below is "
            f"read from {read}: provisional numbers, not the end state.{skipped}{unsampled}"
        )
    return (
        f"{head}: done, step {data.step} of {data.n_steps}; {data.B} members; "
        f"{chain}{epochs}.{skipped}{unsampled}"
    )


def net_outputs(net: Net, x: Tensor) -> Tensor:
    """(B, P, D_out) the members' outputs on x (B = 1 for a single net)."""
    with torch.no_grad():
        Z = net(x)[1]
    return Z if Z.ndim == 3 else Z[None]


# ------------------------------------------------------------------------------ overview
@dataclass(frozen=True)
class OverviewRow:
    """One setting's end state in the overview: its status, step (None without weights) and the
    `fct.toy_stats.overview_values` (None without weights)."""

    setting: Setting
    label: str
    status: str
    step: int | None
    n_steps: int
    values: dict[str, tuple[float, float]] | None


def overview_row(root: Path, exp: ExpConfig, setting: Setting) -> OverviewRow:
    """The `OverviewRow` of one setting, under the status its weights were read with; a setting
    with no weights is listed with the status the loader found."""
    n_steps = _cpu_config(exp, setting).train.n_epochs
    try:
        data = load_toy_setting(root, exp, setting)
    except NoWeightsError as err:
        label = setting_name(setting, experiment_axes(expand(exp)))
        return OverviewRow(setting, label, err.status, None, n_steps, None)
    values = setting_overview(data.run, net_outputs(data.net, data.run.dataset.x))
    return OverviewRow(setting, data.label, data.status, data.step, n_steps, values)


def load_overview(root: Path | str | None = None) -> list[OverviewRow]:
    """`overview_row` of every setting of the experiment, in index order."""
    root, exp, settings = load_toy_exp(root)
    return [overview_row(root, exp, s) for s in settings]


def _cell(value: tuple[float, float]) -> str:
    mean, sem = value
    return "-" if math.isnan(mean) else f"{mean:.3g} ± {sem:.1g}"


def overview_table(rows: Sequence[OverviewRow]) -> str:
    """Markdown: one row per setting, mean ± SE over members of `OVERVIEW_COLUMNS`."""
    head = ["setting", "status", *OVERVIEW_COLUMNS.values()]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for row in rows:
        status = (
            row.status
            if row.step is None or row.status == "done"
            else (f"{row.status} ({row.step}/{row.n_steps})")
        )
        if row.values is None:
            cells = ["-"] * len(OVERVIEW_COLUMNS)
        else:
            cells = [_cell(row.values[key]) for key in OVERVIEW_COLUMNS]
            cells[1] += f" ({row.values['q_pred'][0]:.3g})"
        lines.append(f"| {row.setting.index} {row.label} | {status} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
