"""From an experiment ROOT to the figures of a phase-transition experiment (the phase-transition
notebook): one chosen setting and the whole experiment.

Three layers, as in `fct.report`:

- I/O: `load_exp_results` reads every setting of an experiment (one member of each ensemble
  in full, the whole ensemble's history beside it); `load_setting_data` reads the net and dataset
  (the training set, or the evaluation set of an online run)
  of one member of one setting (its final.pt, or the latest checkpoint of one still running).
- Analysis (pure): `snap_to_axis` and `choose_setting` turn requested values into the nearest
  setting; `exp_selection` assembles the (lambda_r, lambda_w, layer, MIR) records of one facet,
  the mean over each ensemble's members with their spread; `layer_rates`, `neuron_mir_values`
  and `tuning_view` give the data of the tuning plot.
- Plotting: `fct.draw` draws; `tuning_items`, `member_items`, `matrix_items` and `ratio_items`
  assemble the items a notebook cell shows.

The heat-maps are over (train.weight_lambda, train.rate_lambda), which every experiment must have.
Every other axis is a facet (`lambda_exp`: depth and activation; `modularity_phase_transition`:
activation and the hidden length scale); there is one heat-map and scatter per combination of
their values, and the notebook reads the axes from the experiment. A setting still running is
shown from its latest checkpoint and labelled "provisional"; a setting with no usable data, or
whose extension to more ensemble members is pending, is a blank cell, never a made-up value.
"""

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor

from fct.config import Config, resolve_dtype
from fct.data import get_dataset
from fct.draw import fig_mir_matrix, fig_mir_vs_ratio, fig_tuning, spread_label
from fct.exp import load_exp, same_value, setting_config, setting_dir
from fct.exp_report import MirRecord, mir_matrix
from fct.model import MLP
from fct.modularity import FactorInformation, neuron_factor_information, neuron_mir, preference
from fct.report import MIR_KINDS, Item, SettingResult, load_results, setting_label
from fct.tasks import Dataset
from fct.train import load_weights, select_member
from fct.tuning import ORDERS, TuningCurves, select_neurons, tuning_curves

DEPTH_AXIS = "net.L"
PHI_AXIS = "net.phi"
LAMBDA_R_AXIS = "train.rate_lambda"
LAMBDA_W_AXIS = "train.weight_lambda"
SCALE_AXIS = "spatial.hidden.kernel.length_scale"
LAMBDA_AXES = (LAMBDA_W_AXIS, LAMBDA_R_AXIS)  # the heat-map axes
_SHORT_NAMES = {
    DEPTH_AXIS: "L",
    PHI_AXIS: "phi",
    LAMBDA_R_AXIS: "lambda_r",
    LAMBDA_W_AXIS: "lambda_w",
}
KINDS = ("raw", "corrected")  # which of the history's MIR the figures use


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


# ---------------------------------------------------------------------------- snapping
class Snapped(NamedTuple):
    requested: Any
    value: Any  # the axis value nearest to `requested`
    exact: bool


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def snap_to_axis(value: float, candidates: Sequence[float], log: bool = False) -> Snapped:
    """The candidate nearest to `value` (the first of two equally near ones).

    `log=True` measures distance in log10, the spacing of the lambda axes (0.1 is nearer 1.0
    than 0.001); it needs a positive `value` and non-negative candidates. A candidate of 0 is
    on no log scale: only a `value` of exactly 0 is matched to it, and a positive `value` is
    snapped among the positive candidates. Otherwise distance is linear.
    """
    if len(candidates) == 0:
        raise ValueError("candidates are empty")
    if not math.isfinite(value):
        raise ValueError(f"value must be finite, got {value}")
    values = np.asarray(candidates, dtype=float)
    target = float(value)
    pool = np.arange(len(values))
    if log:
        pool = np.flatnonzero(values == 0) if target == 0 else np.flatnonzero(values > 0)
        if target < 0 or np.any(values < 0) or pool.size == 0:
            raise ValueError(
                "a log-scale snap needs a positive value (or 0 with 0 among the candidates) "
                f"and non-negative candidates; got {value} among {list(candidates)} "
                "(non-positive)"
            )
    pooled = values[pool]
    if log and target > 0:
        pooled, target = np.log10(pooled), math.log10(target)
    nearest = int(pool[np.argmin(np.abs(pooled - target))])
    return Snapped(value, candidates[nearest], same_value(candidates[nearest], value))


def _unique(values: Sequence[Any]) -> list:
    out: list = []
    for v in values:
        if not any(same_value(v, u) for u in out):
            out.append(v)
    return out


def axis_values(results: Sequence[SettingResult]) -> dict[str, list]:
    """The values of each axis over all settings: numbers ascending, names in index order.
    ValueError if the experiment lacks one of `LAMBDA_AXES` or its settings do not all vary the
    same axes."""
    axes = list(results[0].setting.axes)
    if any(list(r.setting.axes) != axes for r in results):
        raise ValueError("the settings do not all have the same axes")
    missing = [a for a in LAMBDA_AXES if a not in axes]
    if missing:
        raise ValueError(
            f"the experiment has no axis {missing}; this view needs {list(LAMBDA_AXES)} (the "
            f"heat-map axes) and treats every other axis as a facet; its axes are {axes}"
        )
    out = {}
    for axis in axes:
        values = _unique([r.setting.axes[axis] for r in results])
        out[axis] = sorted(values) if all(map(_is_number, values)) else values
    return out


def facet_axes(results: Sequence[SettingResult]) -> list[str]:
    """The axes that are not the heat-map axes: one heat-map per combination of their values."""
    return [a for a in axis_values(results) if a not in LAMBDA_AXES]


def axis_name(axis: str) -> str:
    """The short name of an axis in prose and titles."""
    return _SHORT_NAMES.get(axis, axis.rsplit(".", 1)[-1])


def _format(value: Any) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def facet_label(facet: Mapping[str, Any]) -> str:
    """ "L=1, phi=tanh": the facet's axes and values."""
    return ", ".join(f"{axis_name(a)}={_format(v)}" for a, v in facet.items())


def axes_text(results: Sequence[SettingResult]) -> str:
    """The axes of the experiment in prose: the facets (one heat-map each) and the heat-map axes."""
    values = axis_values(results)

    def listed(axis: str) -> str:
        return f"{axis_name(axis)}: {', '.join(map(_format, values[axis]))}"

    facets = "; ".join(map(listed, facet_axes(results))) or "none"
    lambdas = "; ".join(map(listed, LAMBDA_AXES))
    return f"Heat-map axes: {lambdas}. Facet axes (one heat-map per combination): {facets}."


@dataclass(frozen=True)
class Choice:
    """The setting nearest a request, how each requested value was snapped, and the facet axes
    that were not requested (taken at their first value)."""

    result: SettingResult
    snapped: dict[str, Snapped]
    defaulted: tuple[str, ...] = ()


def _snap_facet(axis: str, requested: Any, values: Sequence[Any]) -> Snapped:
    """A numeric facet value is snapped to the nearest axis value, a name must be one of them."""
    if _is_number(requested) and all(map(_is_number, values)):
        return snap_to_axis(requested, values)
    if not any(same_value(requested, v) for v in values):
        raise ValueError(f"{axis_name(axis)} {requested!r} is not one of {values}")
    return Snapped(requested, requested, True)


def choose_setting(
    results: Sequence[SettingResult],
    facets: Mapping[str, Any],
    lambda_r: float,
    lambda_w: float,
) -> Choice:
    """The one setting at the axis values nearest `lambda_r` and `lambda_w` (log scale; 0 only
    if it is an axis value) and `facets`, a dict of facet axis -> value (numbers snapped to the
    nearest axis value, names exact). A facet axis left out is taken at its first value, and
    listed in `Choice.defaulted`. ValueError for a name that is not a facet axis or a value
    that is not on it; LookupError if the choice is not a single setting."""
    values = axis_values(results)
    axes = facet_axes(results)
    unknown = [a for a in facets if a not in axes]
    if unknown:
        raise ValueError(f"{unknown} not an axis to choose from; the facet axes are {axes}")
    snapped = {
        a: _snap_facet(a, facets[a], values[a])
        if a in facets
        else Snapped(values[a][0], values[a][0], True)
        for a in axes
    }
    snapped[LAMBDA_R_AXIS] = snap_to_axis(lambda_r, values[LAMBDA_R_AXIS], log=True)
    snapped[LAMBDA_W_AXIS] = snap_to_axis(lambda_w, values[LAMBDA_W_AXIS], log=True)
    matches = [
        r
        for r in results
        if all(same_value(r.setting.axes[a], s.value) for a, s in snapped.items())
    ]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} settings match {[s.value for s in snapped.values()]}")
    return Choice(matches[0], snapped, tuple(a for a in axes if a not in facets))


def facet_of(choice: Choice) -> dict[str, Any]:
    """The facet axes of the chosen setting and their values: the facet of its global figures."""
    return {a: s.value for a, s in choice.snapped.items() if a not in LAMBDA_AXES}


def snap_text(choice: Choice) -> str:
    """Which setting was selected, every requested value that was snapped to an axis value, and
    every facet axis that was not requested."""
    moved = [
        f"{axis_name(a)} {s.requested:g} snapped to {s.value:g}"
        for a, s in choice.snapped.items()
        if not s.exact
    ]
    head = f"Selected {setting_label(choice.result.setting)} ({choice.result.status})."
    text = head + (" Nearest axis values: " + "; ".join(moved) + "." if moved else "")
    if choice.defaulted:
        taken = ", ".join(
            f"{axis_name(a)}={_format(choice.snapped[a].value)}" for a in choice.defaulted
        )
        text += f" Not chosen, so the first value of the axis is used: {taken}."
    return text


# ---------------------------------------------------------------------------- global records
Cell = tuple[float, float, int]  # (lambda_r, lambda_w, 0-based layer)


@dataclass(frozen=True)
class ExpSelection:
    """MIR of every network of one facet (one value of each facet axis). `records` hold the mean
    over the members of each network (an ensemble; a single network is one member), `members`
    the (B,) values behind each mean and `sem` its standard error, std / sqrt(B), NaN for
    B = 1. `lambda_*_values` are all the axis values, so a setting without a record is a blank
    cell; `provisional` lists the (lambda_r, lambda_w) of the records read from a checkpoint of
    a run still going."""

    facet: dict[str, Any]
    records: list[MirRecord]
    members: dict[Cell, np.ndarray]
    sem: dict[Cell, float]
    n_members: int
    lambda_r_values: list[float]
    lambda_w_values: list[float]
    n_layers: int
    provisional: list[tuple[float, float]]
    n_settings: int  # settings of this facet, with or without a record
    # (lambda_r, lambda_w, members trained, members wanted) of settings whose experiment was
    # extended and whose new members are not trained yet: blank, and not counted as "not run"
    pending: list[tuple[float, float, int, int]]
    # (lambda_r, lambda_w, why) of settings that cannot be shown as results of this experiment: a
    # final.pt from another config (stale) or an unreadable checkpoint or dataset (noted)
    unusable: list[tuple[float, float, str]]


def _last_member_mir(result: SettingResult, kind: str) -> np.ndarray | None:
    """(B, layers) MIR of every member from the last monitor call (B = 1 for a single network),
    None for a setting that has none yet (not started, or a checkpoint before its first call).
    A finished setting without any raises."""
    key = MIR_KINDS[kind]
    history = result.members if result.members is not None else result.history
    if history is None or not history.get(key):
        if result.status == "done":
            raise ValueError(
                f"{setting_label(result.setting)}: no monitor entries {key!r}; "
                "was the exp run with monitor_int > 0?"
            )
        return None
    last = np.asarray(history[key][-1], dtype=float)
    want = 2 if result.members is not None else 1
    if last.ndim != want:
        raise ValueError(
            f"{setting_label(result.setting)}: the last {key!r} has shape {last.shape}, expected "
            f"{'(members, layers)' if want == 2 else '(layers,)'}"
        )
    return last if want == 2 else last[None, :]


def _settings_of_facet(
    results: Sequence[SettingResult], facet: Mapping[str, Any]
) -> list[SettingResult]:
    """The settings of `facet`, which must name every facet axis. ValueError otherwise, or if
    no setting has these values."""
    axes = facet_axes(results)
    unknown = [a for a in facet if a not in axes]
    if unknown:
        raise ValueError(f"{unknown} not an axis of the facets {axes}")
    if len(facet) != len(axes):
        raise ValueError(f"the facet must give a value for every one of {axes}, got {dict(facet)}")
    chosen = [r for r in results if all(same_value(r.setting.axes[a], v) for a, v in facet.items())]
    if not chosen:
        raise ValueError(f"no setting has {facet_label(facet)}; axes {axis_values(results)}")
    return chosen


def _standard_error(values: np.ndarray) -> float:
    """std (ddof 1) / sqrt(B) of the member values; NaN for one member, whose spread is unknown
    (0 would draw as certain)."""
    return float("nan") if len(values) < 2 else float(values.std(ddof=1) / math.sqrt(len(values)))


def _setting_cells(
    result: SettingResult, last: np.ndarray
) -> tuple[list[MirRecord], dict[Cell, np.ndarray], dict[Cell, float]]:
    """Per layer of one setting whose last MIR of its members is `last` ((B, layers)): the record
    (mean over the members), the (B,) values behind it and its standard error."""
    lr, lw = result.setting.axes[LAMBDA_R_AXIS], result.setting.axes[LAMBDA_W_AXIS]
    cells = [(lr, lw, layer) for layer in range(last.shape[1])]
    records = [MirRecord(*cell, float(last[:, cell[2]].mean())) for cell in cells]
    members = {cell: last[:, cell[2]] for cell in cells}
    return records, members, {cell: _standard_error(members[cell]) for cell in cells}


def exp_selection(
    results: Sequence[SettingResult], facet: Mapping[str, Any], kind: str
) -> ExpSelection:
    """The MIR records of the settings of `facet`, a dict giving every facet axis a value.

    `kind` is "raw" or "corrected" (shuffle-bias-corrected). A finished setting gives its final
    MIR, a partial one the last monitor call of its checkpoint (listed in `provisional`); a
    setting with no MIR yet, or whose ensemble extension is pending (listed in `pending`),
    gives no record. The record of an ensemble is the mean over its members. ValueError if no
    setting has these values, or if the histories of the facet's settings disagree in their
    number of layers (or differ from `net.L` when that is a facet axis) or of members."""
    _check_kind(kind)
    values = axis_values(results)
    chosen = _settings_of_facet(results, facet)
    records, members, sem, provisional, unusable, pending = [], {}, {}, [], [], []
    depths, sizes = set(), set()
    for r in chosen:
        lr, lw = r.setting.axes[LAMBDA_R_AXIS], r.setting.axes[LAMBDA_W_AXIS]
        if r.extension:
            pending.append((lr, lw, *r.extension))
            continue
        if r.status == "stale" or r.note:
            unusable.append((lr, lw, r.note or r.status))
        last = _last_member_mir(r, kind)
        if last is None:
            continue
        sizes.add(last.shape[0])
        depths.add(last.shape[1])
        new_records, new_members, new_sem = _setting_cells(r, last)
        records += new_records
        members.update(new_members)
        sem.update(new_sem)
        if r.provisional:
            provisional.append((lr, lw))
    expected = {int(facet[DEPTH_AXIS])} if DEPTH_AXIS in facet else depths
    if depths and (depths != expected or len(depths) > 1):
        raise ValueError(
            f"{facet_label(facet)}: histories have {sorted(depths)} layers, expected "
            f"{sorted(expected)}; the settings of a facet must agree"
        )
    if len(sizes) > 1:
        raise ValueError(
            f"{facet_label(facet)}: the settings have {sorted(sizes)} members; they must agree"
        )
    return ExpSelection(
        dict(facet),
        records,
        members,
        sem,
        sizes.pop() if sizes else 1,
        values[LAMBDA_R_AXIS],
        values[LAMBDA_W_AXIS],
        depths.pop() if depths else 1,
        provisional,
        len(chosen),
        pending,
        unusable,
    )


# ---------------------------------------------------------------------------- tuning
def layer_rates(net: MLP, x: Tensor, layer: int) -> Tensor:
    """(P, N) firing rates phi(H) of hidden layer `layer` (0-based): the rates the MIR is
    computed on. ValueError for a layer the net does not have."""
    if not 0 <= layer < net.L:
        raise ValueError(f"layer {layer} is outside the net's {net.L} hidden layer(s)")
    with torch.no_grad():
        return net.phi(net(x)[0][:, layer])


def factor_matrix(factors: Mapping[str, Tensor]) -> tuple[list[str], Tensor]:
    """Names and the (P, K) matrix of the latents. `tuning_curves` bins all latents alike, so
    all must be integer (categorical) or all floating; a mix is an error."""
    kinds = {f.is_floating_point() for f in factors.values()}
    if len(kinds) != 1:
        raise ValueError(
            f"factors {list(factors)} mix integer and floating latents; tuning curves need one kind"
        )
    return list(factors), torch.stack(list(factors.values()), dim=1)


def neuron_information(
    rates: Tensor,
    factors: dict[str, Tensor],
    groups: dict[str, list[str]] | None,
    n_bins: int,
    kind: str,
    n_shuffles: int,
    seed: int,
) -> tuple[np.ndarray, FactorInformation]:
    """(N,) MIR of each neuron of one layer, whose mean is the layer's MIR, and the
    `FactorInformation` it is computed from: `member_mi` is raw, or with the shuffle bias
    correction, with the monitor's bins, shuffles and seed; `raw_mi` and `null_mi` show what the
    correction started from and subtracted. `rates` and `factors` must be CPU tensors
    (`tuning_view` moves them there)."""
    _check_kind(kind)
    bias = "shuffle" if kind == "corrected" else "none"
    info = neuron_factor_information(rates, factors, groups, n_bins, bias, n_shuffles, seed)
    r, _ = preference(info.group_mi)
    return neuron_mir(r, len(info.group_names)).numpy(), info


def neuron_mir_values(
    rates: Tensor,
    factors: dict[str, Tensor],
    groups: dict[str, list[str]] | None,
    n_bins: int,
    kind: str,
    n_shuffles: int,
    seed: int,
) -> np.ndarray:
    """(N,) MIR of each neuron of one layer: the first output of `neuron_information`."""
    return neuron_information(rates, factors, groups, n_bins, kind, n_shuffles, seed)[0]


class TuningView(NamedTuple):
    """Everything is on the host: CPU tensors in `curves` and `member_mi`, a numpy array in
    `neuron_mir`."""

    curves: TuningCurves
    neuron_mir: np.ndarray  # (N,)
    member_mi: Tensor  # (N, n_members) the informations I_if (nats) the MIR is computed from
    raw_mi: Tensor  # (N, n_members) their plain plug-in estimate (equal to member_mi for "raw")
    null_mi: Tensor | None  # (N, n_members) shuffled-null mean; None for the "raw" kind
    latent_names: list[str]


def tuning_view(
    net: MLP, dataset: Dataset, layer: int, n_bins: int, kind: str, n_shuffles: int, seed: int
) -> TuningView:
    """Tuning curves of every neuron of `layer` to each latent, with each neuron's MIR and the
    informations it comes from."""
    if dataset.factors is None:
        raise ValueError("the dataset has no factors, so no latents to tune to")
    # The net runs wherever it lives; everything after is host analysis (and `.numpy()` needs
    # host tensors), so the rates and latents cross to the CPU once, here.
    rates = layer_rates(net, dataset.x, layer).cpu()
    factors = {name: f.cpu() for name, f in dataset.factors.items()}
    names, matrix = factor_matrix(factors)
    mir, info = neuron_information(rates, factors, dataset.groups, n_bins, kind, n_shuffles, seed)
    return TuningView(
        tuning_curves(rates, matrix, n_bins), mir, info.member_mi, info.raw_mi, info.null_mi, names
    )


# ---------------------------------------------------------------------------- I/O
class SettingData(NamedTuple):
    net: MLP
    dataset: Dataset
    cfg: Config  # on the CPU
    epoch: int  # epochs completed by the weights read (n_epochs for a done setting)


def load_exp_results(root: Path | str, member: int) -> list[SettingResult]:
    """Every setting of the experiment at `root`, each ensemble shown as its member `member`
    (`SettingResult.members` holds the whole ensemble's history). Read-only; the experiment must
    have the axes of `LAMBDA_AXES`."""
    return load_results(root, member=member, required_axes=LAMBDA_AXES)


def load_setting_data(root: Path, result: SettingResult) -> SettingData:
    """The net and dataset of a setting that has data: a done one from final.pt, a partial one
    from its latest checkpoint. Of an ensemble, the member `result.member` that `result` shows
    (ValueError if it has none: no reader looks at one network without being told which).
    ValueError for one without data (see `result.status`). The dataset file exists whenever
    `result` has data, so nothing is generated."""
    if result.history is None:
        raise ValueError(f"{setting_label(result.setting)} has no data ({result.status})")
    root = Path(root)
    cfg = setting_config(load_exp(root), result.setting).model_copy(update={"device": "cpu"})
    directory = setting_dir(root, result.setting)
    cpu, dtype = torch.device("cpu"), resolve_dtype(cfg.dtype)
    net, history, epoch = load_weights(directory, cfg, cpu, dtype, result.status == "done")
    net, _ = select_member(net, history, result.member)
    return SettingData(net, get_dataset(directory, cfg), cfg, epoch)


# ---------------------------------------------------------------------------- items
_PROVISIONAL = "provisional (still running, shown from the latest checkpoint)"


def tuning_items(
    root: Path,
    choice: Choice,
    layer: int,
    n_neurons: int,
    order: str,
    seed: int,
    kind: str,
) -> list[Item]:
    """Prose and the tuning figure of `n_neurons` neurons of hidden layer `layer` (0-based) of
    the chosen setting (of an ensemble, the member its result was loaded for), picked by `order`
    ("random", "mir_ascending", "mir_descending"; `seed` is for random). A setting with no data
    gives just a message; ValueError for one whose ensemble extension is pending."""
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    _check_kind(kind)
    result = choice.result
    label = f"{result.setting.task} {setting_label(result.setting)}"
    if result.extension:
        trained, wanted = result.extension
        raise ValueError(
            f"{label}: extension pending, {trained} of {wanted} members trained; tuning needs "
            "the complete ensemble, so choose another setting or wait for the extension"
        )
    if result.history is None:
        return [f"**{label}: {result.status}**: no data, so no tuning curves."]
    data = load_setting_data(root, result)
    if result.members is not None:
        label += f", member {result.member}"
    tc = data.cfg.train
    view = tuning_view(
        data.net, data.dataset, layer, tc.monitor_bins, kind, tc.monitor_shuffles, tc.seed
    )
    chosen = select_neurons(view.neuron_mir, n_neurons, order, seed)
    title = f"{label}, layer {layer + 1}: tuning of {len(chosen)} neurons ({order}, {kind} MIR)"
    note = ""
    if result.provisional:
        # the checkpoint read here may be newer than the one `result` was loaded from
        progress = f"epoch {data.epoch} of {tc.n_epochs}"
        note = f" This is provisional: the net is the latest checkpoint ({progress})."
        title += f" - provisional, {progress}"
    text = (
        f"**{label}**, layer {layer + 1}: mean firing rate (phi) of {len(chosen)} neurons "
        f"chosen {order}, against each latent (other latents averaged out). Layer mean "
        f"{kind} MIR {view.neuron_mir.mean():.3f}.{note}"
    )
    fig = fig_tuning(view.curves, chosen, view.neuron_mir, view.latent_names)
    fig.suptitle(title)
    return [text, fig]


def _cells(pairs: Sequence[tuple[float, float]]) -> str:
    return ", ".join(f"(lambda_r={lr:g}, lambda_w={lw:g})" for lr, lw in pairs)


def _global_title(kind: str, sel: ExpSelection, members_shown: str) -> str:
    """`members_shown` says what an ensemble's marks are, e.g. "cell = mean of 8 members"."""
    title = f"{kind} MIR of every network, {facet_label(sel.facet)}"
    if sel.n_members > 1:
        title += f" ({members_shown.format(B=sel.n_members)})"
    if not sel.provisional:
        return title
    n = len(sel.provisional)
    shown = _cells(sel.provisional) if n <= 2 else f"{n} from checkpoints"
    return f"{title} - provisional: {shown}"


def _global_text(kind: str, sel: ExpSelection) -> str:
    n_cells = len({(r.lambda_r, r.lambda_w) for r in sel.records})
    n_not_run = sel.n_settings - n_cells - len(sel.unusable) - len(sel.pending)
    text = (
        f"{facet_label(sel.facet)}: {kind} layer-average MIR of {n_cells} of {sel.n_settings} "
        f"networks; {n_not_run} have none yet (blank in the matrix)."
    )
    if sel.n_members > 1:
        text += (
            f" Each network is an ensemble of {sel.n_members} members: a cell is the mean over "
            "its members, with the standard error of that mean (std / sqrt(B)) beneath it."
        )
    if sel.provisional:
        text += f" {len(sel.provisional)} shown are {_PROVISIONAL}: {_cells(sel.provisional)}."
    if sel.pending:
        listed = "; ".join(
            f"(lambda_r={lr:g}, lambda_w={lw:g}): extension pending: {done} of {wanted} members"
            for lr, lw, done, wanted in sel.pending
        )
        text += f" {len(sel.pending)} network(s) are blank, not yet complete: {listed}."
    if sel.unusable:
        listed = "; ".join(
            f"(lambda_r={lr:g}, lambda_w={lw:g}): {why}" for lr, lw, why in sel.unusable
        )
        text += (
            f" {len(sel.unusable)} network(s) are blank because their files are stale or "
            f"unreadable, not because they have not run: {listed}."
        )
    return text


def _cell_matrix(sel: ExpSelection, values: Mapping[Cell, float]) -> np.ndarray:
    """(layers, n_r, n_w) of a per-(cell, layer) value, NaN where there is no record."""
    records = [MirRecord(lr, lw, layer, v) for (lr, lw, layer), v in values.items()]
    return mir_matrix(records, sel.lambda_r_values, sel.lambda_w_values, sel.n_layers)


def matrix_items(
    results: Sequence[SettingResult], facet: Mapping[str, Any], kind: str
) -> list[Item]:
    """Prose and one heat-map per hidden layer of the settings of `facet`, lambda_r against
    lambda_w, shared colour scale. An ensemble's cell is the mean over its members with the
    standard error written beneath."""
    sel = exp_selection(results, facet, kind)
    if not sel.records:
        return [f"{facet_label(facet)}: no MIR in any network yet, so no matrix."]
    matrix = mir_matrix(sel.records, sel.lambda_r_values, sel.lambda_w_values, sel.n_layers)
    spread = _cell_matrix(sel, sel.sem) if sel.n_members > 1 else None
    fig = fig_mir_matrix(
        sel.lambda_r_values, sel.lambda_w_values, matrix, allow_zero=True, spread_by_layer=spread
    )
    fig.suptitle(_global_title(kind, sel, "cell = mean of {B} members"))
    return [_global_text(kind, sel), fig]


def ratio_items(
    results: Sequence[SettingResult], facet: Mapping[str, Any], kind: str
) -> list[Item]:
    """Prose and the scatter of MIR against lambda_r / lambda_w for the settings of `facet`: one
    dot per member of every network, and the mean of its members for an ensemble. A network
    with lambda_r = 0 has no finite ratio, so it is left out (the prose counts them)."""
    sel = exp_selection(results, facet, kind)
    if not sel.records:
        return [f"{facet_label(facet)}: no MIR in any network yet, so no scatter."]
    cells = {(r.lambda_r, r.lambda_w) for r in sel.records}
    n_zero = sum(lr == 0 for lr, _ in cells)
    text = _global_text(kind, sel)
    if sel.n_members > 1:
        text += " Dots are single members; each diamond is the mean over a network's members."
    if n_zero:
        text += (
            f" {n_zero} of {len(cells)} networks have lambda_r = 0, so no finite ratio and no "
            "dot in the scatter."
        )
    shown = [r for r in sel.records if r.lambda_r > 0]
    if not shown:
        return [text + " Every network shown has lambda_r = 0, so there is no scatter."]
    dots = [
        MirRecord(r.lambda_r, r.lambda_w, r.layer, float(v))
        for r in shown
        for v in sel.members[(r.lambda_r, r.lambda_w, r.layer)]
    ]
    fig = fig_mir_vs_ratio(dots, means=shown if sel.n_members > 1 else ())
    fig.suptitle(_global_title(kind, sel, "dots = {B} members, diamonds = their means"))
    return [text, fig]


def member_items(result: SettingResult, kind: str) -> list[Item]:
    """The sentence that heads the single-setting section of an ensemble: which member the loss,
    examples and MIR history are of (the member `result` was loaded for), and the spread over
    all members of its final MIR per layer. Nothing for a single network, or a setting with no
    data."""
    if result.members is None or result.history is None:
        return []
    member = result.member
    last = _last_member_mir(result, kind)
    label = f"{result.setting.task} {setting_label(result.setting)}"
    if last is None:
        text = (
            f"**{label}** is an ensemble; the loss, example outputs and MIR history below are "
            f"of **member {member}**. No MIR has been measured yet."
        )
        return [text]
    n = last.shape[0]
    text = (
        f"**{label}** is an ensemble of {n} networks; the loss, example outputs and MIR history "
        f"below are of **member {member} of {n}**."
    )
    layers = "; ".join(
        f"layer {i + 1}: mean {col.mean():.3f}, sem {spread_label(_standard_error(col))}, "
        f"min {col.min():.3f}, max {col.max():.3f}"
        for i, col in enumerate(last.T)
    )
    return [text + f" Over all {n} members the last {kind} MIR is, {layers}."]
