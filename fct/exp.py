"""The experiment: one place that defines the settings of a batch of runs and runs any one of them.

An `ExpConfig` (stored as ROOT/exp.json) fixes everything that is shared by the settings
(sizes, optimiser, monitor, seeds, per-task data parameters) and, in `axes`, the hyperparameters
that vary: each axis is a dotted `Config` path (`net.L`, `train.rate_lambda`, ...) with an explicit
list of values. `expand` lists the Cartesian product in a stable order, so a SLURM array index
and a local check name the same setting. Each setting is a normal fct cache directory that
`run_setting` fills by the same path as `python -m fct train`: config.json, dataset, training
with the monitor `monitor_kind` picks (the MIR by default).
`run_setting(..., stage="solve")` instead solves the mean-field saddle point of the same
setting into its `meanfield/` directory, with the experiment's `meanfield` section (problem fields
plus the `solver` group; it never enters a training hash, so the same exp.json defines both
stages and an exp.json without it keeps its training hashes and directory names). An ensemble
setting (net.B > 1) is solved once for the theory alone, without a network
(`fct.meanfield.run_theory_meanfield`), and every member is compared with that one solve.

An exp.json without `axes` is the 36-setting modularity experiment (task x layers x phi x
rate_lambda), kept with its original directory names ROOT/<task>/L{L}_{phi}_r{rate}/. An experiment
with `axes` uses ROOT/<task>/s{index:04d}_<label>/ and records the axis values in
setting.json beside config.json.

This module is the I/O edge of the experiment: `expand`, `setting_config` and the config models are
pure; `run_setting`, `setting_status`, `find_setting_dir` and the exp.json functions touch disk.
"""

import hashlib
import itertools
import json
import math
import numbers
import os
import re
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self

import numpy as np
import torch
from pydantic import Field, ValidationError, model_validator

from fct.cache import (
    CachePaths,
    StaleCacheError,
    cache_paths,
    latest_checkpoint,
    read_config_hash,
    read_field,
    read_payload,
)
from fct.config import (
    EXACT_LINEAR_FIELDS,
    SGLD_STEP_VERSION,
    UNHASHED_TRAIN_FIELDS,
    Config,
    DataConfig,
    InitLaw,
    MeanFieldConfig,
    MonitorKind,
    NetConfig,
    NonNegFloat,
    NonNegInt,
    Optimizer,
    OrthonormalScale,
    Phi,
    PosFloat,
    PosInt,
    Readout,
    SolverConfig,
    StrictModel,
    Teacher,
    TrainConfig,
    load_config,
    refuse_online,
    reject_latent_range,
    require_orthonormal_for_scale,
    resolve_device,
    resolve_dtype,
    save_config,
)
from fct.data import Dataset, get_dataset, make_dataset, task_dims
from fct.meanfield import (
    MalformedHistoryError,
    NoSaddleError,
    UnauditedCacheWarning,
    UnhealthyCacheError,
    audit_history,
    current_no_saddle,
    history_from_lists,
    meanfield_hash,
    no_saddle_path,
    no_saddle_state,
    no_saddle_summary,
    record_matches,
    require_exact_linear,
    run_meanfield,
    run_theory_meanfield,
    theory_hash,
)
from fct.monitor import make_monitor
from fct.no_saddle import NO_SADDLE_OUTCOME
from fct.schema import LatentBound, exclude_at_default, per_latent_bounds
from fct.spatial import SpatialConfig
from fct.spec_ignore import ignore_conflict, tracks_only_the_spec, write_spec_ignore
from fct.spectrum import latent_basis
from fct.train import (
    extend_trained,
    load_trained,
    remove_staging,
    remove_stale_checkpoints,
    train_from_config,
    train_hash,
    trained_member_count,
    with_ensemble_size,
)

EXP_FILE = "exp.json"
# The file and keys that older code wrote for the same things. Only `load_exp` (to tell the user
# to migrate) and `fct.exp_migrate` read them.
LEGACY_EXP_FILE = "sweep.json"
SETTING_FILE = "setting.json"
TASK_AXIS = "data.task"
# The ensemble size: `extend_experiment` grows the shared field B and refuses it as an axis.
B_AXIS = "net.B"
SPATIAL_PREFIX = "spatial."
# One axis key may name several Config fields joined by this, `"net.N+train.lr"`: its values are
# lists, one entry per field, applied together, so fields that must move together are one axis.
AXIS_LINK = "+"
# Length of the hash that stands for a dict-, list- or long-valued axis value in a directory name.
LABEL_HASH_LENGTH = 6
# A value whose text is longer than this is shown as a hash in a directory name.
MAX_LABEL_VALUE = 24
# Setting directories are ROOT/<task>/<name>: `expand` builds `relpath` that way, and the lookups
# below find them with this glob.
SETTING_DIRS_GLOB = "*/*"
# Index prefix of an indexed setting directory name; zero-padded so names sort in index order, which
# holds up to 10**INDEX_WIDTH settings (`expand` refuses more).
INDEX_WIDTH = 4
# A float typed in a notebook finds the one that went through a JSON round trip.
LOOKUP_REL_TOL = 1e-9
# The modularity axes, used when exp.json has no `axes`. Axis order is the order of `expand`
# (task slowest, rate_lambda fastest): changing it or a value list would move existing indices.
EXP_TASKS = ("linear_teacher", "object_action", "what_where")
# Every task an experiment can train: the modularity tasks and the toy task, which is in no
# built-in axis (so the modularity experiment and its indices are unchanged).
DATA_TASKS = (*EXP_TASKS, "toy")
LAYERS = (1, 3, 5)
PHIS = ("tanh", "relu")
RATE_LAMBDAS = (0.0, 1e-3)
MODULARITY_EXP_AXES: dict[str, list] = {
    TASK_AXIS: list(EXP_TASKS),
    "net.L": list(LAYERS),
    "net.phi": list(PHIS),
    "train.rate_lambda": list(RATE_LAMBDAS),
}
MODULARITY_AXES = ("net.L", "net.phi", "train.rate_lambda")
# Config fields the experiment sets from its own fields; the experiment field to change instead.
EXP_OWNED_AXES = {
    "data.P": "P",
    "data.D_in": "the task parameters",
    "data.seed": "seeds.data",
    "net.seed": "seeds.net",
    "train.seed": "seeds.train",
    "train.log_int": "log_int",
    "train.save_int": "save_int",
    "train.monitor_int": "monitor_int",
    "train.monitor_bins": "monitor_bins",
    "train.monitor_shuffles": "monitor_shuffles",
    "train.monitor_kind": "monitor_kind",
    "train.sample_start": "sample_start",
    "train.sample_int": "sample_int",
    "train.member_noise": "member_noise",
    "train.max_sample_bytes": "max_sample_bytes",
}

# "no-saddle" (solve stage): the solve recorded that it reached no saddle point from the prior by
# its damping back-off (`fct.meanfield.NoSaddleError`), a result that `run_setting` does not redo.
Status = Literal["done", "partial", "missing", "stale", "unhealthy", "malformed", "no-saddle"]
Stage = Literal["train", "solve"]
STAGES: tuple[Stage, ...] = ("train", "solve")


class ExpError(ValueError):
    """An experiment-level failure the user can fix: a bad index or a changed experiment config."""


class UnmigratedExpError(ExpError):
    """ROOT holds the legacy experiment file but no exp.json: `fct exp migrate ROOT` converts it."""


@dataclass(frozen=True)
class Setting:
    """One point of the experiment: its position, the value of every axis, and its directory.

    `axes` maps each axis to this setting's value, in the experiment's axis order. `task` is the
    data task the setting trains on: the `data.task` axis if there is one, else the experiment's
    base task. `relpath` is the setting's directory relative to the experiment ROOT.
    """

    index: int
    axes: dict[str, Any]
    task: str
    relpath: Path

    # Axis values may be unhashable (lists); the index identifies a point of one experiment.
    def __hash__(self) -> int:
        return hash((self.index, self.relpath))


# ---------------------------------------------------------------------------- config
class LinearTeacherParams(StrictModel):
    # m: dimension of both x and y. Required unless the experiment sets `large_data`, which
    # derives it per setting (`ExpConfig._sizes_are_set_or_derived` checks which of the two).
    n_features: PosInt | None = None
    n_latents: PosInt
    latent_min: LatentBound  # a float, or one float per latent
    latent_max: LatentBound
    teacher: Teacher = "gaussian"
    orthonormal_scale: OrthonormalScale = "unit"
    center: bool = False

    @model_validator(mode="before")
    @classmethod
    def _latent_range_was_replaced(cls, data: Any) -> Any:
        reject_latent_range(data)
        return data

    @model_validator(mode="after")
    def _latent_interval_is_nonempty(self) -> Self:
        per_latent_bounds(self.latent_min, self.latent_max, self.n_latents)
        return self

    @model_validator(mode="after")
    def _scale_needs_an_orthonormal_teacher(self) -> Self:
        require_orthonormal_for_scale(self.teacher, self.orthonormal_scale)
        return self


class ObjectActionParams(StrictModel):
    grid_size: PosInt
    max_objects: NonNegInt


class WhatWhereParams(StrictModel):
    n_motifs: PosInt


class ToyParams(StrictModel):
    """The toy task's sectors (`fct.tasks.toy`): data.toy_sector_dims, data.toy_sector_radii and
    data.toy_D_out under shorter names. The defaults are DataConfig's, so an experiment that
    never trains the toy task needs no `toy` block (exp.json leaves it out at the defaults)."""

    sector_dims: list[PosInt] = Field(
        default_factory=lambda: list(DataConfig().toy_sector_dims), min_length=1
    )
    sector_radii: list[PosFloat] = Field(
        default_factory=lambda: list(DataConfig().toy_sector_radii)
    )
    D_out: PosInt | None = DataConfig().toy_D_out


class LargeData(StrictModel):
    """The large-data limit: P, N, D -> infinity at fixed `nu` = P / N and `alpha` = P / D.
    Each setting derives its sizes from its own N (`large_data_sizes`)."""

    nu: PosFloat
    alpha: PosFloat


def large_data_sizes(large_data: LargeData, N: int) -> tuple[int, int]:
    """`(P, D)` of a net of N hidden units: P = round(nu N), D = round(P / alpha), each the
    nearest integer, ties to even (Python `round`: 2.5 -> 2, 3.5 -> 4). The realised ratios
    differ from nu and alpha by the rounding and are recorded in setting.json. ValueError if
    either rounds to 0."""
    P = round(large_data.nu * N)
    D = round(P / large_data.alpha)
    if P < 1 or D < 1:
        raise ValueError(
            f"large_data nu={large_data.nu:g}, alpha={large_data.alpha:g} give P={P}, D={D} at "
            f"N={N}; both must be at least 1"
        )
    return P, D


class Seeds(StrictModel):
    data: int = 0
    net: int = 0
    train: int = 0


class ExpConfig(StrictModel):
    """Shared settings of the runs, and the axes they vary over; see `preset`.

    `description` is free text saying what the experiment is. It is documentation only: it never
    enters a hash or a directory name, `same_experiment` ignores it, and exp.json omits it when
    it is None. exp.json also omits the other fields of `EXP_JSON_OMITTED_AT_DEFAULT` (`B`,
    `init`, ...) at their defaults, so an absent one means the default.

    The same data, net and training seeds are used for every setting, so settings differ only
    in the axes. Everything else is the base `Config` a setting starts from (the shared
    network and loss fields `L`, `g`, `phi`, `B`, `weight_lambda`, ... are the library defaults
    unless set). `axes` maps a dotted `Config` path to the list
    of values that axis takes; None means the modularity axes. Any Config field may be an axis
    and then wins over the experiment's shared field (`net.N` over `N`, `train.lr` over `lr`), except
    the fields the experiment owns (`EXP_OWNED_AXES`: sizes of the data, seeds, log/save/monitor
    and sample schedules), which are rejected. Task parameters and the whole experiment are validated at load time
    by building every setting's `Config`, so a bad axis name, value or combination fails when
    exp.json is read, naming the axis.

    `meanfield` is the mean-field problem and its solver (`MeanFieldConfig`, library defaults;
    the rate tilt follows `train.rate_lambda` unless set). It is read by the solve stage only:
    changing it never makes a trained setting stale.

    `spatial` is the spatial weight prior (`fct.spatial.SpatialConfig`) shared by every setting;
    a `spatial.<path>` axis varies one of its fields and needs the section to be set. The solve
    stage solves a spatial setting of a linear network (net.phi = "id") with its spatial kernels
    (`fct.meanfield.run_meanfield`, or `run_theory_meanfield` for an ensemble); a nonlinear one
    is refused, as without the section.
    """

    description: str | None = None
    N: PosInt
    # The number of examples. Required unless `large_data` is set, when it is derived from each
    # setting's N and an explicit value is accepted only where it agrees.
    P: PosInt | None = None
    n_epochs: NonNegInt
    lr: PosFloat
    log_int: PosInt
    save_int: PosInt
    # Steps between monitor calls; 0 runs no monitor, for an experiment whose results are read
    # from the weights alone (the toy measures: the MIR needs two factor groups, which a
    # one-sector toy spectrum does not have).
    monitor_int: NonNegInt
    monitor_bins: Annotated[int, Field(ge=2)]  # MIR monitor only
    monitor_shuffles: PosInt  # MIR monitor only
    # The monitor every setting runs (`TrainConfig.monitor_kind`): "mir", or "spectrum", which
    # needs the linear_teacher task with latents `fct.spectrum.latent_basis` accepts (z0..z{K-1}
    # on [0, a]); checked at load by `_validate_spectrum_frames`.
    monitor_kind: MonitorKind = TrainConfig().monitor_kind
    linear_teacher: LinearTeacherParams
    object_action: ObjectActionParams
    what_where: WhatWhereParams
    toy: ToyParams = ToyParams()
    seeds: Seeds = Seeds()
    dtype: Literal["float32", "float64"] = "float32"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    # The base task, used unless `data.task` is an axis.
    task: Literal["linear_teacher", "object_action", "what_where", "toy"] = "linear_teacher"
    # Shared network and loss fields, the library defaults unless set; any of them may be an axis.
    L: PosInt = NetConfig().L
    g: PosFloat = NetConfig().g
    B: PosInt = NetConfig().B
    # The B before the first `exp extend`, written by `extend_experiment` when it first grows B
    # and never changed after: the size a setting was designed with, at which its accuracy
    # budget is computed (`fct.linear_ring.budget_se`). None (omitted from exp.json) until the
    # experiment is extended, when B is still the base. At most B: equal once an extension is
    # backed out by setting B back by hand in exp.json, which leaves base_B as it was. Not an
    # axis, and not given to `exp init`.
    base_B: PosInt | None = None
    # The initial law (`NetConfig.init`); "prior" is required by the whitened parametrisation,
    # and a shared field (`--set init=prior`) because a `spatial.parametrisation` axis value is
    # validated against the experiment's base, which must already start from the prior.
    init: InitLaw = NetConfig().init
    # The readout scale (`NetConfig.readout`), a shared field like `init`.
    readout: Readout = NetConfig().readout
    # The network's biases (`NetConfig.bias`), a shared field like `init`; any axis may vary it.
    bias: bool = NetConfig().bias
    phi: Phi = NetConfig().phi
    weight_lambda: NonNegFloat = TrainConfig().weight_lambda
    rate_lambda: NonNegFloat = TrainConfig().rate_lambda
    # The bias prior's variance (`TrainConfig.bias_var`); a net without biases refuses it off
    # its default.
    bias_var: PosFloat = TrainConfig().bias_var
    # Online learning (`TrainConfig.batch_size`): None trains full-batch on the P samples; an
    # int draws a fresh batch of that size every step, and P is then the evaluation set's size.
    batch_size: PosInt | None = TrainConfig().batch_size
    optimizer: Optimizer = TrainConfig().optimizer
    beta: PosFloat = TrainConfig().beta
    # The SGLD step rule the experiment's lr is written for (`fct.config.SGLD_STEP_VERSION`: 2,
    # step = N * lr). An exp.json that trains any setting with SGLD must carry it: one without
    # it was written when the step was lr, and reading it under the new rule would silently
    # take N times the step, so it is refused, pointing to `fct exp migrate-lr`
    # (`_an_sgld_experiment_states_its_step_rule`). `exp init` writes it for an SGLD
    # experiment (`mark_sgld_step_rule`); an Adam experiment neither needs nor reads it, and
    # exp.json omits it there, so Adam exp.json texts are unchanged. Not in any hash.
    sgld_step_version: int | None = None
    # Posterior samples along every setting's SGLD chains (`TrainConfig.sample_start`,
    # `sample_int`, `max_sample_bytes`): the burn-in, the mixing interval (0: no samples) and
    # the largest store a setting may write. Shared by every setting, not axes.
    sample_start: NonNegInt = TrainConfig().sample_start
    sample_int: NonNegInt = TrainConfig().sample_int
    max_sample_bytes: PosInt = TrainConfig().max_sample_bytes
    # SGLD noise on a stream per member in every setting (`TrainConfig.member_noise`); samples
    # need it.
    member_noise: bool = TrainConfig().member_noise
    # The spatial weight prior of every setting (`Config.spatial`); None trains under the iid
    # prior (the plain weight L2). Its fields may be axes (`spatial.hidden.kernel.length_scale`).
    spatial: SpatialConfig | None = None
    meanfield: MeanFieldConfig = MeanFieldConfig()
    # The large-data limit (`LargeData`): each setting's data.P and data.D_in follow from its own
    # net.N. Then `P` and `linear_teacher.n_features` are optional (omitted from exp.json), the
    # task is linear_teacher, and data.P, data.D_in and data.task are not axes.
    large_data: LargeData | None = None
    axes: dict[str, list[Any]] | None = None

    @model_validator(mode="before")
    @classmethod
    def _an_sgld_experiment_states_its_step_rule(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        version = data.get("sgld_step_version")
        if version is not None and version != SGLD_STEP_VERSION:
            raise ValueError(
                f"sgld_step_version is {version!r}; this code reads only {SGLD_STEP_VERSION} "
                "(the SGLD step is N * lr)"
            )
        if trains_sgld(data) and version is None:
            raise ValueError(
                "the experiment trains with SGLD but does not state sgld_step_version, so it "
                "was written when the SGLD step was lr; the step is now N * lr (lr is intensive). "
                "Run `python -m fct exp migrate-lr ROOT` once on its folder, which divides lr by "
                f"N, keeps every run's step and adds sgld_step_version = {SGLD_STEP_VERSION}; or, "
                "by hand, divide lr (and any train.lr axis values) by N and add "
                f'"sgld_step_version": {SGLD_STEP_VERSION}'
            )
        return data

    @model_validator(mode="after")
    def _sizes_are_set_or_derived(self) -> Self:
        if self.large_data is None:
            if self.P is None:
                raise ValueError("P is required unless large_data is set")
            if self.linear_teacher.n_features is None:
                raise ValueError("linear_teacher.n_features is required unless large_data is set")
        else:
            _validate_large_data(self, self.large_data)
        return self

    @model_validator(mode="after")
    def _task_parameters_are_consistent(self) -> Self:
        for task in DATA_TASKS:
            data_config(self, task)  # raises ValidationError naming the offending field
        return self

    @model_validator(mode="after")
    def _axes_are_valid(self) -> Self:
        if self.axes is not None:
            _validate_axes(self, self.axes)
        elif self.spatial is not None or self.batch_size is not None:
            # The built-in axes: every setting must still build a valid Config (the spatial
            # section ties weight_lambda to lambda_max; online learning needs a task with a
            # per-step sampler). Experiments without either have no such cross-field rule, so
            # they are not checked here.
            _validate_combinations(self)
        return self

    @model_validator(mode="after")
    def _the_modularity_experiment_is_monitored(self) -> Self:
        # Its results (fct.report, the modularity notebook) are the MIR history. Other
        # experiments' MIR readers refuse an unmonitored one when they run
        # (`fct.monitor.require_mir_monitor`), since only they know they read the MIR.
        if self.axes is None and self.monitor_int == 0:
            raise ValueError(
                "monitor_int = 0 runs no monitor, but the modularity experiment (axes = null) "
                "is read from its MIR history; set monitor_int >= 1"
            )
        return self

    @model_validator(mode="after")
    def _base_B_is_at_most_B(self) -> Self:
        if self.base_B is not None:
            if axis_values(self.axes or {}, B_AXIS) is not None:
                raise ValueError(
                    f"base_B is recorded only by extending B, which {B_AXIS} as an axis forbids"
                )
            # base_B == B is an extension backed out (B set back by hand): not extended now
            if self.base_B > self.B:
                raise ValueError(
                    f"base_B ({self.base_B}) is the B before an extension, so it cannot exceed "
                    f"B ({self.B})"
                )
        return self

    @model_validator(mode="after")
    def _spectrum_monitor_has_a_latent_frame(self) -> Self:
        _validate_spectrum_frames(self)
        return self


def _validate_large_data(exp: ExpConfig, large_data: LargeData) -> None:
    """Refuse what contradicts `large_data`, naming the field: no explicit axes, a task other
    than linear_teacher, an axis on a size it derives (or on the task), a non-integer net.N, an
    explicit P or n_features that disagrees with the derived value at any N the experiment runs."""
    if exp.axes is None:
        # The built-in axes vary data.task over all three tasks, which large_data refuses.
        raise ValueError(
            "large_data needs explicit axes (e.g. {'net.N': [...]}): axes = null stands for the "
            f"modularity axes, which vary {TASK_AXIS!r}"
        )
    _validate_large_data_axes(exp)
    for N in large_data_run_Ns(exp):
        P, D = large_data_sizes(large_data, N)
        if exp.P is not None and exp.P != P:
            raise ValueError(
                f"P = {exp.P} disagrees with large_data (nu={large_data.nu:g}), which gives "
                f"P = {P} at N = {N}; omit P"
            )
        if exp.linear_teacher.n_features not in (None, D):
            raise ValueError(
                f"linear_teacher.n_features = {exp.linear_teacher.n_features} disagrees with "
                f"large_data (alpha={large_data.alpha:g}), which gives D = {D} at N = {N}; "
                "omit n_features"
            )


def _validate_large_data_axes(exp: ExpConfig) -> None:
    """Refuse, naming the field, a task other than linear_teacher (the base task or a data.task
    axis), an axis on data.P or data.D_in (derived from net.N), and a non-integer net.N value.
    `exp.axes` is set."""
    axes = exp.axes
    assert axes is not None
    if exp.task != "linear_teacher" or axis_values(axes, TASK_AXIS) is not None:
        raise ValueError(
            f"large_data needs the linear_teacher task alone, but task is {exp.task!r}"
            + (f" and {TASK_AXIS!r} is an axis" if axis_values(axes, TASK_AXIS) is not None else "")
        )
    for owned in ("data.P", "data.D_in"):
        if axis_values(axes, owned) is not None:
            raise ValueError(f"axis {owned!r} is derived from net.N by large_data; do not vary it")
    # Online, data.P sizes an evaluation set the run never trains on, so nu = P / N and
    # alpha = P / D would not be the ratios the limit is about.
    if axis_values(axes, "train.batch_size") is not None:
        raise ValueError(
            "large_data describes training on P = nu N samples; the axis 'train.batch_size' "
            "(online learning) trains on fresh batches instead: drop it"
        )
    for N in axis_values(axes, "net.N") or []:
        if isinstance(N, bool) or not isinstance(N, int):
            # ValueError, not TypeError: pydantic reports only ValueError from a validator.
            raise ValueError(  # noqa: TRY004
                f"axis 'net.N' must hold integers under large_data, got {N!r}"
            )


def large_data_run_Ns(exp: ExpConfig) -> list[int]:
    """The N of every setting that runs: the net.N axis values, else the base N alone (the base
    N is not run when net.N is an axis)."""
    return axis_values(exp.axes or {}, "net.N") or [exp.N]


def trains_sgld(tree: Mapping[str, Any]) -> bool:
    """Whether an experiment, as a raw exp.json dict, trains any setting with SGLD: its
    `optimizer`, or a value of a `train.optimizer` axis."""
    axes = tree.get("axes") or {}
    return tree.get("optimizer", TrainConfig().optimizer) == "sgld" or "sgld" in axes.get(
        "train.optimizer", []
    )


def mark_sgld_step_rule(tree: dict[str, Any]) -> dict[str, Any]:
    """The raw experiment dict with `sgld_step_version` set to the current rule if it trains
    with SGLD and does not state one: for an experiment made by this code (`exp init`), whose
    lr is meant under the current rule. Never for a file read from disk (`load_exp` refuses one
    without the marker instead)."""
    if trains_sgld(tree) and tree.get("sgld_step_version") is None:
        return {**tree, "sgld_step_version": SGLD_STEP_VERSION}
    return tree


def _task_fields(exp: ExpConfig, task: str) -> dict:
    """The DataConfig fields set by the task's parameters (D_in only where the task has it)."""
    params = getattr(exp, task)
    if task == "linear_teacher":
        return {
            "D_in": _base_sizes(exp)[1],
            "n_latents": params.n_latents,
            "latent_min": params.latent_min,
            "latent_max": params.latent_max,
            "teacher": params.teacher,
            "orthonormal_scale": params.orthonormal_scale,
            "center": params.center,
        }
    if task == "toy":
        return {
            "toy_sector_dims": params.sector_dims,
            "toy_sector_radii": params.sector_radii,
            "toy_D_out": params.D_out,
        }
    return params.model_dump()


def _base_sizes(exp: ExpConfig) -> tuple[int, int]:
    """`(P, D)` the experiment's own fields give: `large_data` at the first N that runs, else the
    explicit P and n_features. A setting whose net.N is an axis value gets its own
    (`_config_from`)."""
    if exp.large_data is not None:
        return large_data_sizes(exp.large_data, large_data_run_Ns(exp)[0])
    assert exp.P is not None and exp.linear_teacher.n_features is not None  # validated at load
    return exp.P, exp.linear_teacher.n_features


def data_config(exp: ExpConfig, task: str) -> DataConfig:
    """DataConfig of `task` with `D_in` taken from `task_dims`, so the input size the task
    fixes (2*G*G, 81) is never repeated in the experiment."""
    fields = {
        "task": task,
        "P": _base_sizes(exp)[0],
        "seed": exp.seeds.data,
        **_task_fields(exp, task),
    }
    # Unvalidated copy: object_action and what_where reject the default D_in, which `task_dims`
    # ignores for them. The returned config is fully validated.
    d_in, _ = task_dims(DataConfig.model_construct(**fields))
    return DataConfig(**{**fields, "D_in": d_in})


def overridden_axis_fields(before: ExpConfig, after: ExpConfig) -> dict[str, str]:
    """Config field -> axis key, for every field whose base value differs between `before` and
    `after` and which `after`'s axes set. Such an override is dead: the axis wins in every
    setting, so the experiment would silently ignore it."""
    old = _base_config(before, before.task).model_dump()
    new = _base_config(after, after.task).model_dump()
    owners = {f: axis for axis in (after.axes or {}) for f in axis_fields(axis)}
    return {
        field: owners[field]
        for field in owners
        if field not in EXP_OWNED_AXES and _dump_at(old, field) != _dump_at(new, field)
    }


def with_axes(exp: ExpConfig, axes: dict[str, list], description: str | None = None) -> ExpConfig:
    """A validated copy of `exp` over `axes`. The copy has `description` (None unless given): the
    description of `exp` describes its own axes, which no longer apply."""
    return ExpConfig.model_validate({**exp.model_dump(), "axes": axes, "description": description})


# ---------------------------------------------------------------------------- the presets
class PresetError(ExpError):
    """A preset that cannot be used: unknown, unreadable or invalid. The message names the file."""


# A preset is `<name>.json` in the presets folder; the stem must be a Python-style identifier so
# it works as a command-line value and in file names without quoting.
PRESET_NAME_RULE = "[A-Za-z_][A-Za-z0-9_]*"
_PRESET_STEM = re.compile(PRESET_NAME_RULE)
PRESET_SUFFIX = ".json"


def packaged_presets() -> Traversable:
    """The presets folder that ships in the library (a real folder, or a folder inside a zip)."""
    return resources.files("fct").joinpath("presets")


def _folder(directory: Path | str | None) -> Traversable:
    return packaged_presets() if directory is None else Path(directory)


def _is_preset_file(entry: Traversable) -> bool:
    """A regular file `<stem>.json`, not hidden, that is a candidate for a preset (a symlink to a
    file counts; one to a folder or to nothing does not)."""
    name = entry.name
    return entry.is_file() and name.endswith(PRESET_SUFFIX) and not name.startswith(".")


def _list_presets(directory: Path | str | None) -> tuple[list[str], list[str]]:
    """`(names, ignored)` in the folder: the names of the usable presets, sorted, and the
    `*.json` files ignored because their stem breaks `PRESET_NAME_RULE`. Subdirectories, hidden
    files and files of other kinds (a README) are neither."""
    folder = _folder(directory)
    try:
        entries = [e for e in folder.iterdir() if _is_preset_file(e)]
    except OSError as err:
        raise PresetError(f"cannot list the presets folder {folder}: {err}") from err
    stems = sorted(e.name.removesuffix(PRESET_SUFFIX) for e in entries)
    names = [stem for stem in stems if _PRESET_STEM.fullmatch(stem)]
    ignored = [stem + PRESET_SUFFIX for stem in stems if not _PRESET_STEM.fullmatch(stem)]
    return names, ignored


def preset_names(directory: Path | str | None = None) -> list[str]:
    """The presets available now, sorted: found when called, so a file added to the folder is a
    preset at once. `directory` replaces the packaged folder."""
    return _list_presets(directory)[0]


def _unknown_preset_message(
    name: str, folder: Traversable, names: list[str], ignored: list[str]
) -> str:
    message = f"unknown preset {name!r}; available in {folder}: {names}"
    if ignored:
        message += (
            f". Ignored (the name before {PRESET_SUFFIX} must match {PRESET_NAME_RULE}): {ignored}"
        )
    return message


def preset(name: str, directory: Path | str | None = None) -> ExpConfig:
    """The base experiment `<directory>/<name>.json` (the packaged `fct/presets` by default),
    validated. PresetError, naming the full path, if the name is unknown (the message lists
    the presets and the ignored files) or the file cannot be read or is not a valid experiment."""
    names, ignored = _list_presets(directory)
    folder = _folder(directory)
    if name not in names:
        raise PresetError(_unknown_preset_message(name, folder, names, ignored))
    path = folder.joinpath(name + PRESET_SUFFIX)
    try:
        return ExpConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as err:
        raise PresetError(f"cannot read the preset file {path}: {err}") from err
    except ValidationError as err:  # also covers JSON that does not parse
        raise PresetError(f"the preset file {path} is not a valid experiment: {err}") from err


# ---------------------------------------------------------------------------- derived descriptions
# An experiment made from a preset with overrides (`exp init --preset NAME --set ... --axis ...`)
# no longer fits the preset's description, so it is given one that names the preset and the
# overrides as they were typed. The writer and the parser below are the only two places that
# know the format.
_DERIVED = re.compile(rf"^Preset '({PRESET_NAME_RULE})' with overrides: (.+)$", re.DOTALL)
_OVERRIDE_SEPARATOR = "; "
_SET, _AXIS = "--set ", "--axis "


class Overrides(NamedTuple):
    """The preset an experiment was made from and the overrides given to `exp init`."""

    preset: str
    sets: list[str]  # "key=value" as typed
    axes: list[str]  # "path=[values]" as typed


def derived_description(preset_name: str, sets: list[str], axes: list[str]) -> str:
    """What an experiment made from a preset with overrides says about itself: the preset and
    each override as it was given (`parse_derived_description` reads it back)."""
    given = [_SET + item for item in sets] + [_AXIS + item for item in axes]
    return f"Preset {preset_name!r} with overrides: {_OVERRIDE_SEPARATOR.join(given)}"


def parse_derived_description(description: str | None) -> Overrides | None:
    """The `Overrides` of a description `derived_description` wrote; None for any other text.
    ValueError for a description in that form whose overrides do not parse (an override whose
    value contains the separator "; " cannot be read back)."""
    match = _DERIVED.match(description or "")
    if match is None:
        return None
    sets, axes = [], []
    for item in match[2].split(_OVERRIDE_SEPARATOR):
        if item.startswith(_SET):
            sets.append(item.removeprefix(_SET))
        elif item.startswith(_AXIS):
            axes.append(item.removeprefix(_AXIS))
        else:
            raise ValueError(
                f"cannot read the override {item!r} of the description {description!r}"
            )
    return Overrides(match[1], sets, axes)


def exp_path(root: Path) -> Path:
    return Path(root) / EXP_FILE


# Fields left out of exp.json while they hold the value every exp.json written before they
# existed implies, so an absent field means that value: dotted path -> that value.
EXP_JSON_OMITTED_AT_DEFAULT: dict[str, Any] = {
    "description": None,
    "B": NetConfig().B,
    "base_B": None,
    "init": NetConfig().init,
    "readout": NetConfig().readout,
    "bias": NetConfig().bias,
    "bias_var": TrainConfig().bias_var,
    "batch_size": TrainConfig().batch_size,
    "toy": ToyParams(),
    "linear_teacher.teacher": LinearTeacherParams.model_fields["teacher"].default,
    "linear_teacher.orthonormal_scale": LinearTeacherParams.model_fields[
        "orthonormal_scale"
    ].default,
    "linear_teacher.center": LinearTeacherParams.model_fields["center"].default,
    "spatial.parametrisation": SpatialConfig().parametrisation,
    "monitor_kind": TrainConfig().monitor_kind,
    # Set only by a large_data experiment, which derives them per setting.
    "large_data": None,
    "P": None,
    "linear_teacher.n_features": None,
    "sgld_step_version": None,
    "sample_start": TrainConfig().sample_start,
    "sample_int": TrainConfig().sample_int,
    "max_sample_bytes": TrainConfig().max_sample_bytes,
    "member_noise": TrainConfig().member_noise,
    # The exact linear solve's settings.
    "meanfield.linear_single_site": MeanFieldConfig().linear_single_site,
    **{f"meanfield.solver.{k}": getattr(SolverConfig(), k) for k in EXACT_LINEAR_FIELDS},
}


def exp_text(exp: ExpConfig) -> str:
    """The text of exp.json, without the fields of `EXP_JSON_OMITTED_AT_DEFAULT` that hold
    their defaults (`fct.schema.exclude_at_default`): an exp.json holds only what departs from
    them, files written before those fields existed (and the pinned texts in
    test_phase_transition_preset.py) stay byte-identical, and an absent field means its
    default."""
    exclude = exclude_at_default(exp, EXP_JSON_OMITTED_AT_DEFAULT)
    return exp.model_dump_json(indent=2, exclude=exclude) + "\n"


def write_exp_text(path: Path, text: str) -> None:
    """Write `text` as the exp.json at `path`, the one way exp.json is written: UTF-8, through a
    `.tmp` sibling renamed over the target so a crash leaves the old file or the new, never half."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_exp(exp: ExpConfig, root: Path) -> None:
    """Write ROOT/exp.json. `exp` is validated again first: one made by `model_copy`, which skips
    validation, could otherwise be written as an SGLD experiment without its step rule
    (`ExpConfig.sgld_step_version`), which `exp migrate-lr` would then divide by N a second
    time. ValidationError for an invalid experiment, nothing written."""
    exp = ExpConfig.model_validate(exp.model_dump())
    path = exp_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_exp_text(path, exp_text(exp))


def same_experiment(a: ExpConfig, b: ExpConfig) -> bool:
    """Whether two experiments are the same one: every field equal except the description,
    which is documentation and may be edited without changing what runs. base_B is compared:
    it is the size the settings were designed with, which sets their accuracy budget, so two
    experiments that run the same B but were designed at different sizes are not the same."""
    return a.model_dump(exclude={"description"}) == b.model_dump(exclude={"description"})


def load_exp(root: Path) -> ExpConfig:
    """Read ROOT/exp.json; FileNotFoundError if absent, ValidationError if invalid,
    UnmigratedExpError if only the legacy file is there."""
    path = exp_path(root)
    if not path.exists():
        if (Path(root) / LEGACY_EXP_FILE).exists():
            raise UnmigratedExpError(
                f"{root} holds a legacy {LEGACY_EXP_FILE} and no {EXP_FILE}; "
                f"run `python -m fct exp migrate {root}` once to convert it"
            )
        raise FileNotFoundError(f"{path} not found")
    return ExpConfig.model_validate_json(path.read_text(encoding="utf-8"))


def refuse_legacy(root: Path) -> None:
    """ExpError if ROOT holds the legacy experiment file: `migrate` converts it, starting over
    would orphan its settings."""
    if (Path(root) / LEGACY_EXP_FILE).exists():
        raise ExpError(
            f"{root} holds a legacy {LEGACY_EXP_FILE}; "
            f"run `python -m fct exp migrate {root}` instead of starting over"
        )


def init_root(exp: ExpConfig, root: Path, force: bool = False) -> None:
    """Make `root` the home of `exp`: write ROOT/exp.json if it is absent, leave it if it already
    holds the same experiment. ExpError, telling the user to change ROOT or delete it, for a legacy
    sweep.json, for setting directories whose exp.json is gone (they belong to some other
    experiment), for an exp.json that is unreadable, invalid or holds a different experiment.
    `force` replaces an existing exp.json instead and also skips the stray-settings check (the
    legacy check still applies)."""
    root, path = Path(root), exp_path(root)
    refuse_legacy(root)
    track_only_the_spec = tracks_only_the_spec(root)
    if track_only_the_spec and (message := ignore_conflict(root)):
        raise ExpError(message)  # before anything is written
    if force:
        save_exp(exp, root)
        if track_only_the_spec:
            write_spec_ignore(root)
        return
    if path.exists():
        try:
            existing = load_exp(root)
        except ValidationError as err:
            raise ExpError(
                f"{path} is not a valid experiment config ({err.error_count()} errors); "
                "change ROOT or delete it"
            ) from err
        except (OSError, UnicodeDecodeError) as err:
            raise ExpError(f"cannot read {path}: {err}; change ROOT or delete it") from err
        if not same_experiment(existing, exp):
            raise ExpError(f"{root} already holds a different experiment; change ROOT or delete it")
        if track_only_the_spec:
            write_spec_ignore(root)
        return
    if has_settings(root):
        raise ExpError(
            f"{root} already holds setting directories, which belong to the old exp.json; "
            "use a fresh ROOT (change ROOT or delete it), or pass force=True to write a new "
            "exp.json beside them"
        )
    save_exp(exp, root)
    if track_only_the_spec:
        write_spec_ignore(root)


# ---------------------------------------------------------------------------- the axes
def axes_of(exp: ExpConfig) -> dict[str, list]:
    """The experiment's axes: its `axes`, or the modularity axes when it has none."""
    return MODULARITY_EXP_AXES if exp.axes is None else exp.axes


def axis_fields(axis: str) -> list[str]:
    """The Config field paths an axis key names: one, or several for a linked axis."""
    return axis.split(AXIS_LINK)


def axis_items(axes: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """A setting's axes (`Setting.axes`: axis key -> value) as (field, value) pairs, a linked
    axis split into its fields, in axis order."""
    items: list[tuple[str, Any]] = []
    for axis, value in axes.items():
        fields = axis_fields(axis)
        if len(fields) == 1:
            items.append((axis, value))
        else:
            _check_linked_value(axis, fields, value)
            items.extend(zip(fields, value, strict=True))
    return items


def axis_values(axes: Mapping[str, list], field: str) -> list | None:
    """The values `field` takes over the experiment's axes, whether it has its own axis or is one
    field of a linked one; None if no axis varies it."""
    for axis, values in axes.items():
        fields = axis_fields(axis)
        if field in fields:
            if len(fields) == 1:
                return list(values)
            for value in values:
                _check_linked_value(axis, fields, value)
            return [value[fields.index(field)] for value in values]
    return None


def _is_section(node: Any) -> bool:
    return isinstance(node, dict)


def _set_leaf(tree: dict, axis: str, value: Any) -> None:
    """Set the Config field at the dotted path `axis` in a dumped config tree."""
    *parents, last = axis.split(".")
    node = tree
    for part in parents:
        node = node.get(part)
        if not _is_section(node):
            raise ValueError(f"axis {axis!r}: {part!r} is not a config section")
    if last not in node:
        raise ValueError(f"axis {axis!r}: no config field {last!r}")
    if _is_section(node[last]):
        raise ValueError(f"axis {axis!r} is a config section; name one of its fields")
    node[last] = value


def _check_linked_value(axis: str, fields: list[str], value: Any) -> None:
    if not isinstance(value, list | tuple) or len(value) != len(fields):
        raise ValueError(
            f"axis {axis!r} links {len(fields)} fields, so each value is a list of "
            f"{len(fields)} entries (one per field, in order), got {value!r}"
        )


def _set_axis(tree: dict, axis: str, value: Any) -> None:
    """Write one axis value over the dumped config tree: the field's value, or for a linked axis
    each entry of the list value into its own field."""
    fields = axis_fields(axis)
    if len(fields) == 1:
        _set_leaf(tree, axis, value)
        return
    _check_linked_value(axis, fields, value)
    for field, entry in zip(fields, value, strict=True):
        _set_leaf(tree, field, entry)


def _base_config(exp: ExpConfig, task: str) -> Config:
    """The shared part of every setting's `Config`; the axes are written over it."""
    return Config(
        data=data_config(exp, task),
        net=NetConfig(
            N=exp.N,
            L=exp.L,
            g=exp.g,
            phi=exp.phi,
            B=exp.B,
            init=exp.init,
            readout=exp.readout,
            bias=exp.bias,
            seed=exp.seeds.net,
        ),
        train=TrainConfig(
            n_epochs=exp.n_epochs,
            lr=exp.lr,
            weight_lambda=exp.weight_lambda,
            rate_lambda=exp.rate_lambda,
            bias_var=exp.bias_var,
            batch_size=exp.batch_size,
            optimizer=exp.optimizer,
            beta=exp.beta,
            log_int=exp.log_int,
            save_int=exp.save_int,
            seed=exp.seeds.train,
            monitor_int=exp.monitor_int,
            monitor_bins=exp.monitor_bins,
            monitor_shuffles=exp.monitor_shuffles,
            monitor_kind=exp.monitor_kind,
            sample_start=exp.sample_start,
            sample_int=exp.sample_int,
            max_sample_bytes=exp.max_sample_bytes,
            member_noise=exp.member_noise,
        ),
        meanfield=exp.meanfield,
        spatial=exp.spatial,
        dtype=exp.dtype,
        device=exp.device,
    )


def _config_from(exp: ExpConfig, axes: Mapping[str, Any]) -> Config:
    """The experiment's base `Config` for the task, with each axis value written over it."""
    task = axes.get(TASK_AXIS, exp.task)
    if task not in DATA_TASKS:
        raise ValueError(f"axis {TASK_AXIS!r}: unknown task {task!r}; valid: {DATA_TASKS}")
    tree = _base_config(exp, task).model_dump()
    for axis, value in axes.items():
        if axis != TASK_AXIS:  # already chosen above, together with the task's own D_in
            _set_axis(tree, axis, value)
    if exp.large_data is not None:
        # The sizes follow the setting's own N, whether it is the base N or an axis value.
        tree["data"]["P"], tree["data"]["D_in"] = large_data_sizes(exp.large_data, tree["net"]["N"])
    if task == "toy":
        # D_in is the toy's K, the sum of the sector dimensions, which an axis may vary.
        tree["data"]["D_in"] = task_dims(DataConfig.model_construct(**tree["data"]))[0]
    return Config.model_validate(tree)


def _config_or_value_error(exp: ExpConfig, axes: Mapping[str, Any], context: str) -> Config:
    """`_config_from`, with a pydantic ValidationError turned into a ValueError that starts
    with `context` (which axis or setting was being built)."""
    try:
        return _config_from(exp, axes)
    except ValidationError as err:
        raise ValueError(f"{context}: {err}") from err


def _identity_json(cfg: Config) -> str:
    """The config as JSON with the latent bounds spelled per latent, so a scalar and the list
    repeating it (the same dataset) encode alike."""
    dump = cfg.model_dump()
    data = dump["data"]
    data["latent_min"], data["latent_max"] = per_latent_bounds(
        cfg.data.latent_min, cfg.data.latent_max, cfg.data.n_latents
    )
    return json.dumps(dump, sort_keys=True)


def _validate_axis(exp: ExpConfig, axis: str, values: list) -> None:
    """One axis alone: experiment-owned fields are rejected, the values are non-empty, each builds
    a valid Config, and no two build the same one (so `[0, 0.0]` counts as a repeat).
    Each value is built under the experiment's base task, so a task-specific value that is valid
    only under a task named on a `data.task` axis is rejected here (loudly, naming the axis)."""
    for field in axis_fields(axis):
        if field.startswith(SPATIAL_PREFIX) and exp.spatial is None:
            raise ValueError(f"axis {axis!r}: set the experiment's spatial section first")
        if field in EXP_OWNED_AXES:
            raise ValueError(
                f"axis {axis!r}: {field!r} is set by the experiment's own "
                f"{EXP_OWNED_AXES[field]}; change that instead of varying it"
            )
        if field == TASK_AXIS and len(axis_fields(axis)) > 1:
            raise ValueError(f"axis {axis!r}: {TASK_AXIS!r} cannot be linked to other fields")
    if not values:
        raise ValueError(f"axis {axis!r} has no values")
    configs = [_config_or_value_error(exp, {axis: v}, f"axis {axis!r} value {v!r}") for v in values]
    encoded = [_identity_json(cfg) for cfg in configs]
    if len(set(encoded)) != len(encoded):
        raise ValueError(f"axis {axis!r} repeats a value: {values}")


def _validate_combinations(exp: ExpConfig) -> None:
    """Every setting of the product builds a valid Config (axes can be fine alone and wrong
    together, e.g. more objects than cells of the task's grid)."""
    for setting in expand(exp):
        context = f"setting {setting.index} {setting.axes}"
        _config_or_value_error(exp, setting.axes, context)


def _validate_spectrum_frames(exp: ExpConfig) -> None:
    """Under the spectrum monitor, every setting's data has a latent frame: its task is
    linear_teacher, and `latent_basis` accepts its latents. The latents are checked by building
    each distinct dataset (on the CPU; small at linear-teacher sizes) and calling `latent_basis`
    itself, so the rule is exactly the one the monitor applies when a setting starts training,
    with no threshold copied here; an experiment that would fail there fails at load instead."""
    if exp.monitor_kind != "spectrum":
        return
    checked: set[str] = set()
    for setting in expand(exp):
        cfg = _config_from(exp, setting.axes)
        context = f'setting {setting.index} {setting.axes}: monitor_kind is "spectrum"'
        if cfg.data.task != "linear_teacher":
            raise ValueError(
                f"{context}, which needs the latents of the linear_teacher task, but its task "
                f"is {cfg.data.task!r}"
            )
        key = cfg.data.model_dump_json() + cfg.dtype
        if key in checked:
            continue
        checked.add(key)
        dataset = make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
        try:
            latent_basis(dataset.factors)
        except ValueError as err:
            raise ValueError(f"{context}: {err}") from err


def _validate_axes(exp: ExpConfig, axes: dict[str, list]) -> None:
    """Axes first, one at a time, so an error names the culprit; then the combinations."""
    if not axes:
        raise ValueError("no axes (a product over no axes would be one bare setting)")
    owner: dict[str, str] = {}
    for axis in axes:
        for field in axis_fields(axis):
            if field in owner:
                raise ValueError(f"axes {owner[field]!r} and {axis!r} both vary {field!r}")
            owner[field] = axis
    for axis, values in axes.items():
        _validate_axis(exp, axis, values)
    _validate_combinations(exp)


def _hashed(value: Any) -> str:
    digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return f"-{digest[:LABEL_HASH_LENGTH]}"


def _entry_label(field: str, value: Any) -> str:
    """One field of a linked axis in a directory name. Numbers read `N1024`, `lr1.25e-05`; a
    list of numbers `latent_max1_0.7_0.4`; a true flag is its field's name (`center`), a false
    one `no<name>`; a string is abbreviated to the initials of its underscore-separated words
    (`variance_matched` -> `vm`) or its first five letters (`orthonormal` -> `ortho`), with no
    field name, so a task reads `ortho+vm+center+...`. Anything nested, or longer than
    MAX_LABEL_VALUE, is a short hash."""
    name = field.rsplit(".", 1)[-1]
    if isinstance(value, bool):
        return name if value else f"no{name}"
    if isinstance(value, str):
        words = value.split("_")
        text = "".join(w[0] for w in words) if len(words) > 1 else value[:5]
        return text if len(value) <= MAX_LABEL_VALUE else name + _hashed(value)
    if isinstance(value, list | tuple) and all(isinstance(v, int | float) for v in value):
        text = "_".join(f"{v:g}" for v in value)
    elif isinstance(value, dict | list | tuple):
        return name + _hashed(value)
    else:
        text = f"{value:g}" if isinstance(value, float) else str(value)
    return name + (text if len(text) <= MAX_LABEL_VALUE else _hashed(value))


def _label_part(axis: str, value: Any) -> str:
    """`<last part of the axis path><value>` for a directory name, e.g. `rate_lambda1e-06`; a
    dict or list value (or any text longer than MAX_LABEL_VALUE) is shown as a short hash of its
    contents, so the name stays within NAME_MAX. A linked axis is its fields' `_entry_label`s
    joined by `+`, so `net.N+train.lr` reads `N1024+lr1.25e-05`.
    Characters outside letters, digits and `._+-` become `-` so the name is a safe path
    component. The label is for people; uniqueness comes from the index prefix."""
    fields = axis_fields(axis)
    if len(fields) > 1:
        _check_linked_value(axis, fields, value)
        label = AXIS_LINK.join(_entry_label(f, v) for f, v in zip(fields, value, strict=True))
        return re.sub(r"[^A-Za-z0-9._+-]", "-", label)
    text = f"{value:g}" if isinstance(value, float) else str(value)
    if isinstance(value, dict | list) or len(text) > MAX_LABEL_VALUE:
        text = _hashed(value)
    return re.sub(r"[^A-Za-z0-9._+-]", "-", axis.rsplit(".", 1)[-1] + text)


def _indexed_name(index: int, axes: Mapping[str, Any]) -> str:
    """`s0007_L2_phitanh_...`: the index makes the name unique (`:g` would merge close floats),
    the label (the task is already the parent directory) is for people."""
    label = "_".join(_label_part(a, v) for a, v in axes.items() if a != TASK_AXIS)
    prefix = f"s{index:0{INDEX_WIDTH}d}"
    return f"{prefix}_{label}" if label else prefix


def _modularity_name(values: Mapping[str, Any]) -> str:
    """`:g` gives `r0` and `r0.001`, distinct per value of the modularity axes."""
    return f"L{values['net.L']}_{values['net.phi']}_r{values['train.rate_lambda']:g}"


def expand(exp: ExpConfig) -> list[Setting]:
    """All settings: the Cartesian product of the axes in the order they are written, the
    first axis slowest. The order depends only on the axes, not on the experiment's sizes, so
    index i names the same setting for every size of the same axes."""
    varied = axes_of(exp)
    n_settings = math.prod(len(values) for values in varied.values())
    if exp.axes is not None and n_settings > 10**INDEX_WIDTH:
        raise ExpError(
            f"the experiment has {n_settings} settings; directory names support at most "
            f"{10**INDEX_WIDTH} (INDEX_WIDTH={INDEX_WIDTH})"
        )
    built = built_values(exp)
    settings = []
    for index, combo in enumerate(itertools.product(*(enumerate(v) for v in varied.values()))):
        axes = {axis: varied[axis][i] for axis, (i, _) in zip(varied, combo, strict=True)}
        # Names come from the built values, the same ones the exp hash uses, so two spellings
        # of one value (`1000000`, `1000000.0`) cannot hash alike yet name different directories.
        named = {axis: built[axis][i] for axis, (i, _) in zip(varied, combo, strict=True)}
        task = axes.get(TASK_AXIS, exp.task)
        name = _modularity_name(named) if exp.axes is None else _indexed_name(index, named)
        settings.append(Setting(index, axes, task, Path(task) / name))
    return settings


def get_setting(exp: ExpConfig, index: int) -> Setting:
    settings = expand(exp)
    if not 0 <= index < len(settings):
        raise ExpError(f"index {index} is out of range; valid indices are 0..{len(settings) - 1}")
    return settings[index]


def setting_dir(root: Path, setting: Setting) -> Path:
    return Path(root) / setting.relpath


def setting_config(exp: ExpConfig, setting: Setting) -> Config:
    """The full fct `Config` of one setting."""
    return _config_from(exp, setting.axes)


def _dump_at(dump: dict, axis: str) -> Any:
    """The built value of an axis: one field's value, or the list of a linked axis's fields'."""
    values = []
    for field in axis_fields(axis):
        node = dump
        for part in field.split("."):
            node = node[part]
        values.append(node)
    return values[0] if len(values) == 1 else values


def built_values(exp: ExpConfig) -> dict[str, list]:
    """Each axis's values as the built `Config` holds them (`0` becomes `0.0` for a float field),
    so two spellings of one value become one. This is the sameness `_validate_axis` enforces."""
    return {
        axis: [_dump_at(_config_from(exp, {axis: v}).model_dump(), axis) for v in values]
        for axis, values in axes_of(exp).items()
    }


def exp_hash(exp: ExpConfig) -> str:
    """Short hash of what the axes set: the built values of every axis. The base task counts
    only when `data.task` is not an axis. The sizes are not in it; config.json checks those."""
    base_task = None if TASK_AXIS in axes_of(exp) else exp.task
    canonical = json.dumps({"axes": built_values(exp), "task": base_task})
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------- disk
def _check_stage(stage: str) -> None:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; valid: {list(STAGES)}")


def _artefact_status(directory: Path, current_hash: str) -> Status:
    """done = directory/final.pt exists and carries `current_hash`; stale = a final.pt with
    another hash, or one that cannot be read; partial = checkpoints but no final.pt; else
    missing. Only the hash of final.pt is read."""
    final = directory / "final.pt"
    if final.exists():
        try:
            return "done" if read_config_hash(final) == current_hash else "stale"
        except ValueError:  # an unreadable final.pt cannot be reused, whatever config it had
            return "stale"
    return "partial" if latest_checkpoint(directory) is not None else "missing"


def setting_status(root: Path, exp: ExpConfig, setting: Setting, stage: Stage = "train") -> Status:
    """State of one stage of a setting. "train": train/final.pt written under this setting's
    current data, net and train sections and the loss version. "solve": meanfield/final.pt
    written under those and the meanfield section. Otherwise as `_artefact_status`: stale
    is a final.pt written under another config (or unreadable), partial a checkpoint without a
    final.pt, else missing; "no-saddle" for a solve that recorded it reached no saddle point
    (`_solve_state`). A finished solve that ran without the net is also stale once the
    net is trained (`_done_without_net`): it lacks the comparison with the net. An ensemble's
    solve (net.B > 1) is the theory alone (`is_theory_solve`): its key is `theory_hash` and a
    trained ensemble never makes it stale. "train" also counts the members of final.pt against
    net.B (`_train_status`): a smaller ensemble of the same config awaits its extension
    (partial), a larger one is stale."""
    _check_stage(stage)
    paths = cache_paths(setting_dir(root, setting))
    cfg = setting_config(exp, setting)
    if stage == "train":
        return _train_status(paths.train, cfg)
    return _solve_state(paths, cfg)[0]


def is_theory_solve(cfg: Config) -> bool:
    """Whether the solve stage solves cfg for the theory alone, without a network: for an
    ensemble (net.B > 1), whose members are all compared with the one theory."""
    return cfg.net.B > 1


def _solve_key(cfg: Config) -> str:
    """The hash the solve stage writes cfg's meanfield/final.pt under: `theory_hash` for a
    theory-only solve, else `meanfield_hash`."""
    return theory_hash(cfg) if is_theory_solve(cfg) else meanfield_hash(cfg)


def _solve_state(paths: CachePaths, cfg: Config) -> tuple[Status, list[str]]:
    """The solve stage's status and, when it is "unhealthy", the audit's findings, from one
    read of meanfield/final.pt. As `_artefact_status` against `_solve_key`, and stale also when
    its record is not the one `run_meanfield` writes for cfg (`fct.meanfield.record_matches`,
    which `load_meanfield` checks too) or, for a single network, a trained net exists that the
    solve did not compare with (`_done_without_net`); a done solve whose history fails the
    current health checks (`audit_history`) is "unhealthy", one whose history is of no known
    solver (or none) "malformed". Without a final.pt, a no-saddle record decides if there is
    one (`fct.meanfield.no_saddle_state`): "no-saddle" when it is current, else "stale" (another
    config or record, or another reach version of the solver, which `run_setting` solves again).
    Neither training nor growing the ensemble makes a record stale: the theory depends on
    neither. A record beside a final.pt is ignored (the solve removes it)."""
    final = paths.meanfield / "final.pt"
    if not final.exists():
        record_state = no_saddle_state(paths.meanfield.parent, cfg)
        if record_state != "absent":
            return ("no-saddle" if record_state == "current" else "stale"), []
        return ("partial" if latest_checkpoint(paths.meanfield) is not None else "missing"), []
    try:
        payload = read_payload(final)
    except ValueError:  # an unreadable final.pt cannot be reused, whatever config it had
        return "stale", []
    if payload.get("config_hash") != _solve_key(cfg):
        return "stale", []
    if not record_matches(payload, cfg):  # as load_meanfield refuses it, after the hash
        return "stale", []
    lacks_net = (paths.train / "final.pt").exists() and payload.get("net_Phi") is None
    if lacks_net and not is_theory_solve(cfg):
        return "stale", []
    history = payload.get("history")
    if history is None:
        return "malformed", []
    try:
        with warnings.catch_warnings():  # a listing is not the place for the per-cache warning
            warnings.simplefilter("ignore", UnauditedCacheWarning)
            findings = audit_history(history_from_lists(history), cfg.meanfield.solver)
    except MalformedHistoryError:
        return "malformed", []
    return ("unhealthy", findings) if findings else ("done", [])


def _train_status(train_dir: Path, cfg: Config) -> Status:
    """`_artefact_status` of the train stage, which also counts members: done needs final.pt to
    carry this config's hash AND hold cfg.net.B members. A final.pt of fewer members, b,
    written under this config with net.B = b is an ensemble awaiting the members an extension
    added (`extend_experiment`): partial, and `run_setting` trains them. Any other final.pt,
    one of more members included, is stale."""
    status = _artefact_status(train_dir, train_hash(cfg))
    final = train_dir / "final.pt"
    if status not in ("done", "stale") or not final.exists():
        return status
    try:
        members = trained_member_count(final)
        found = read_config_hash(final)
    except ValueError:  # unreadable, or not a net: nothing to reuse
        return "stale"
    if status == "done":
        return "done" if members == cfg.net.B else "stale"
    if members < cfg.net.B and found == train_hash(with_ensemble_size(cfg, members)):
        return "partial"
    return "stale"


def setting_members(root: Path, exp: ExpConfig, setting: Setting) -> int | None:
    """Members of the trained net in the setting's train/final.pt (1 for a single network);
    None without a final.pt or for one that cannot be read."""
    final = cache_paths(setting_dir(root, setting)).train / "final.pt"
    if not final.exists():
        return None
    try:
        return trained_member_count(final)
    except ValueError:
        return None


def setting_statuses(
    root: Path, exp: ExpConfig, stage: Stage = "train"
) -> list[tuple[int, Setting, Status]]:
    """`(index, setting, status)` for every setting of the experiment, in index order."""
    return [(i, s, setting_status(root, exp, s, stage)) for i, s in enumerate(expand(exp))]


def _done_without_net(paths: CachePaths, cfg: Config) -> bool:
    """A solve finished under the CURRENT config that ran with no net, while a trained net now
    exists: its hash and its record (`fct.meanfield.record_matches`) are the config's and it has
    a history, so a solve of another config or action is never taken for this case (it stays
    stale and refused); only the stored kernels of the net (absent) tell. Never for a
    theory-only solve (`is_theory_solve`), which is solved without a net by design."""
    final = paths.meanfield / "final.pt"
    if is_theory_solve(cfg) or not (paths.train / "final.pt").exists() or not final.exists():
        return False
    try:
        payload = read_payload(final)
    except ValueError:  # unreadable: stale, not a redo
        return False
    return (
        payload.get("config_hash") == meanfield_hash(cfg)
        and record_matches(payload, cfg)
        and payload.get("history") is not None
        and payload.get("net_Phi") is None
    )


def _write_or_reconcile_config(cfg: Config, directory: Path) -> None:
    """Write config.json for a new setting. An existing one must equal `cfg` but for the
    meanfield section, net.B and the unhashed train fields (`UNHASHED_TRAIN_FIELDS`, such as
    the sample budget: no artefact depends on them), because the artefacts beside it belong to that config
    (ExpError otherwise), and is then brought up to date. The meanfield section is the
    experiment's current solver (no training artefact depends on it, and `python -m fct solve`
    reads it from here). net.B follows exp.json unless `_net_B_refusal` objects (ExpError
    naming net.B and the fix): it grows when the experiment is extended, and goes back if an
    extension is backed out. The unhashed train fields likewise follow exp.json, so that
    config.json states the budget the next run is held to."""
    paths = cache_paths(directory)
    if not paths.config.exists():
        save_config(cfg, paths.config)
        return
    existing = load_config(paths.config)
    same_net = existing.net.model_copy(update={"B": cfg.net.B})
    same_train = existing.train.model_copy(
        update={name: getattr(cfg.train, name) for name in UNHASHED_TRAIN_FIELDS}
    )
    ours = existing.model_copy(
        update={"meanfield": cfg.meanfield, "net": same_net, "train": same_train}
    )
    if ours != cfg:
        raise ExpError(
            f"{paths.config} differs from the config exp.json builds for this setting; "
            "use a fresh ROOT or delete the setting directory"
        )
    if existing.net.B != cfg.net.B:
        refusal = _net_B_refusal(paths, existing.net.B, cfg.net.B)
        if refusal is not None:
            raise ExpError(
                f"{paths.config}: net.B is {existing.net.B}, exp.json gives {cfg.net.B}; {refusal}"
            )
    if existing != cfg:
        save_config(cfg, paths.config)


def _net_B_refusal(paths: CachePaths, old_B: int, B: int) -> str | None:
    """Why config.json may not take net.B = B (the fix included), or None if it may: an
    original run part-way wrote its checkpoints for the old B (a finished run's leftover
    checkpoint does not count), train/final.pt must be readable, and it must hold at most B
    members (a smaller ensemble is extended, a larger one never shrinks)."""
    final = paths.train / "final.pt"
    if not final.exists():
        if latest_checkpoint(paths.train) is None:
            return None
        return (
            f"the training run in {paths.train} is part-way, with checkpoints for net.B={old_B}; "
            f"set B back to {old_B} in exp.json and let the run finish, then grow it with "
            "`fct exp extend`"
        )
    try:
        members = trained_member_count(final)
    except ValueError as err:
        return f"its member count is unknown ({err}); delete {final} to train the setting again"
    if members > B:
        return (
            f"{final} holds {members} members and an ensemble only grows; set B back to {members}"
        )
    return None


def _large_data_record(exp: ExpConfig, setting: Setting) -> dict:
    """What a large_data setting realised: the nominal nu and alpha, the derived P and D, and the
    realised ratios P/N and P/D (they differ from nu and alpha by rounding)."""
    assert exp.large_data is not None
    cfg = setting_config(exp, setting)
    P, D, N = cfg.data.P, cfg.data.D_in, cfg.net.N
    return {
        "nu": exp.large_data.nu,
        "alpha": exp.large_data.alpha,
        "P": P,
        "D": D,
        "P_over_N": P / N,
        "P_over_D": P / D,
    }


def _setting_record(exp: ExpConfig, setting: Setting) -> dict:
    record = {"index": setting.index, "exp_hash": exp_hash(exp), "axes": setting.axes}
    if exp.large_data is not None:
        record["large_data"] = _large_data_record(exp, setting)
    return record


def _write_setting_once(exp: ExpConfig, setting: Setting, directory: Path) -> None:
    """Record the setting's index, axis values and exp hash in setting.json; fail if an
    existing record differs, because the experiment then no longer puts this setting here."""
    path = directory / SETTING_FILE
    record = _setting_record(exp, setting)
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2) + "\n")
    elif json.loads(path.read_text()) != json.loads(json.dumps(record)):
        raise ExpError(
            f"{path} differs from what exp.json gives this setting (another experiment, or other "
            "axis values at this index); use a fresh ROOT or delete the setting directory"
        )


def _read_setting(directory: Path, current_hash: str) -> dict:
    record = json.loads((Path(directory) / SETTING_FILE).read_text())
    if record.get("exp_hash") != current_hash:
        raise ExpError(
            f"{directory} has no exp hash or was written under another experiment than this "
            "exp.json's; use a fresh ROOT or delete the directory"
        )
    return record


def read_setting(directory: Path, exp: ExpConfig) -> dict:
    """The `{"index", "exp_hash", "axes"}` record `run_setting` wrote in a setting directory.
    ExpError, naming the directory, if it was written under another experiment than `exp`'s (or
    carries no exp hash)."""
    return _read_setting(directory, exp_hash(exp))


def has_settings(root: Path) -> bool:
    """Whether ROOT already holds a setting directory (anything with a config.json)."""
    dirs = (d for d in Path(root).glob(SETTING_DIRS_GLOB) if d.is_dir())
    return any(cache_paths(d).config.exists() for d in dirs)


def same_value(a: Any, b: Any) -> bool:
    """Equality for looking a setting up by its values: numbers (also inside lists, and numpy
    scalars of float64 or integer type) agree to a relative `LOOKUP_REL_TOL`; a bool equals only
    a bool, so `True` never finds `L=1`. A float32 scalar carries only ~1e-7 precision, so it
    does not meet `LOOKUP_REL_TOL` against the float64 that was written."""
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool | np.bool_) or isinstance(b, bool | np.bool_):
        return isinstance(a, bool | np.bool_) and isinstance(b, bool | np.bool_) and a == b
    if isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        return math.isclose(a, b, rel_tol=LOOKUP_REL_TOL)
    return a == b


def find_setting_dir(root: Path, exp: ExpConfig, values: Mapping[str, Any]) -> Path:
    """The directory of the one already-run setting of `exp` whose axes equal `values`; a
    subset of the axes is enough when it is unambiguous. LookupError if none or several match,
    or an axis is not one of the experiment's; ExpError if a directory was written under another
    experiment. Only the experiment's own directories are considered, so strays in ROOT cannot
    match."""
    if unknown := sorted(set(values) - set(axes_of(exp))):
        raise LookupError(f"unknown axis {unknown}; the experiment has axes {list(axes_of(exp))}")
    directories = [setting_dir(root, s) for s in expand(exp)]
    run = [d for d in directories if (d / SETTING_FILE).exists()]
    if not run:
        raise LookupError(
            f"no setting of this experiment has been run under {root} (settings run before "
            f"{SETTING_FILE} existed get one on their next `exp run`)"
        )
    current = exp_hash(exp)  # once: it builds every setting's config
    records = [(directory, _read_setting(directory, current)["axes"]) for directory in run]
    matches = [
        directory
        for directory, axes in records
        if all(same_value(axes[a], v) for a, v in values.items())
    ]
    if not matches:
        raise LookupError(f"no setting under {root} has axes {dict(values)}")
    if len(matches) > 1:
        raise LookupError(f"{len(matches)} settings match {dict(values)}; give more axes")
    return matches[0]


def extend_experiment(root: Path, by: int) -> ExpConfig:
    """Grow every setting's ensemble by `by` members: rewrite ROOT/exp.json with B + by (and,
    on the first extension, base_B = the B before it) and return the new experiment. Nothing
    is trained here: `run_setting` (`exp run`, the SLURM array) then trains each done
    setting's missing members and appends them to its final.pt;
    settings not yet trained train all B + by from scratch.

    ExpError, leaving exp.json as it was, if `by` < 1, if net.B is an axis (even of one value:
    it names the setting directories), or if any setting's training is partial: a run part-way
    wrote its checkpoints for the old B, and an extension part-way is a block of members that a
    larger B would no longer match. Run those settings to the end first."""
    if by < 1:
        raise ExpError(f"extend by at least 1 member, got {by}")
    exp = load_exp(root)
    if axis_values(axes_of(exp), B_AXIS) is not None:
        # Even a one-valued axis: its value is in every setting's directory name and exp hash,
        # so changing it would orphan the settings it is meant to grow.
        raise ExpError(
            f"{B_AXIS} is an axis of this experiment, so B is part of every setting's directory "
            "name and exp hash and cannot change under existing settings; only the shared field "
            "B can be extended"
        )
    partial = [i for i, _, status in setting_statuses(root, exp) if status == "partial"]
    if partial:
        raise ExpError(
            f"cannot extend while training is partial in settings {partial}; run them to the "
            f"end first (`python -m fct exp run {root}`)"
        )
    base_B = exp.B if exp.base_B is None else exp.base_B  # the first extension records it
    extended = ExpConfig.model_validate({**exp.model_dump(), "B": exp.B + by, "base_B": base_B})
    save_exp(extended, root)
    return extended


_STAGE_DIRS = {"train": "train", "solve": "meanfield"}
_STAGE_SECTIONS = {
    "train": "(data, net or train sections, or model or loss definition)",
    "solve": "(data, net, train or meanfield sections, or model or loss definition)",
}


def run_setting(
    exp: ExpConfig,
    index: int,
    root: Path,
    log: Callable[[str], None] = print,
    stage: Stage = "train",
    retry_no_saddle: bool = False,
) -> bool:
    """Run one stage of setting `index` in its cache directory; resumes a partial run, skips a
    done one. Returns whether the setting's solve reached no saddle point (recorded now or
    before), False for anything else. "train" trains the net; "solve" solves the mean-field
    saddle point, comparing with the trained net if there is one (see `_solve_setting`), or, for
    an ensemble setting (net.B > 1), solves the theory alone once, trained or not
    (`run_theory_meanfield`).

    StaleCacheError if the stage was finished under another config or loss definition: its
    results would silently stand in for a run of the current one. NonlinearMeanFieldDeferred /
    SampledLinearSingleSiteDisabled for the solve stage of a setting the solver does not solve
    (`fct.meanfield.require_exact_linear`), also before anything is written.

    A train/final.pt of fewer members than net.B, written under this config otherwise (the
    experiment was extended, `extend_experiment`), gains the members it lacks
    (`fct.train.extend_trained`); ExpError, before anything is written, for one of more
    members than net.B: an ensemble only grows.

    A solve that reaches no saddle point from the prior by its damping back-off
    (`fct.meanfield.NoSaddleError`) is a result, not a failure: it is recorded in
    meanfield/no_saddle.json, logged in one line, and this returns normally. A setting with that
    record ("no-saddle") is skipped with a one-line note unless `retry_no_saddle`, which solves it
    again. A record of another reach version of the solver is solved again, logged."""
    _check_stage(stage)
    setting = get_setting(exp, index)
    directory = setting_dir(root, setting)
    cfg = setting_config(exp, setting)
    if stage == "solve":
        require_exact_linear(cfg.net.phi, cfg.meanfield)
        refuse_online(cfg.train, "the mean-field solve (train.batch_size)")
    if stage == "train":
        _check_members_fit(root, exp, setting, cfg)
    _write_or_reconcile_config(cfg, directory)
    _write_setting_once(exp, setting, directory)
    paths = cache_paths(directory)
    findings: list[str] = []  # of the audit, kept from the one read of the solve below
    if stage == "solve":
        status, findings = _solve_state(paths, cfg)
    else:
        status = setting_status(root, exp, setting, stage)
    if stage == "solve" and _done_without_net(paths, cfg):
        # Finished under the current config, only lacking the net: solve again with it.
        log(f"setting {index}: solved without the net, but the net is trained now; solving again")
        (paths.meanfield / "final.pt").unlink(missing_ok=True)
        status = "missing"
    if status == "stale" and _outdated_no_saddle(paths, stage, cfg):
        # the record says what an older solver could not reach: the solve removes it and solves
        log(f"setting {index}: its no-saddle record is of an older solver; solving again")
        status = "missing"
    if status == "stale":
        if stage == "solve" and not (paths.meanfield / "final.pt").exists():
            raise StaleCacheError(
                f"setting {index}: {no_saddle_path(directory)} was written under a different "
                f"config {_STAGE_SECTIONS[stage]} than the current one, or is unreadable, so it "
                "is not this experiment's result. Delete that file to solve the setting again."
            )
        raise StaleCacheError(
            f"setting {index}: {directory}/{_STAGE_DIRS[stage]}/final.pt was written under a "
            f"different config {_STAGE_SECTIONS[stage]} than the current one, or is unreadable, "
            "so its results are not those of this experiment. To rerun it, delete the experiment "
            "ROOT or use a fresh one."
        )
    if status == "unhealthy":
        raise UnhealthyCacheError(
            f"setting {index}: {directory}/meanfield/final.pt fails the solver's health "
            "checks:\n  " + "\n  ".join(findings) + "\nDelete it to solve again."
        )
    if status == "malformed":
        raise ExpError(
            f"setting {index}: {directory}/meanfield/final.pt holds no history, or one with "
            "neither the sampled solver's columns (hmc_*) nor the exact linear solve's (exact_*), "
            "so it cannot be audited; delete it to solve again."
        )
    if status == "no-saddle" and not retry_no_saddle:
        record = current_no_saddle(directory, cfg)
        log(
            f"setting {index}: {NO_SADDLE_OUTCOME} recorded ({no_saddle_summary(record)}) in "
            f"{no_saddle_path(directory)}; skipped (--retry-no-saddle solves it again)"
        )
        return True
    if status == "done":
        if stage == "train":  # what an extension interrupted after its append (or backed out) left
            remove_stale_checkpoints(paths.train, train_hash(cfg), log)
            remove_staging(paths.train, log)
        log(f"setting {index} ({directory}) already done ({stage})")
        return False
    if stage == "solve":
        try:
            cfg.meanfield.points(cfg.data.P, cfg.net.phi)
        except ValueError as err:  # n_points above P
            raise ExpError(f"setting {index}: {err}; lower it in exp.json") from err
    log(f"setting {index}: {directory} ({stage})")
    dataset = get_dataset(directory, cfg)
    if stage == "train":
        _train_setting(cfg, dataset, directory, log)
        return False
    try:
        if is_theory_solve(cfg):
            log(
                f"setting {index}: an ensemble of net.B={cfg.net.B}: solving the theory alone, once"
            )
            run_theory_meanfield(cfg, dataset, directory, log=log, retry_no_saddle=retry_no_saddle)
        else:
            _solve_setting(cfg, dataset, directory, log, retry_no_saddle)
    except NoSaddleError as err:  # a result of the setting, recorded by the solve
        log(
            f"setting {index}: {NO_SADDLE_OUTCOME} ({no_saddle_summary(err.record)}); recorded "
            f"in {no_saddle_path(directory)}"
        )
        return True
    return False


def stale_note(root: Path, exp: ExpConfig, setting: Setting) -> str | None:
    """Why a "stale" solve is stale, when its stale file is a no-saddle record (no final.pt):
    a record of an older solver, which `exp run` solves again, or one of another config (or
    unreadable), which must be deleted. None otherwise."""
    directory = setting_dir(root, setting)
    if (cache_paths(directory).meanfield / "final.pt").exists():
        return None
    state = no_saddle_state(directory, setting_config(exp, setting))
    if state == "outdated":
        return "no_saddle.json of an older solver: exp run will solve it again"
    if state == "stale":
        return f"no_saddle.json of another config: delete {no_saddle_path(directory)}"
    return None


def _outdated_no_saddle(paths: CachePaths, stage: Stage, cfg: Config) -> bool:
    """Whether the solve stage's only stale file is a no-saddle record of another reach version
    of the solver (no final.pt): the solve stage solves such a setting again."""
    if stage != "solve" or (paths.meanfield / "final.pt").exists():
        return False
    return no_saddle_state(paths.meanfield.parent, cfg) == "outdated"


def _check_members_fit(root: Path, exp: ExpConfig, setting: Setting, cfg: Config) -> None:
    """ExpError if train/final.pt holds more members than net.B: an ensemble only grows."""
    members = setting_members(root, exp, setting)
    if members is not None and members > cfg.net.B:
        raise ExpError(
            f"setting {setting.index}: {setting_dir(root, setting)}/train/final.pt holds "
            f"{members} members but exp.json gives net.B={cfg.net.B}; an ensemble only grows "
            f"(`fct exp extend`), so set B back to {members} or use a fresh ROOT"
        )


def _train_setting(
    cfg: Config, dataset: Dataset, directory: Path, log: Callable[[str], None]
) -> None:
    """Train the setting's net with the monitor of train.monitor_kind: from scratch (resuming
    a checkpoint), or, when train/final.pt already holds fewer members than net.B (the
    experiment was extended), by training the members it lacks (`extend_trained`). No monitor
    when train.monitor_int is 0."""
    monitor = make_monitor(dataset, cfg) if cfg.train.monitor_int > 0 else None
    if (cache_paths(directory).train / "final.pt").exists():
        extend_trained(cfg, dataset, directory, log=log, monitor=monitor)
    else:
        train_from_config(cfg, dataset, directory, log=log, monitor=monitor)


def _check_checkpoint_matches_net(directory: Path, net) -> None:
    """A solver checkpoint continues the run it came from, which fixed whether a net is
    compared; ExpError (one line, naming the file) if the net situation has changed since."""
    ckpt = latest_checkpoint(cache_paths(directory).meanfield)
    if ckpt is not None and (read_field(ckpt, "net_Phi") is not None) != (net is not None):
        was = "with the trained net, but there is no trained net now"
        if net is not None:
            was = "without the trained net, but there is a trained net now"
        raise ExpError(f"{ckpt} was written {was}; delete {ckpt.parent} to solve again")


def _solve_setting(
    cfg: Config,
    dataset: Dataset,
    directory: Path,
    log: Callable[[str], None],
    retry_no_saddle: bool = False,
) -> None:
    """Solve the setting's saddle point. The trained net, if train/final.pt exists, adds the
    comparison with the net to the history; without one the solve runs on its own. The choice
    is fixed when a solve starts: resuming a checkpoint needs the same (ExpError otherwise,
    see `_check_checkpoint_matches_net`). An ensemble (net.B > 1) is not solved here but by
    `run_theory_meanfield`. An InadequateSamplerError propagates and leaves no final.pt;
    `retry_no_saddle` is `run_meanfield`'s."""
    net = None
    if (cache_paths(directory).train / "final.pt").exists():
        net, _ = load_trained(directory, cfg, resolve_device(cfg), resolve_dtype(cfg.dtype))
    else:
        log("no trained net: solving without the comparison with the net")
    _check_checkpoint_matches_net(directory, net)
    run_meanfield(cfg, dataset, net, directory, log=log, retry_no_saddle=retry_no_saddle)
