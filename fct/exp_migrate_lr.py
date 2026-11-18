"""Convert an SGLD experiment folder written when the SGLD step was `train.lr` to the rule where
it is N * lr (`fct.config.sgld_step`), keeping every run's step and so its finished artefacts.

The conversion divides exp.json's `lr` (and every value of a `train.lr` axis) by the
experiment's N, picking the float whose product with N is the old step exactly
(`intensive_lr`), so each setting steps exactly as before. Such a float exists for every step
at a power-of-two N, but not always otherwise; there the nearest product is taken, and that
setting's step moves by an ulp, so its runs are not carried over (they are reported, and stale).
What the old rule wrote is carried over for every setting whose step is kept: each train,
meanfield and analysis artefact stamped with its setting's old hash (`section_hash(...,
sgld_step_version=1)` of the old config) is re-stamped with the new hash, nothing else in it
touched. config.json takes the new lr; setting.json the new experiment hash and axis values; a
setting directory whose name holds an lr value is renamed. An artefact with any other hash is
stale under both rules and left as it is.

exp.json is the authority on the rule: every SGLD exp.json written under the step N * lr
states `sgld_step_version` (`fct.exp.ExpConfig`), so one without it is old and is converted,
and the converted file gains it. A folder with no runs is converted the same way (only its
exp.json, config.json and setting.json files change). It refuses, changing nothing: an exp.json
that already states the rule; an experiment whose settings cannot all keep their step with one
lr, a `net.N` axis (each N needs its own lr) or a `train.optimizer` axis (Adam's lr is not
divided); an Adam experiment (nothing to convert); and, as a consistency check, a folder with an
artefact stamped under the new rule for the unconverted lr.

`plan_lr_migration` reads and checks everything and writes nothing; `apply_lr_plan` writes, per
setting: artefacts, config.json, setting.json, then the rename, and exp.json last. An
interrupted run is finished by running the command again: the plan accepts artefacts and files
already converted, and directories already renamed.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from pydantic import ValidationError

from fct.cache import load_artefact, read_config_hash, save_artefact
from fct.config import Config, load_config, save_config, sgld_step
from fct.exp import (
    EXP_FILE,
    SETTING_FILE,
    ExpConfig,
    Setting,
    exp_hash,
    exp_text,
    expand,
    mark_sgld_step_rule,
    setting_config,
    write_exp_text,
)
from fct.exp_migrate import MigrationError, write_atomically
from fct.train import STAGING_PREFIX, with_ensemble_size

N_AXIS, LR_AXIS, OPTIMIZER_AXIS = "net.N", "train.lr", "train.optimizer"
# The artefact directories of a setting and the config sections their hashes cover.
HASHED_DIRS: dict[str, tuple[str, ...]] = {
    "train": ("data", "net", "train"),
    "meanfield": ("data", "net", "train", "meanfield"),
    "analysis": ("data", "net", "train", "analysis"),
}
# How far from the rounded quotient step / N, in units in the last place of lr, `intensive_lr`
# looks for the float whose product with N is the step. An exact lr lies within one ulp of the
# exact quotient (the product moves by at most two of the step's ulps per ulp of lr), and the
# rounded quotient is within half an ulp of that, so two ulps cover it (checked against twenty
# in tests/test_exp_migrate_lr.py).
MAX_ULPS = 2


# ---------------------------------------------------------------------------- pure conversion
def intensive_lr(step: float, N: int) -> float:
    """The lr whose SGLD step N * lr is `step`, in floating point: step / N itself when that is
    exact (always for a power-of-two N), else the float near it whose product is, with the
    shortest decimal text among those. When no float's product is `step` exactly, the one whose
    product is nearest (an ulp of `step` away); `keeps_step` tells the two cases apart."""
    if not (step > 0 and math.isfinite(step)) or N < 1:
        raise ValueError(f"need a positive finite step and N >= 1, got step={step!r}, N={N!r}")
    centre = step / N
    candidates = [centre]
    below = above = centre
    for _ in range(MAX_ULPS):
        below, above = math.nextafter(below, 0.0), math.nextafter(above, math.inf)
        candidates += [below, above]
    return min(candidates, key=lambda x: (abs(N * x - step), len(repr(x)), abs(x - centre)))


def keeps_step(step: float, lr: float, N: int) -> bool:
    """Whether the SGLD step N * lr is `step` exactly (`fct.config.sgld_step`'s product)."""
    return N * lr == step


def convert_lr_tree(tree: dict[str, Any]) -> dict[str, Any]:
    """The exp.json dict with `lr` and the values of a `train.lr` axis divided by N
    (`intensive_lr`), everything else as it was. MigrationError (nothing to convert, or not
    convertible with one lr) for an Adam experiment, a `net.N` axis or a `train.optimizer` axis.
    `tree` must be a valid experiment (`ExpConfig`), so its keys are those of the schema."""
    axes = tree.get("axes") or {}
    if OPTIMIZER_AXIS in axes:
        raise MigrationError(
            f"the experiment varies {OPTIMIZER_AXIS}, and its SGLD settings would need lr / N "
            "while its Adam settings keep lr; split it into one experiment per optimizer"
        )
    if tree.get("optimizer", "adam") != "sgld":
        raise MigrationError("the experiment trains with Adam, whose step is lr: nothing to do")
    if N_AXIS in axes:
        raise MigrationError(
            f"the experiment varies {N_AXIS} over {axes[N_AXIS]}, so its settings stepped by one "
            "lr at every N; under the rule step = N * lr one shared lr cannot keep each "
            "setting's step. Re-initialise it (one experiment per N, or a new lr for the scan)"
        )
    N = tree["N"]
    converted = {**tree, "lr": intensive_lr(tree["lr"], N)}
    if LR_AXIS in axes:
        new_axes = {**axes, LR_AXIS: [intensive_lr(float(v), N) for v in axes[LR_AXIS]]}
        converted["axes"] = new_axes
    return converted


# ---------------------------------------------------------------------------- the plan
@dataclass(frozen=True)
class SettingPlan:
    """What `apply_lr_plan` writes for one setting directory: artefacts to re-stamp (path ->
    (old hash, new hash)), config.json and setting.json texts (None when already converted),
    and the directory's new path (None when its name does not change)."""

    directory: Path
    restamps: dict[Path, tuple[str, str]] = field(default_factory=dict)
    config: Config | None = None
    setting_text: str | None = None
    rename_to: Path | None = None


@dataclass(frozen=True)
class LrMigrationPlan:
    """The converted exp.json text, one plan per setting directory that exists, the notes to
    report (artefacts left as they were, records of other experiments), and whether an earlier
    run already converted part of the folder."""

    exp_text: str
    settings: tuple[SettingPlan, ...]
    notes: tuple[str, ...]
    resumed: bool


@dataclass(frozen=True)
class _Hashes:
    """For one setting: its artefacts' old-rule hashes mapped to the new ones, and the hashes
    the unconverted config would have under the new rule (artefacts that mean exp.json was
    converted already)."""

    old_to_new: dict[str, str]
    new: frozenset[str]
    unconverted_new: frozenset[str]


def _setting_hashes(old: Config, new: Config) -> _Hashes:
    """Every ensemble size up to net.B is covered: a final.pt of fewer members awaits an
    extension (`fct.exp._train_status`) and is stamped with the hash of its own size."""
    old_to_new: dict[str, str] = {}
    unconverted: set[str] = set()
    for B in range(1, new.net.B + 1):
        old_b, new_b = with_ensemble_size(old, B), with_ensemble_size(new, B)
        for sections in HASHED_DIRS.values():
            old_to_new[old_b.section_hash(*sections, sgld_step_version=1)] = new_b.section_hash(
                *sections
            )
            unconverted.add(old_b.section_hash(*sections))
    new_hashes = frozenset(old_to_new.values())
    return _Hashes(old_to_new, new_hashes, frozenset(unconverted - new_hashes))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        tree = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise MigrationError(f"{path} is not valid JSON: {err}") from err
    if not isinstance(tree, dict):
        raise MigrationError(f"{path} must hold a JSON object")
    return tree


@dataclass
class _Evidence:
    """What the artefacts say about the rule exp.json was written under."""

    old: int = 0  # artefacts stamped under the old rule for the unconverted exp.json
    new: int = 0  # artefacts already re-stamped (a resumed run)
    converted: list[Path] = field(default_factory=list)  # new rule, unconverted exp.json


def _artefact_restamps(
    directory: Path, hashes: _Hashes, evidence: _Evidence, notes: list[str]
) -> dict[Path, tuple[str, str]]:
    restamps: dict[Path, tuple[str, str]] = {}
    for name in HASHED_DIRS:
        for path in sorted((directory / name).rglob("*.pt")):  # train/samples/ too
            try:
                found = read_config_hash(path)
            except ValueError:
                notes.append(f"{path}: unreadable, left as it is")
                continue
            if found in hashes.old_to_new:
                restamps[path] = (found, hashes.old_to_new[found])
                evidence.old += 1
            elif found in hashes.new:
                evidence.new += 1
            elif found in hashes.unconverted_new:
                evidence.converted.append(path)
            else:
                notes.append(f"{path}: stale under either rule (hash {found}), left as it is")
    return restamps


def _converted_config(path: Path, old: Config, new: Config) -> Config | None:
    """config.json with the new lr, None if it has it already; MigrationError if its lr is
    neither the old nor the new one (it belongs to another experiment)."""
    try:
        existing = load_config(path)
    except (ValidationError, OSError, UnicodeDecodeError) as err:
        raise MigrationError(f"{path} cannot be read as a config: {err}") from err
    if existing.train.lr == new.train.lr and old.train.lr != new.train.lr:
        return None
    if existing.train.lr != old.train.lr:
        raise MigrationError(
            f"{path} has train.lr={existing.train.lr!r}, neither exp.json's {old.train.lr!r} nor "
            f"the converted {new.train.lr!r}; check the setting by hand"
        )
    return existing.model_copy(
        update={"train": existing.train.model_copy(update={"lr": new.train.lr})}
    )


def _converted_record(
    path: Path, old_exp: ExpConfig, new_exp: ExpConfig, new_setting: Setting
) -> tuple[str | None, bool]:
    """(new setting.json text or None if already converted, whether the record belongs to this
    experiment at all)."""
    record = _read_json(path)
    old_hash, new_hash = exp_hash(old_exp), exp_hash(new_exp)
    new_record = {"index": new_setting.index, "exp_hash": new_hash, "axes": new_setting.axes}
    if record == json.loads(json.dumps(new_record)):
        return None, True
    if record.get("exp_hash") != old_hash:
        return None, False
    return json.dumps(new_record, indent=2) + "\n", True


def _plan_setting(
    root: Path,
    pair: tuple[Setting, Setting],
    exps: tuple[ExpConfig, ExpConfig],
    evidence: _Evidence,
    notes: list[str],
) -> SettingPlan | None:
    (old_setting, new_setting), (old_exp, new_exp) = pair, exps
    old_cfg, new_cfg = setting_config(old_exp, old_setting), setting_config(new_exp, new_setting)
    kept = sgld_step(new_cfg.train, new_cfg.net.N) == old_cfg.train.lr
    old_dir, new_dir = root / old_setting.relpath, root / new_setting.relpath
    renamed = old_dir != new_dir
    if renamed and old_dir.exists() and new_dir.exists():
        raise MigrationError(f"both {old_dir} and {new_dir} exist: check them by hand")
    directory = old_dir if old_dir.exists() else new_dir
    if not directory.exists():
        return None
    record_path = directory / SETTING_FILE
    setting_text = None
    if record_path.exists():
        setting_text, ours = _converted_record(record_path, old_exp, new_exp, new_setting)
        if not ours:
            notes.append(f"{directory}: kept from an earlier experiment, left as it is")
            return None
    if any((directory / "train").glob(f"{STAGING_PREFIX}*")):
        raise MigrationError(
            f"{directory / 'train'} holds an extension in progress ({STAGING_PREFIX}*): finish "
            "it with `exp run` under the old code, or delete the staging directory, first"
        )
    hashes = _setting_hashes(old_cfg, new_cfg)
    restamps = _artefact_restamps(directory, hashes, evidence, notes)
    if not kept and restamps:
        notes.append(
            f"{directory}: no lr gives N * lr = {old_cfg.train.lr!r} exactly at N = "
            f"{new_cfg.net.N}, so its step moves by an ulp; its {len(restamps)} artefact(s) are "
            "left stale (train it again)"
        )
        restamps = {}
    config_path = directory / "config.json"
    return SettingPlan(
        directory=directory,
        restamps=restamps,
        config=_converted_config(config_path, old_cfg, new_cfg) if config_path.exists() else None,
        setting_text=setting_text,
        rename_to=new_dir if renamed and directory == old_dir else None,
    )


def plan_lr_migration(root: Path) -> LrMigrationPlan:
    """Everything `apply_lr_plan` will write; MigrationError, with nothing written, if the
    folder cannot be converted (see the module docstring)."""
    root = Path(root)
    path = root / EXP_FILE
    if not path.exists():
        raise MigrationError(f"{path} not found: nothing to migrate")
    raw = _read_json(path)
    if raw.get("sgld_step_version") is not None:
        raise MigrationError(
            f"{path} states sgld_step_version = {raw['sgld_step_version']!r}: it is written "
            "under the rule step = N * lr already; nothing changed"
        )
    tree = convert_lr_tree(raw)
    old_exp = _validated(mark_sgld_step_rule(raw), path, "as it stands")
    new_exp = _validated(mark_sgld_step_rule(tree), path, "once converted")
    pairs = list(zip(expand(old_exp), expand(new_exp), strict=True))
    evidence, notes = _Evidence(), []
    plans = [_plan_setting(root, pair, (old_exp, new_exp), evidence, notes) for pair in pairs]
    if evidence.converted:
        raise MigrationError(
            f"{evidence.converted[0]} (and {len(evidence.converted) - 1} more) carry the hash "
            f"of {root / EXP_FILE}'s lr under the rule step = N * lr: either {EXP_FILE} is "
            "converted already, or the current code has trained it unconverted (at N times "
            "the old step); nothing changed"
        )
    return LrMigrationPlan(
        exp_text=exp_text(new_exp),
        settings=tuple(p for p in plans if p is not None),
        notes=tuple(notes),
        resumed=evidence.new > 0,
    )


def _validated(tree: dict[str, Any], path: Path, what: str) -> ExpConfig:
    try:
        return ExpConfig.model_validate(tree)
    except ValidationError as err:
        raise MigrationError(f"{path} is not a valid experiment {what}: {err}") from err


# ---------------------------------------------------------------------------- write
def _restamp(path: Path, old_hash: str, new_hash: str) -> None:
    """Rewrite the artefact at `path` with `new_hash`, every other entry as it was; the write
    goes through a `.tmp` sibling (`save_artefact`), so a crash leaves the old file or the new.
    The tensors are read onto the CPU, so a file written on a GPU comes back with CPU tensors:
    every reader maps an artefact onto its own device (`fct.cache.load_artefact`), so that
    changes nothing it reads, and it lets the migration run on a host without a GPU."""
    payload = load_artefact(path, old_hash, torch.device("cpu"))
    del payload["config_hash"]
    save_artefact(path, payload, new_hash)


def _apply_setting(plan: SettingPlan) -> list[str]:
    for path, (old_hash, new_hash) in plan.restamps.items():
        _restamp(path, old_hash, new_hash)
    if plan.config is not None:
        save_config(plan.config, plan.directory / "config.json")
    if plan.setting_text is not None:
        write_atomically(plan.directory / SETTING_FILE, plan.setting_text)
    lines = [f"{plan.directory}: re-stamped {len(plan.restamps)} artefact(s)"]
    if plan.rename_to is not None:
        plan.directory.rename(plan.rename_to)
        lines.append(f"renamed {plan.directory} -> {plan.rename_to}")
    return lines


def apply_lr_plan(root: Path, plan: LrMigrationPlan) -> list[str]:
    """Convert every setting, then write exp.json: until exp.json is written the command can
    be run again to finish."""
    root = Path(root)
    lines = [f"resuming an interrupted lr migration of {root}"] if plan.resumed else []
    for setting in plan.settings:
        lines.extend(_apply_setting(setting))
    lines.extend(plan.notes)
    write_exp_text(root / EXP_FILE, plan.exp_text)
    lines.append(f"wrote {root / EXP_FILE} (lr is intensive: the SGLD step is N * lr)")
    return lines


def migrate_lr(root: Path) -> list[str]:
    """Convert the folder at `root`; the lines to print. MigrationError, with nothing changed,
    if it cannot be converted."""
    return apply_lr_plan(root, plan_lr_migration(root))
