"""`fct exp migrate-lr ROOT`: an SGLD experiment written when the step was lr becomes one where
the step is N * lr, keeping every setting's step and so its finished runs.

The old-rule folders are built from folders the current code writes, by the inverse of the
conversion (lr times N, every artefact re-stamped with its old-rule hash, setting directories
named by the old lr), so a migrated folder must come back to the one written fresh.
"""

import json
import math
import random
import shutil
from pathlib import Path

import pytest
import torch

from fct.cache import read_config_hash, save_artefact
from fct.cli import main
from fct.config import SGLD_STEP_VERSION, load_config, save_config
from fct.exp import (
    ExpConfig,
    exp_hash,
    exp_text,
    expand,
    load_exp,
    mark_sgld_step_rule,
    preset,
    run_setting,
    save_exp,
    setting_config,
    setting_statuses,
    with_axes,
)
from fct.exp_migrate import MigrationError
from fct.exp_migrate_lr import HASHED_DIRS, convert_lr_tree, intensive_lr, keeps_step, migrate_lr
from fct.meanfield import meanfield_hash
from fct.train import train_hash
from tests.report_helpers import QUIET

N = 8  # tiny's width
LRS = [0.01 / N, 0.005 / N]  # intensive; the old steps were 0.01 and 0.005


def _sgld(axes: dict) -> ExpConfig:
    base = preset("tiny").model_copy(
        update={"optimizer": "sgld", "beta": 1e3, "lr": LRS[0], "n_epochs": 4}
    )
    return with_axes(ExpConfig.model_validate(mark_sgld_step_rule(base.model_dump())), axes)


def _old_exp(root: Path) -> ExpConfig:
    """The experiment of an old-rule exp.json, which `load_exp` refuses, read as it stands."""
    return ExpConfig.model_validate(
        mark_sgld_step_rule(json.loads((root / "exp.json").read_text()))
    )


def _old_text(exp: ExpConfig) -> str:
    """exp.json of `exp` as the old code wrote it: without the step-rule marker."""
    tree = json.loads(exp_text(exp))
    del tree["sgld_step_version"]
    return json.dumps(tree, indent=2) + "\n"


def _snapshot(root: Path) -> dict[str, bytes]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return {str(p.relative_to(root)): p.read_bytes() for p in files}


def _old_tree(tree: dict, step: float | None = None) -> dict:
    """exp.json as the old rule wrote it: lr (and train.lr axis values) as the step N * lr, or
    `step` in place of the shared lr's."""
    old = {**tree, "lr": tree["N"] * tree["lr"] if step is None else step}
    if "train.lr" in (tree.get("axes") or {}):
        old["axes"] = {
            **tree["axes"],
            "train.lr": [tree["N"] * v for v in tree["axes"]["train.lr"]],
        }
    return old


def _restamp(path: Path, new_hash: str) -> None:
    payload = torch.load(path, weights_only=True)
    del payload["config_hash"]
    save_artefact(path, payload, new_hash)


def _make_old(root: Path, step: float | None = None) -> None:
    """Rewrite a folder written by the current code as the old rule wrote it (at `step`, if
    given, in place of N times the shared lr)."""
    new_exp = load_exp(root)
    tree = json.loads((root / "exp.json").read_text())
    old_exp = ExpConfig.model_validate(_old_tree(tree, step))
    for new_s, old_s in zip(expand(new_exp), expand(old_exp), strict=True):
        new_dir, old_dir = root / new_s.relpath, root / old_s.relpath
        if not new_dir.exists():
            continue
        old_cfg = setting_config(old_exp, old_s)
        for name, sections in HASHED_DIRS.items():
            for path in (new_dir / name).glob("*.pt"):
                _restamp(path, old_cfg.section_hash(*sections, sgld_step_version=1))
        config = load_config(new_dir / "config.json")
        save_config(
            config.model_copy(
                update={"train": config.train.model_copy(update={"lr": old_cfg.train.lr})}
            ),
            new_dir / "config.json",
        )
        record = {"index": old_s.index, "exp_hash": exp_hash(old_exp), "axes": old_s.axes}
        (new_dir / "setting.json").write_text(json.dumps(record, indent=2) + "\n")
        if old_dir != new_dir:
            new_dir.rename(old_dir)
    (root / "exp.json").write_text(_old_text(old_exp))


def _fresh(root: Path, axes: dict, indices=(0, 1)) -> Path:
    exp = _sgld(axes)
    save_exp(exp, root)
    for index in indices:
        run_setting(exp, index, root, **QUIET)
    return root


@pytest.fixture(scope="module")
def fresh_lr_axis(tmp_path_factory) -> Path:
    """Two settings, both trained, on a train.lr axis: their directory names hold the lr."""
    return _fresh(tmp_path_factory.mktemp("fresh_lr"), {"train.lr": LRS})


@pytest.fixture(scope="module")
def fresh_L_axis(tmp_path_factory) -> Path:
    """Three settings, two trained, on a net.L axis: the lr is the shared field."""
    return _fresh(tmp_path_factory.mktemp("fresh_L"), {"net.L": [1, 2, 3]})


def _old_copy(fresh: Path, tmp_path: Path) -> Path:
    root = tmp_path / "old"
    shutil.copytree(fresh, root)
    _make_old(root)
    return root


def _artefacts(root: Path) -> dict[str, dict]:
    """Every artefact's contents by relative path, loaded (a re-stamp rewrites the file, so its
    bytes may differ while every entry is the same)."""
    return {
        str(p.relative_to(root)): torch.load(p, weights_only=True)
        for p in sorted(root.rglob("*.pt"))
    }


def _equal(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return type(a) is type(b) and len(a) == len(b) and all(map(_equal, a, b))
    return type(a) is type(b) and a == b


def _is_fresh(root: Path, fresh: Path) -> None:
    """The migrated folder is the one the current code writes: exp.json, every config.json and
    setting.json byte for byte, every artefact entry for entry, and its settings are done."""
    migrated, written = _snapshot(root), _snapshot(fresh)
    assert migrated.keys() == written.keys()
    for name, content in written.items():
        if not name.endswith(".pt"):
            assert migrated[name] == content, name
    got, want = _artefacts(root), _artefacts(fresh)
    assert got.keys() == want.keys() and all(_equal(got[k], want[k]) for k in want)
    statuses = [s for *_, s in setting_statuses(root, load_exp(root))]
    assert statuses[:2] == ["done", "done"]


# ---------------------------------------------------------------------------- pure conversion
def _exact_lrs(step: float, n: int, ulps: int = 20) -> list[float]:
    """Every float within `ulps` of step / n whose product with n is `step`."""
    found, below, above = [], step / n, step / n
    for _ in range(ulps):
        found += [x for x in (below, above) if n * x == step]
        below, above = math.nextafter(below, 0.0), math.nextafter(above, math.inf)
    return found


def test_intensive_lr_gives_the_old_step_exactly_whenever_a_float_does():
    """Otherwise its step is the nearest, an ulp away. About one random pair in ten has no
    exact lr, so both cases are reached."""
    rng = random.Random(0)
    inexact = 0
    for _ in range(5000):
        step, n = 10 ** rng.uniform(-8, 1), rng.randint(1, 5000)
        lr = intensive_lr(step, n)
        if keeps_step(step, lr, n):
            continue
        inexact += 1
        assert not _exact_lrs(step, n), (step, n)
        assert abs(n * lr - step) <= math.ulp(step), (step, n)
    assert 0 < inexact < 1000


@pytest.mark.parametrize("n", [1, 2, 16, 512, 1024])
def test_intensive_lr_keeps_every_step_at_a_power_of_two(n):
    rng = random.Random(n)
    for _ in range(1000):
        step = 10 ** rng.uniform(-8, 1)
        assert keeps_step(step, intensive_lr(step, n), n), (step, n)


@pytest.mark.parametrize(("step", "n", "lr"), [(0.96, 512, 0.001875), (1e-3, 100, 1e-5)])
def test_intensive_lr_is_the_plain_quotient_when_that_is_exact(step, n, lr):
    assert intensive_lr(step, n) == lr == step / n


def test_intensive_lr_refuses_a_non_positive_step():
    for step in (0.0, -1.0, math.inf):
        with pytest.raises(ValueError):
            intensive_lr(step, 4)


def test_the_conversion_divides_lr_and_a_train_lr_axis_by_N():
    tree = {"N": 16, "lr": 0.005, "optimizer": "sgld", "axes": {"train.lr": [0.0006, 0.005]}}
    converted = convert_lr_tree(tree)
    assert converted == {**tree, "lr": 0.0003125, "axes": {"train.lr": [3.75e-05, 0.0003125]}}


@pytest.mark.parametrize(
    ("tree", "message"),
    [
        ({"N": 8, "lr": 0.01}, "Adam"),
        ({"N": 8, "lr": 0.01, "optimizer": "adam"}, "Adam"),
        ({"N": 8, "lr": 0.01, "optimizer": "sgld", "axes": {"net.N": [4, 8]}}, "net.N"),
        (
            {
                "N": 8,
                "lr": 0.01,
                "optimizer": "sgld",
                "axes": {"train.optimizer": ["sgld", "adam"]},
            },
            "train.optimizer",
        ),
    ],
)
def test_the_conversion_refuses_what_one_lr_cannot_keep(tree, message):
    with pytest.raises(MigrationError, match=message):
        convert_lr_tree(tree)


# ---------------------------------------------------------------------------- folders
@pytest.mark.parametrize("fixture", ["fresh_lr_axis", "fresh_L_axis"])
def test_a_migrated_folder_equals_one_written_fresh(fixture, tmp_path, request, capsys):
    fresh = request.getfixturevalue(fixture)
    old = _old_copy(fresh, tmp_path)
    assert all(s == "stale" for *_, s in setting_statuses(old, _old_exp(old))[:2])
    lines = migrate_lr(old)
    assert any("re-stamped" in line for line in lines)
    _is_fresh(old, fresh)
    capsys.readouterr()
    assert main(["exp", "run", str(old), "--index", "0"]) == 0
    assert "already done" in capsys.readouterr().out


def test_the_lr_axis_directories_are_renamed(fresh_lr_axis, tmp_path):
    old = _old_copy(fresh_lr_axis, tmp_path)
    before = sorted(str(p.relative_to(old)) for p in old.glob("*/*") if p.is_dir())
    migrate_lr(old)
    after = sorted(str(p.relative_to(old)) for p in old.glob("*/*") if p.is_dir())
    assert before != after
    assert after == sorted(str(s.relpath) for s in expand(load_exp(fresh_lr_axis)))


def test_the_migrated_artefacts_carry_the_current_hashes(fresh_L_axis, tmp_path):
    old = _old_copy(fresh_L_axis, tmp_path)
    migrate_lr(old)
    exp = load_exp(old)
    for setting in expand(exp)[:2]:
        cfg = setting_config(exp, setting)
        train_dir = old / setting.relpath / "train"
        assert read_config_hash(train_dir / "final.pt") == train_hash(cfg)
        assert meanfield_hash(cfg) != train_hash(cfg)  # the stages' hashes are distinct


def test_the_samples_of_a_setting_are_restamped_with_its_artefacts(fresh_L_axis, tmp_path):
    old = _old_copy(fresh_L_axis, tmp_path)
    setting = expand(_old_exp(old))[0]
    train_dir = old / setting.relpath / "train"
    sample = train_dir / "samples" / "sample_000002.pt"
    sample.parent.mkdir()
    shutil.copy(train_dir / "final.pt", sample)  # stamped with the old hash by _make_old
    migrate_lr(old)
    assert read_config_hash(sample) == read_config_hash(train_dir / "final.pt")
    assert read_config_hash(sample) == train_hash(setting_config(load_exp(old), setting))


def test_the_cli_migrates(fresh_L_axis, tmp_path, capsys):
    old = _old_copy(fresh_L_axis, tmp_path)
    assert main(["exp", "migrate-lr", str(old)]) == 0
    assert "intensive" in capsys.readouterr().out
    _is_fresh(old, fresh_L_axis)


def _refuses_unchanged(root: Path, message: str) -> None:
    before = _snapshot(root)
    with pytest.raises(MigrationError, match=message):
        migrate_lr(root)
    assert _snapshot(root) == before


def test_the_cli_reports_a_missing_experiment(tmp_path, capsys):
    assert main(["exp", "migrate-lr", str(tmp_path)]) != 0
    assert "not found" in capsys.readouterr().err


def test_a_migrated_folder_refuses_a_second_migration(fresh_L_axis, tmp_path):
    old = _old_copy(fresh_L_axis, tmp_path)
    migrate_lr(old)
    _refuses_unchanged(old, "states sgld_step_version")


def test_a_folder_written_fresh_refuses(fresh_lr_axis, tmp_path):
    root = tmp_path / "fresh"
    shutil.copytree(fresh_lr_axis, root)
    _refuses_unchanged(root, "states sgld_step_version")


def test_the_old_exp_json_is_refused_until_migrated(fresh_L_axis, tmp_path, capsys):
    """An SGLD exp.json without the marker is old: the code reading it would take N times the
    step, so every command refuses it and names `exp migrate-lr`."""
    old = _old_copy(fresh_L_axis, tmp_path)
    with pytest.raises(ValueError, match="migrate-lr"):
        load_exp(old)
    capsys.readouterr()
    assert main(["exp", "status", str(old)]) != 0
    assert "migrate-lr" in capsys.readouterr().err
    migrate_lr(old)
    assert load_exp(old).sgld_step_version == SGLD_STEP_VERSION


def test_a_folder_without_runs_is_converted_and_marked(tmp_path):
    """exp.json is the authority on the rule, so an unstarted folder needs no artefact."""
    new = _sgld({"train.lr": LRS})
    (tmp_path / "exp.json").write_text(
        _old_text(ExpConfig.model_validate(_old_tree(json.loads(exp_text(new)))))
    )
    lines = migrate_lr(tmp_path)
    assert not any("resuming" in line for line in lines)
    assert load_exp(tmp_path) == new
    assert (tmp_path / "exp.json").read_text() == exp_text(new)


def test_an_N_axis_folder_refuses(tmp_path):
    (tmp_path / "exp.json").write_text(_old_text(_sgld({"net.N": [4, 8]})))
    _refuses_unchanged(tmp_path, "net.N")


def test_an_adam_folder_refuses(tmp_path):
    save_exp(with_axes(preset("tiny"), {"net.L": [1, 2]}), tmp_path)
    _refuses_unchanged(tmp_path, "Adam")


def test_an_extension_in_progress_refuses(fresh_L_axis, tmp_path):
    old = _old_copy(fresh_L_axis, tmp_path)
    staging = old / expand(_old_exp(old))[0].relpath / "train" / "extend_1-2"
    staging.mkdir()
    _refuses_unchanged(old, "extension in progress")


def _unkeepable_step(n: int) -> float:
    """A step near 0.015 that no lr reaches exactly at width n. Products N * lr can skip a
    float when step / N has a larger mantissa than step (0.015 = 1.92 * 2^-7, 0.005 = 1.28 *
    2^-8 at N = 3)."""
    for i in range(10_000):
        step = 0.015 + i * 1e-9
        if not _exact_lrs(step, n):
            return step
    raise AssertionError("no unkeepable step found")


def test_a_setting_whose_step_cannot_be_kept_is_converted_but_left_stale(tmp_path):
    n = 3
    step = _unkeepable_step(n)
    root = tmp_path / "old"
    exp = _sgld({"net.L": [1, 2]}).model_copy(update={"N": n, "lr": intensive_lr(step, n)})
    save_exp(ExpConfig.model_validate(exp.model_dump()), root)
    run_setting(load_exp(root), 0, root, **QUIET)
    _make_old(root, step=step)
    lines = migrate_lr(root)
    assert any("moves by an ulp" in line for line in lines)
    assert load_exp(root).lr == intensive_lr(step, n)
    assert setting_statuses(root, load_exp(root))[0][2] == "stale"


# ---------------------------------------------------------------------------- the paths in
def test_a_legacy_sgld_sweep_migrates_then_takes_the_intensive_lr(tmp_path, capsys):
    """A legacy sweep.json predates the step rule: `exp migrate` writes its exp.json unmarked
    and says to run `exp migrate-lr` next, which then converts it to the preset as written now."""
    tree = json.loads(exp_text(preset("spatial_exp")))
    del tree["sgld_step_version"]
    tree["lr"] = 0.01  # the step, as the old rule wrote it
    legacy = {("grid" if key == "axes" else key): value for key, value in tree.items()}
    (tmp_path / "sweep.json").write_text(json.dumps(legacy, indent=2) + "\n")
    capsys.readouterr()
    assert main(["exp", "migrate", str(tmp_path)]) == 0
    assert "exp migrate-lr" in capsys.readouterr().out.splitlines()[-1]
    assert "sgld_step_version" not in json.loads((tmp_path / "exp.json").read_text())
    with pytest.raises(ValueError, match="migrate-lr"):
        load_exp(tmp_path)
    assert main(["exp", "migrate-lr", str(tmp_path)]) == 0
    assert load_exp(tmp_path) == preset("spatial_exp")


def test_save_exp_refuses_an_sgld_experiment_without_its_step_rule(tmp_path):
    """`model_copy` skips validation; an exp.json written from it unmarked would later be
    divided by N a second time by `exp migrate-lr`."""
    unmarked = preset("tiny").model_copy(update={"optimizer": "sgld"})
    with pytest.raises(ValueError, match="sgld_step_version"):
        save_exp(unmarked, tmp_path)
    assert not (tmp_path / "exp.json").exists()


def test_a_stale_artefact_is_left_as_it_is(fresh_L_axis, tmp_path):
    old = _old_copy(fresh_L_axis, tmp_path)
    final = old / expand(_old_exp(old))[1].relpath / "train" / "final.pt"
    _restamp(final, "000000000000")
    lines = migrate_lr(old)
    assert read_config_hash(final) == "000000000000"
    assert any("stale under either rule" in line for line in lines)


def test_an_interrupted_migration_is_finished_by_running_it_again(
    fresh_lr_axis, tmp_path, monkeypatch
):
    old = _old_copy(fresh_lr_axis, tmp_path)
    import fct.exp_migrate_lr as module

    real = module._apply_setting
    calls = []

    def fail_on_second(plan):
        calls.append(plan)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(plan)

    monkeypatch.setattr(module, "_apply_setting", fail_on_second)
    with pytest.raises(OSError):
        migrate_lr(old)
    monkeypatch.setattr(module, "_apply_setting", real)
    lines = migrate_lr(old)
    assert any("resuming" in line for line in lines)
    _is_fresh(old, fresh_lr_axis)
