"""Every preset file keeps the hashes the Python presets gave.

`fixtures/preset_hashes.json` was computed with the code that defined the presets in Python
(`lambda_exp` at its 7 log-spaced points per axis): for each preset the experiment hash, and
for each setting its train hash (`section_hash("data", "net", "train")`), its mean-field
(solve) hash and its directory. The train and solve hashes were recomputed when the data
section's `latent_range` became `latent_min` / `latent_max` (a field rename, so every hash
holding the data section moved), and those of every setting with train.rate_lambda > 0 when
LOSS_VERSION 5 scaled the rate penalty by 1 / (2 beta) (a rate_lambda = 0 setting hashes
version 4, `fct.config.hashed_loss_version`, and kept its hashes). The experiment hashes and
directories are the original ones, except phase_transition's: its ensemble size moved from a
one-value `net.B` axis to the shared field `B` so that `exp extend` can grow it, which moved its
experiment hash and dropped `_B8` from its directory names, while every train and solve hash
stayed. The linear-ring presets, which never had a Python definition, are pinned as their files
first built them. When the SGLD step became N * lr (`fct.config.SGLD_STEP_VERSION` 2) the train
and solve hashes of every SGLD preset were recomputed, after checking that the old pins were the
old-rule hashes (`sgld_step_version=1`) of the preset before its lr was divided by N; that
division also moved linear_ring_tiny's exp hash and directory names (its train.lr axis), and the
Adam presets kept every pin. spatial_tiny and spatial_n_scan, which vary net.N, took a new
intensive lr (the PI's decision), which moved their train and solve hashes once more; the
step-rule marker every SGLD exp.json states (`ExpConfig.sgld_step_version`) moved no pin. When
the linear (phi = id) solve became exact, the solve pins of the 41 linear settings were
recomputed (their result hash holds the exact iteration's settings, not the sampler's) and no
other pin moved: a sampled solve of a phi = id setting cached before then reads `stale`, and
`exp run --stage solve` refuses it with a StaleCacheError advising a fresh ROOT. When
`fct.config.MEANFIELD_ACTION_VERSION` 2 put the readout determinant term into the action (and
made n_points default to every point) every solve pin was recomputed, by
scripts/regenerate_meanfield_fixtures.py, which rewrites the solve lists only and refuses if
anything else of a pin moved. Dropping the `meanfield.n_points: 100` pins from the presets that
had them moved only the solve hashes of their phi = id (exact linear) settings, which take every
point, by the same rewrite; their sampled settings still take SAMPLED_DEFAULT_POINTS (100), and an
unset n_points hashes as that value, so those hashes did not move. When the exact linear solve
took the spatial prior, `fct.config.SPATIAL_MEANFIELD_VERSION` entered the solve hash of every
config with a spatial section that is solved exactly (phi = id): the solve pins of those 34
settings (all of linear_ring, linear_ring_tiny, linear_ring_equivalence and phase_transition,
and the 8 phi = id settings of spatial_exp) moved, and no other pin and no train hash did (no
spatial solve had ever been cached: the solver refused them before writing). A renamed or
restructured experiment must not move any of them, or finished runs would be taken for stale.
"""

import hashlib
import json
from pathlib import Path

import pytest

from fct.config import SAMPLED_DEFAULT_POINTS, Config, DataConfig, load_config
from fct.exp import (
    ExpConfig,
    exp_hash,
    expand,
    preset,
    preset_names,
    run_setting,
    same_experiment,
    save_exp,
    setting_config,
    with_axes,
)
from fct.meanfield import meanfield_hash
from fct.train import train_hash
from tests.hash_helpers import drop_omitted_at_default
from tests.pinned_runs import LEGACY_CONFIG_FILE

PINS_FILE = Path(__file__).parent / "fixtures" / "preset_hashes.json"


@pytest.fixture(scope="module")
def pins() -> dict:
    return json.loads(PINS_FILE.read_text())


def test_the_pins_cover_every_preset(pins):
    assert sorted(pins) == preset_names()


@pytest.mark.parametrize("name", preset_names())
def test_a_preset_keeps_its_hashes(name, pins):
    pinned = pins[name]
    exp = preset(name)
    settings = expand(exp)
    configs = [setting_config(exp, s) for s in settings]
    assert exp_hash(exp) == pinned["exp_hash"]
    assert len(settings) == pinned["n_settings"]
    assert [str(s.relpath) for s in settings] == pinned["relpaths"]
    assert [train_hash(c) for c in configs] == pinned["train"]
    assert [meanfield_hash(c) for c in configs] == pinned["solve"]


def test_the_solve_subset_moves_the_solve_hash_and_no_train_hash():
    """n_points is a field of the solve only: a run trained once is reused whatever points the
    solve takes."""
    exp = preset("tiny")
    cfg = setting_config(exp, expand(exp)[0])
    subset = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"n_points": 16})})
    assert cfg.meanfield.n_points is None
    assert train_hash(subset) == train_hash(cfg)
    assert meanfield_hash(subset) != meanfield_hash(cfg)


def _solve_config(preset_name: str, **net: str) -> Config:
    exp = preset(preset_name)
    cfg = setting_config(exp, expand(exp)[0])
    return cfg.model_copy(update={"net": cfg.net.model_copy(update=net)})


def test_a_sampled_solve_hashes_the_points_it_resolves_to(monkeypatch):
    """Unset n_points hashes as SAMPLED_DEFAULT_POINTS for a sampled solve, so changing the
    default moves its hash (a solve on other points is another solve), and an explicit value
    equal to the default is the same solve; an exact linear solve (unset: all P, and P is
    hashed) is unaffected."""
    sampled = _solve_config("lambda_exp")
    exact = _solve_config("phase_transition", phi="id")
    assert sampled.net.phi != "id" and exact.meanfield.is_exact_linear(exact.net.phi)
    sampled_hash, exact_hash = meanfield_hash(sampled), meanfield_hash(exact)
    explicit = sampled.model_copy(
        update={
            "meanfield": sampled.meanfield.model_copy(update={"n_points": SAMPLED_DEFAULT_POINTS})
        }
    )
    assert meanfield_hash(explicit) == sampled_hash

    monkeypatch.setattr("fct.config.SAMPLED_DEFAULT_POINTS", SAMPLED_DEFAULT_POINTS + 1)
    assert meanfield_hash(sampled) != sampled_hash
    assert meanfield_hash(exact) == exact_hash


def test_hashing_a_sampled_config_does_not_resolve_the_points_against_P():
    """The default 100 exceeds the tiny preset's P = 32, which `points` refuses; a config that
    is only hashed or listed must not raise."""
    cfg = _solve_config("tiny")
    assert cfg.data.P < SAMPLED_DEFAULT_POINTS
    with pytest.raises(ValueError, match="exceed the dataset size"):
        cfg.meanfield.points(cfg.data.P, cfg.net.phi)
    assert len(meanfield_hash(cfg)) == 12


@pytest.mark.parametrize("name", preset_names())
def test_a_preset_pins_the_solve_subset_only_with_its_reason(name):
    """An exact linear solve takes every point by default and a sampled one SAMPLED_DEFAULT_POINTS;
    a preset that pins n_points says why in its description, naming the value it pins."""
    exp = preset(name)
    n = exp.meanfield.n_points
    if n is not None:
        assert f"n_points is {n}" in (exp.description or ""), (
            f"{name} pins n_points without a reason"
        )


def test_the_hash_is_the_same_for_the_same_axes_however_the_experiment_is_built():
    """`exp_hash` depends on what the axes set, not on how the experiment object was made."""
    built = with_axes(preset("tiny"), {"net.L": [1, 2]})
    rebuilt = type(built).model_validate_json(built.model_dump_json())
    assert exp_hash(built) == exp_hash(rebuilt)


def test_the_setting_record_stores_the_hash_under_exp_hash(tmp_path):
    exp = with_axes(preset("tiny"), {"net.L": [1, 2]})
    save_exp(exp, tmp_path)
    run_setting(exp, 0, tmp_path, log=lambda s: None)
    record = json.loads(next(tmp_path.glob("*/*/setting.json")).read_text())
    assert record["exp_hash"] == exp_hash(exp)
    assert "grid_hash" not in record


def test_a_shared_B_and_a_one_value_B_axis_hash_alike_but_name_different_directories():
    """Both spellings train the same networks, so train and solve hashes and Configs agree.
    The axis spelling puts `_B8` in the directory name and in `exp_hash`, so the experiments
    are different ones to `same_experiment` and the directories differ."""
    base = ExpConfig.model_validate({**preset("tiny").model_dump(), "B": 8})
    shared = with_axes(base, {"net.L": [1, 2]})
    axis = with_axes(preset("tiny"), {"net.B": [8], "net.L": [1, 2]})
    shared_configs = [setting_config(shared, s) for s in expand(shared)]
    axis_configs = [setting_config(axis, s) for s in expand(axis)]
    assert shared_configs == axis_configs
    assert [c.section_hash("data", "net", "train") for c in shared_configs] == [
        c.section_hash("data", "net", "train") for c in axis_configs
    ]
    assert [meanfield_hash(c) for c in shared_configs] == [meanfield_hash(c) for c in axis_configs]
    shared_paths = [s.relpath for s in expand(shared)]
    assert shared_paths != [s.relpath for s in expand(axis)]
    assert exp_hash(shared) != exp_hash(axis)
    assert not same_experiment(shared, axis)


# --- the linear teacher's map type (`data.teacher`) -----------------------------------------
HASHED_SECTIONS = [
    ("data",),
    ("data", "net", "train"),
    ("data", "net", "train", "meanfield"),
    ("data", "net", "train", "analysis"),
]


def _with_teacher(cfg: Config, teacher: str) -> Config:
    dump = cfg.model_dump()
    return Config.model_validate({**dump, "data": {**dump["data"], "teacher": teacher}})


def _data_hash_without_teacher(cfg: Config) -> str:
    """The data hash as computed before `teacher` existed: the canonical dump lacking the key
    and the later fields `orthonormal_scale` and `center`, each dropped while it is at its
    default (a centred Gaussian task still hashes its `center`)."""
    hashed = cfg.model_dump(include={"data", "dtype"})
    del hashed["data"]["teacher"]
    for field in ("orthonormal_scale", "center"):
        if hashed["data"][field] == DataConfig.model_fields[field].default:
            del hashed["data"][field]
    drop_omitted_at_default(cfg, hashed, keep=("teacher", "orthonormal_scale", "center"))
    return hashlib.sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()[:12]


@pytest.mark.parametrize("name", [*preset_names(), "legacy_config"])
def test_only_an_orthonormal_teacher_enters_the_data_hash(name):
    # Fails if section_hash keeps `teacher` for the Gaussian teacher, or drops it for the
    # orthonormal one (the linear-ring presets). The train, solve and result hashes that include
    # the data are guarded by the pins (preset_hashes.json, meanfield_hashes.json).
    if name == "legacy_config":
        configs = [load_config(LEGACY_CONFIG_FILE)]
    else:
        configs = [setting_config(preset(name), s) for s in expand(preset(name))]
    for cfg in configs:
        if cfg.data.teacher == "orthonormal":
            assert cfg.section_hash("data") != _data_hash_without_teacher(cfg)
            continue
        assert cfg.data.teacher == "gaussian"
        assert cfg.section_hash("data") == _data_hash_without_teacher(cfg)


@pytest.mark.parametrize("sections", HASHED_SECTIONS)
def test_an_orthonormal_teacher_moves_every_hash_that_holds_the_data(sections):
    cfg = load_config(LEGACY_CONFIG_FILE)
    assert _with_teacher(cfg, "orthonormal").section_hash(*sections) != cfg.section_hash(*sections)


def test_the_teacher_does_not_enter_hashes_without_the_data():
    cfg = load_config(LEGACY_CONFIG_FILE)
    ortho = _with_teacher(cfg, "orthonormal")
    for sections in [("net",), ("train",), ("meanfield",), ("net", "train")]:
        assert ortho.section_hash(*sections) == cfg.section_hash(*sections)
