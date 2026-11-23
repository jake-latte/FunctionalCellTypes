"""End-to-end tests of `python -m fct` on a tiny CPU config, calling `main` directly."""

import argparse
import io
import json
import shutil
import sys

import pytest
import torch

import fct.meanfield as mf
from fct.cli import build_parser, main
from fct.config import load_config, save_config
from fct.meanfield import SpatialPriorUnsupportedError
from fct.monitor import MIR_MONITOR_KEYS
from fct.spatial import SpatialConfig
from fct.train import MONITOR_EPOCH, MONITOR_PREFIX

# A linear network: the solve stage solves only phi = id (the others are deferred, see
# tests/test_linear_meanfield.py).
TINY = [
    "data.P=64", "data.D_in=8", "net.N=8", "net.L=2", "net.phi=id",
    "train.n_epochs=6", "train.save_int=3", "train.log_int=3",
    "meanfield.n_points=8", "meanfield.solver.n_chains=64", "meanfield.solver.n_outer=2",
    "meanfield.solver.n_inner_max=3", "meanfield.solver.warmup_trans=10",
    "meanfield.solver.n_init_samples=256",
    "meanfield.solver.save_int=1", "meanfield.solver.tilt_tripwire_resid=1e9", "analysis.n_grid=5", "analysis.n_components=3", "device=cpu",
]  # fmt: skip

FIGURES = ["learning", "representation", "neurons", "training", "solver", "kernels", "example"]


def _init(cache, *extra, force=False):
    args = ["init", str(cache), *(["--force"] if force else [])]
    for kv in [*TINY, *extra]:
        args += ["--set", kv]
    return main(args)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the whole workflow once; the tests below inspect the result."""
    cache = tmp_path_factory.mktemp("cache")
    codes = {"init": _init(cache)}
    for step in ("train", "solve", "plot", "plot-example"):
        codes[step] = main([step, str(cache)])
    return cache, codes


def test_full_workflow_creates_all_artefacts(pipeline):
    cache, codes = pipeline
    assert codes == {"init": 0, "train": 0, "solve": 0, "plot": 0, "plot-example": 0}
    for rel in ["data/dataset.pt", "train/final.pt", "meanfield/final.pt"]:
        assert (cache / rel).exists(), rel
    for name in FIGURES:
        assert (cache / "figures" / f"{name}.png").stat().st_size > 0, name


def test_train_twice_leaves_final_untouched(pipeline):
    cache, _ = pipeline
    final = cache / "train" / "final.pt"
    before, mtime = final.read_bytes(), final.stat().st_mtime_ns
    assert main(["train", str(cache)]) == 0
    assert final.read_bytes() == before and final.stat().st_mtime_ns == mtime


def test_init_refuses_overwrite_unless_forced(tmp_path):
    assert _init(tmp_path) == 0
    assert _init(tmp_path) == 1
    assert _init(tmp_path, "net.L=3") == 1
    assert main(["init", str(tmp_path), "--force", "--set", "net.L=3"]) == 0
    assert json.loads((tmp_path / "config.json").read_text())["net"]["L"] == 3


def test_init_applies_set_with_json_and_string_values(tmp_path):
    args = ["init", str(tmp_path), "--set", "net.L=2", "--set", "net.phi=tanh"]
    args += ["--set", "data.cov=[[1,0],[0,1]]", "--set", "data.d=2"]
    assert main(args) == 0
    written = json.loads((tmp_path / "config.json").read_text())
    assert written["net"]["L"] == 2 and written["net"]["phi"] == "tanh"
    assert written["data"]["cov"] == [[1, 0], [0, 1]]


def test_init_sets_solver_fields_in_their_group_and_rejects_them_flat(tmp_path, capsys):
    args = ["init", str(tmp_path), "--set", "meanfield.solver.sampler=importance"]
    assert main(args) == 0
    written = json.loads((tmp_path / "config.json").read_text())
    assert written["meanfield"]["solver"]["sampler"] == "importance"
    # Flat, the key would sit next to the dumped solver group: ambiguous, so refused by name.
    assert main(["init", str(tmp_path), "--force", "--set", "meanfield.n_chains=64"]) == 1
    assert "meanfield.solver" in capsys.readouterr().err


@pytest.mark.parametrize("key", ["net.bogus=1", "bogus.L=1", "net=3", "net.L.x=1"])
def test_init_rejects_bad_keys(tmp_path, capsys, key):
    assert main(["init", str(tmp_path), "--set", key]) == 1
    assert capsys.readouterr().err.strip()
    assert not (tmp_path / "config.json").exists()


def test_init_unknown_key_shows_pydantic_message(tmp_path, capsys):
    assert main(["init", str(tmp_path), "--set", "net.bogus=1"]) == 1
    assert "bogus" in capsys.readouterr().err


def test_set_without_equals_is_an_error(tmp_path, capsys):
    assert main(["init", str(tmp_path), "--set", "net.L"]) == 1
    assert "net.L" in capsys.readouterr().err


def test_missing_config_is_one_line_error(tmp_path, capsys):
    assert main(["train", str(tmp_path)]) == 1
    err = capsys.readouterr().err.strip()
    assert "config.json" in err and "\n" not in err


def test_plot_before_training_names_missing_file(tmp_path, capsys):
    _init(tmp_path)
    assert main(["plot", str(tmp_path)]) == 1
    assert "train/final.pt" in capsys.readouterr().err


def test_plot_solver_before_solving_names_missing_file(tmp_path, capsys):
    _init(tmp_path)
    assert main(["plot", str(tmp_path), "--which", "solver"]) == 1
    assert "meanfield/final.pt" in capsys.readouterr().err


def test_solve_before_training_fails_cleanly(tmp_path, capsys):
    _init(tmp_path)
    assert main(["solve", str(tmp_path)]) == 1
    assert "final.pt" in capsys.readouterr().err


def test_plot_all_skips_missing_meanfield(tmp_path, capsys):
    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["plot", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "skipped" in out and "meanfield/final.pt" in out
    assert (tmp_path / "figures" / "learning.png").exists()
    assert not (tmp_path / "figures" / "solver.png").exists()


def test_changed_config_gives_one_line_stale_error(tmp_path, capsys):
    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    path = tmp_path / "config.json"
    cfg = json.loads(path.read_text())
    cfg["train"]["lr"] = 0.5
    path.write_text(json.dumps(cfg))
    capsys.readouterr()
    assert main(["train", str(tmp_path)]) == 1
    assert capsys.readouterr().err.count("\n") == 1


def test_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("init", "train", "solve", "plot", "plot-example"):
        assert cmd in out


def test_main_line_buffers_stdout(monkeypatch):
    # Block-buffered stdout hides progress from `> log` and SLURM logs until the process ends.
    stream = io.TextIOWrapper(io.BytesIO())
    monkeypatch.setattr(sys, "stdout", stream)
    with pytest.raises(SystemExit):
        main(["--help"])
    assert stream.line_buffering


@pytest.mark.parametrize(
    "text, fragment",
    [("{not json", "config.json"), ('{"net": {"bogus": 1}}', "bogus")],
)
def test_bad_config_file_is_a_cli_error(tmp_path, capsys, text, fragment):
    (tmp_path / "config.json").write_text(text)
    assert main(["train", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and fragment in err
    assert "Traceback" not in err


def test_solve_with_too_many_points_is_a_cli_error(tmp_path, capsys):
    _init(tmp_path, "meanfield.n_points=100")
    assert main(["train", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["solve", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "n_points" in err and err.count("\n") == 1


def test_train_on_finished_cache_says_it_reused_the_model(tmp_path, capsys):
    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["train", str(tmp_path)]) == 0
    assert "train/final.pt" in capsys.readouterr().out


def test_force_init_warns_about_stale_artefacts(tmp_path, capsys):
    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    capsys.readouterr()
    assert main(["init", str(tmp_path), "--force"]) == 0
    assert "stale" in capsys.readouterr().out


def _trained_history(cache):
    return torch.load(cache / "train" / "final.pt", weights_only=True)["history"]


def test_train_records_the_monitor_only_when_asked(tmp_path):
    with_monitor, without = tmp_path / "with", tmp_path / "without"
    assert _init(with_monitor, "train.monitor_int=3", "train.monitor_bins=4") == 0
    assert _init(without) == 0
    for cache in (with_monitor, without):
        assert main(["train", str(cache)]) == 0
    hist = _trained_history(with_monitor)
    assert hist[MONITOR_EPOCH] == [0, 3, 6]  # n_epochs = 6: the last call is after the final step
    for key in MIR_MONITOR_KEYS:
        assert len(hist[f"{MONITOR_PREFIX}{key}"]) == 3
        assert all(len(layers) == 2 for layers in hist[f"{MONITOR_PREFIX}{key}"])  # net.L = 2
    assert not [k for k in _trained_history(without) if k.startswith(MONITOR_PREFIX)]


def _no_factors(*args):
    raise ValueError("the MIR monitor needs dataset.factors")


def test_finished_run_loads_without_building_the_monitor(tmp_path, monkeypatch):
    assert _init(tmp_path, "train.monitor_int=3") == 0
    assert main(["train", str(tmp_path)]) == 0
    monkeypatch.setattr("fct.cli.make_monitor", _no_factors)
    assert main(["train", str(tmp_path)]) == 0


def test_fresh_run_without_factors_fails_loudly(tmp_path, monkeypatch):
    assert _init(tmp_path, "train.monitor_int=3") == 0
    monkeypatch.setattr("fct.cli.make_monitor", _no_factors)
    with pytest.raises(ValueError, match="factors"):
        main(["train", str(tmp_path)])


def test_train_builds_the_monitor_of_monitor_kind(tmp_path):
    # the position task's factors are not latents z0..z{K-1}: the spectrum monitor refuses them
    assert _init(tmp_path, "train.monitor_int=3", "train.monitor_kind=spectrum") == 0
    with pytest.raises(ValueError, match="not a latent"):
        main(["train", str(tmp_path)])


def test_solve_and_plot_solver_default_to_rate_lambda_as_tilt(tmp_path):
    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    assert main(["solve", str(tmp_path)]) == 0
    assert main(["plot", str(tmp_path), "--which", "solver"]) == 0


def test_an_unconverged_solve_is_one_line_without_a_traceback(tmp_path, capsys, monkeypatch):
    def trip(*args, **kwargs):
        raise mf.UnconvergedSolveError("tilt tripwire: the test")

    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    monkeypatch.setattr(mf, "_solve_exact", trip)
    capsys.readouterr()
    assert main(["solve", str(tmp_path)]) == 1
    err = capsys.readouterr().err.strip()
    assert err == "error: tilt tripwire: the test"
    assert not (tmp_path / "meanfield" / "final.pt").exists()


def test_an_unhealthy_solve_is_one_line_without_a_traceback(tmp_path, capsys, monkeypatch):
    def escape(*args, **kwargs):
        raise mf.UnhealthySolveError("layer 0: h2/prior 3e+03")

    _init(tmp_path)
    assert main(["train", str(tmp_path)]) == 0
    monkeypatch.setattr(mf, "_solve_exact", escape)
    capsys.readouterr()
    assert main(["solve", str(tmp_path)]) == 1
    assert capsys.readouterr().err.strip() == "error: layer 0: h2/prior 3e+03"
    assert not (tmp_path / "meanfield" / "final.pt").exists()


def test_solve_and_plot_a_spatial_cache_of_a_linear_net(tmp_path):
    """The exact linear solve has the spatial prior: `solve` writes final.pt and `plot` draws the
    solved (plain) kernels beside the net's."""
    cache = tmp_path / "cache"
    assert _init(cache) == 0
    cfg = load_config(cache / "config.json")
    save_config(cfg.model_copy(update={"spatial": SpatialConfig()}), cache / "config.json")
    assert main(["train", str(cache)]) == 0
    assert main(["solve", str(cache)]) == 0
    assert (cache / "meanfield" / "final.pt").exists()
    assert main(["plot", str(cache), "--which", "kernels"]) == 0


def test_solve_on_a_nonlinear_spatial_cache_fails_with_one_line_and_writes_nothing(
    tmp_path, capsys
):
    cache = tmp_path / "cache"
    assert _init(cache, "net.phi=tanh") == 0
    cfg = load_config(cache / "config.json")
    save_config(cfg.model_copy(update={"spatial": SpatialConfig()}), cache / "config.json")
    capsys.readouterr()
    assert main(["solve", str(cache)]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "deferred" in err and "\n" not in err
    assert not (cache / "meanfield").exists()


def test_exp_run_stage_solve_maps_the_spatial_error_to_a_cli_error(tmp_path, monkeypatch, capsys):
    """run_setting is replaced by a stub that raises the solver's error, to test the mapping
    in cmd_exp_run alone (tests/test_exp_spatial.py runs a real spatial setting)."""
    from fct import cli

    def refuse(*args, **kwargs):
        raise SpatialPriorUnsupportedError("the sampled solver has no spatial prior")

    monkeypatch.setattr(cli, "run_setting", refuse)
    monkeypatch.setattr(cli, "_load_exp", lambda root: None)
    args = ["exp", "run", str(tmp_path), "--index", "0", "--stage", "solve"]
    assert main(args) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "no spatial prior" in err and "\n" not in err


def test_exp_run_all_settings_reports_the_spatial_error_without_a_traceback(
    tmp_path, monkeypatch, capsys
):
    """As above (run_setting is a stub), for `exp run` without --index, which goes through
    _run_all: the failure is one line per setting plus the summary, and no traceback."""
    from fct import cli

    def refuse(*args, **kwargs):
        raise SpatialPriorUnsupportedError("the sampled solver has no spatial prior")

    monkeypatch.setattr(cli, "run_setting", refuse)
    monkeypatch.setattr(cli, "_load_exp", lambda root: None)
    monkeypatch.setattr(cli, "expand", lambda exp: [0])
    assert main(["exp", "run", str(tmp_path), "--stage", "solve"]) == 1
    err = capsys.readouterr().err
    assert "no spatial prior" in err and "Traceback" not in err
    assert err.strip().splitlines()[-1].startswith("error: 1 of 1 settings failed")


# ---------------------------------------------------------------------------- vocabulary
def _help_texts(parser: argparse.ArgumentParser) -> list[str]:
    """The help text of `parser` and of every subcommand below it."""
    texts = [parser.format_help()]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                texts.extend(_help_texts(sub))
    return texts


def test_the_exp_help_uses_only_the_experiment_vocabulary():
    top = build_parser()
    exp_parser = next(
        a.choices["exp"] for a in top._actions if isinstance(a, argparse._SubParsersAction)
    )
    texts = _help_texts(exp_parser)
    assert len(texts) == 9  # exp and its eight actions
    assert not any("sweep" in t.lower() or "grid" in t.lower() for t in texts)


def test_there_is_no_sweep_command(capsys):
    with pytest.raises(SystemExit):
        main(["sweep", "count", "ROOT"])
    assert "invalid choice: 'sweep'" in capsys.readouterr().err


def test_a_cached_solve_without_a_known_history_is_one_line_for_solve_and_plot(
    pipeline, tmp_path, capsys
):
    cache, _ = pipeline
    copy = tmp_path / "cache"
    shutil.copytree(cache, copy)
    final = copy / "meanfield" / "final.pt"
    payload = torch.load(final, weights_only=True)
    payload["history"] = {"outer_step": [0]}
    torch.save(payload, final)
    for command in (["solve", str(copy)], ["plot", str(copy), "--which", "solver"]):
        capsys.readouterr()
        assert main(command) == 1
        err = capsys.readouterr().err.strip()
        assert err.startswith("error:") and "neither" in err and "\n" not in err
