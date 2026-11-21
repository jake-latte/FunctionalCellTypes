"""Solving the saddle points of an experiment's settings: the solver config in exp.json, the
per-stage status, and train-only / solve-only / train-then-solve runs on a tiny experiment (CPU)."""

import json

import numpy as np
import pytest
import torch

import fct.meanfield as mf
from fct.cache import StaleCacheError, cache_paths, save_artefact
from fct.cli import main
from fct.config import MeanFieldConfig, SolverConfig, load_config, save_config
from fct.exp import (
    ExpConfig,
    ExpError,
    expand,
    load_exp,
    preset,
    run_setting,
    save_exp,
    setting_config,
    setting_dir,
    setting_status,
    with_axes,
)
from fct.meanfield import InadequateSamplerError, load_meanfield, meanfield_hash
from tests.report_helpers import QUIET

# A solve of a few outer steps at ten points: seconds on a CPU.
# Three outer steps are far from converged; tilt_tripwire_resid switches that check off.
TINY_SOLVER = SolverConfig(
    n_chains=32, n_outer=3, save_int=1, log_int=1, warmup_trans=10, tilt_tripwire_resid=1e9
)
TINY_MEANFIELD = MeanFieldConfig(n_points=10, beta=1e3, solver=TINY_SOLVER)
# The width of the solved tiny settings: gamma = D_out / N = 8 / 32 = 1/4. At the tiny preset's
# own N = 8 (gamma = 1), with alpha = 1.6e-5 far below the kernels, the exact iteration's last
# layer contracts by about gamma per sweep (0.998 measured) and exceeds the sweep cap.
TINY_SOLVE_N = 32


def tiny_solved(meanfield: MeanFieldConfig = TINY_MEANFIELD) -> ExpConfig:
    """The tiny preset at TINY_SOLVE_N with the tiny solve."""
    return preset("tiny").model_copy(update={"meanfield": meanfield, "N": TINY_SOLVE_N})


@pytest.fixture
def small() -> ExpConfig:
    """Two linear settings (L = 1, 2; phi = id, the only activation solved) with the tiny
    solve."""
    base = tiny_solved()
    return with_axes(base, {"net.L": [1, 2], "net.phi": ["id"]})


def _with_beta(exp: ExpConfig, beta: float) -> ExpConfig:
    return exp.model_copy(update={"meanfield": exp.meanfield.model_copy(update={"beta": beta})})


def _dirs(root, exp, i):
    return cache_paths(setting_dir(root, expand(exp)[i]))


def _solve_hash(exp, i):
    return meanfield_hash(setting_config(exp, expand(exp)[i]))


def _record(exp, i):
    """The record (`fct.meanfield._config_provenance`) a solve of setting i writes, which the
    solve status checks after the hash."""
    return mf._config_provenance(setting_config(exp, expand(exp)[i]))


def _write_solved(root, exp, i, config_hash=None):
    """A minimal meanfield/final.pt carrying the solve hash of setting i (or `config_hash`), its
    record and the history of an exact linear solve."""
    history = {"outer_step": [0], "exact_resid": [np.zeros(1)]}
    save_artefact(
        _dirs(root, exp, i).meanfield / "final.pt",
        {"history": mf._history_to_lists(history)} | _record(exp, i),
        config_hash or _solve_hash(exp, i),
    )


def _status(root, exp, i, stage):
    return setting_status(root, exp, expand(exp)[i], stage)


class Interrupt(Exception):
    pass


# ---------------------------------------------------------------------------- config
def test_exp_config_carries_a_default_meanfield_and_a_legacy_file_loads(tmp_path):
    tree = preset("tiny").model_dump()
    del tree["meanfield"]  # an exp.json written before the solver was part of it
    (tmp_path / "exp.json").write_text(json.dumps(tree))
    assert load_exp(tmp_path).meanfield == MeanFieldConfig()


def test_meanfield_round_trips_through_exp_json(small, tmp_path):
    save_exp(small, tmp_path)
    assert load_exp(tmp_path).meanfield == TINY_MEANFIELD


def test_the_solver_config_reaches_every_setting_config(small):
    for setting in expand(small):
        assert setting_config(small, setting).meanfield == TINY_MEANFIELD


def test_the_meanfield_section_never_changes_training_hashes_or_directories():
    legacy = preset("tiny")
    changed = _with_beta(legacy, 2e3)
    assert expand(changed) == expand(legacy)
    for setting in expand(legacy):
        hashes = [
            setting_config(exp, setting).section_hash("data", "net", "train")
            for exp in (legacy, changed)
        ]
        assert hashes[0] == hashes[1]
    assert setting_config(legacy, expand(legacy)[0]).meanfield == legacy.meanfield


def test_rate_tilt_follows_the_library_default(small):
    assert setting_config(small, expand(small)[0]).meanfield.rate_tilt is None


# ---------------------------------------------------------------------------- status
def test_solve_status_done_partial_missing(small, tmp_path):
    _write_solved(tmp_path, small, 0)
    assert _status(tmp_path, small, 0, "solve") == "done"
    assert _status(tmp_path, small, 1, "solve") == "missing"
    ckpt_dir = _dirs(tmp_path, small, 1).meanfield
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "ckpt_00001.pt").touch()
    assert _status(tmp_path, small, 1, "solve") == "partial"


def test_solve_status_done_wins_over_leftover_checkpoint(small, tmp_path):
    _write_solved(tmp_path, small, 0)
    (_dirs(tmp_path, small, 0).meanfield / "ckpt_00001.pt").touch()
    assert _status(tmp_path, small, 0, "solve") == "done"


def test_solve_status_is_stale_for_a_foreign_hash_or_an_unreadable_file(small, tmp_path):
    _write_solved(tmp_path, small, 0, config_hash="not-this-config")
    assert _status(tmp_path, small, 0, "solve") == "stale"
    _write_solved(tmp_path, small, 1)
    assert _status(tmp_path, small, 1, "solve") == "done"
    (_dirs(tmp_path, small, 1).meanfield / "final.pt").write_bytes(b"truncated")
    assert _status(tmp_path, small, 1, "solve") == "stale"


def test_solve_status_is_stale_when_the_solver_or_the_training_config_changed(small, tmp_path):
    _write_solved(tmp_path, small, 0)
    assert _status(tmp_path, _with_beta(small, 2e3), 0, "solve") == "stale"
    assert _status(tmp_path, small.model_copy(update={"lr": small.lr * 2}), 0, "solve") == "stale"


def test_stages_are_independent_and_train_is_the_default(small, tmp_path):
    _write_solved(tmp_path, small, 0)
    setting = expand(small)[0]
    assert setting_status(tmp_path, small, setting) == "missing"
    assert setting_status(tmp_path, small, setting, "train") == "missing"
    assert setting_status(tmp_path, small, setting, "solve") == "done"


def test_an_unknown_stage_is_rejected(small, tmp_path):
    with pytest.raises(ValueError, match="stage"):
        setting_status(tmp_path, small, expand(small)[0], "plot")
    with pytest.raises(ValueError, match="stage"):
        run_setting(small, 0, tmp_path, stage="plot", **QUIET)


# ---------------------------------------------------------------------------- running
def test_train_only_leaves_no_meanfield_directory(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    assert _status(tmp_path, small, 0, "train") == "done"
    assert _status(tmp_path, small, 0, "solve") == "missing"
    assert not _dirs(tmp_path, small, 0).meanfield.exists()


def _history(root, exp, i):
    setting = expand(exp)[i]
    return load_meanfield(setting_dir(root, setting), setting_config(exp, setting), "cpu")[2]


def test_solve_only_runs_without_a_trained_net(small, tmp_path):
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert _status(tmp_path, small, 0, "solve") == "done"
    assert _status(tmp_path, small, 0, "train") == "missing"
    history = _history(tmp_path, small, 0)
    assert "align_net" not in history  # no net, so no net comparison
    assert len(history["train_mse_theory"]) == len(history["outer_step"]) >= 1


def test_train_then_solve_compares_with_the_trained_net(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert "align_net" in _history(tmp_path, small, 0)
    assert _status(tmp_path, small, 0, "train") == "done"
    assert _status(tmp_path, small, 0, "solve") == "done"


def test_solving_leaves_the_trained_net_untouched(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    final = _dirs(tmp_path, small, 0).train / "final.pt"
    before = (final.read_bytes(), final.stat().st_mtime_ns)
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert (final.read_bytes(), final.stat().st_mtime_ns) == before


def test_a_rerun_of_either_stage_is_a_no_op(small, tmp_path):
    for stage in ("train", "solve"):
        run_setting(small, 0, tmp_path, stage=stage, **QUIET)
    paths = _dirs(tmp_path, small, 0)
    finals = [paths.train / "final.pt", paths.meanfield / "final.pt"]
    before = [(f.read_bytes(), f.stat().st_mtime_ns) for f in finals]
    for stage in ("train", "solve"):
        lines: list[str] = []
        run_setting(small, 0, tmp_path, stage=stage, log=lines.append)
        assert any("already done" in line for line in lines)
    assert [(f.read_bytes(), f.stat().st_mtime_ns) for f in finals] == before


def test_an_interrupted_solve_reruns_to_the_uninterrupted_result(small, tmp_path):
    """The exact solve writes no checkpoints: an interrupted one leaves nothing and reruns."""
    run_setting(small, 0, tmp_path / "straight", stage="solve", **QUIET)

    def stop_at_the_first_sweep(line: str) -> None:
        if line.startswith("sweep 0"):
            raise Interrupt

    with pytest.raises(Interrupt):
        run_setting(small, 0, tmp_path / "broken", stage="solve", log=stop_at_the_first_sweep)
    assert _status(tmp_path / "broken", small, 0, "solve") == "missing"
    run_setting(small, 0, tmp_path / "broken", stage="solve", **QUIET)
    assert _status(tmp_path / "broken", small, 0, "solve") == "done"

    def phi(root):
        final = _dirs(root, small, 0).meanfield / "final.pt"
        return torch.load(final, weights_only=True)["Phi"]

    torch.testing.assert_close(phi(tmp_path / "broken"), phi(tmp_path / "straight"))


def test_a_solve_finished_under_another_solver_config_is_stale_and_refused(small, tmp_path):
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    changed = _with_beta(small, 2e3)
    assert _status(tmp_path, changed, 0, "solve") == "stale"
    with pytest.raises(StaleCacheError, match="meanfield"):
        run_setting(changed, 0, tmp_path, stage="solve", **QUIET)


def test_changing_the_solver_does_not_block_training_and_config_json_follows_it(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    changed = _with_beta(small, 2e3)
    run_setting(changed, 0, tmp_path, stage="solve", **QUIET)
    config_path = _dirs(tmp_path, small, 0).config
    assert load_config(config_path).meanfield.beta == 2e3
    assert _status(tmp_path, changed, 0, "train") == "done"


def test_solve_refuses_a_setting_whose_training_config_changed(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    changed = small.model_copy(update={"lr": small.lr * 2})
    with pytest.raises(ExpError, match="differs"):  # config.json belongs to the old training
        run_setting(changed, 0, tmp_path, stage="solve", **QUIET)


def test_an_inadequate_sampler_fails_the_setting_and_leaves_no_final(small, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise InadequateSamplerError("importance sampler inadequate at the test")

    monkeypatch.setattr(mf, "_solve_exact", fail)
    with pytest.raises(InadequateSamplerError, match="inadequate"):
        run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert not (_dirs(tmp_path, small, 0).meanfield / "final.pt").exists()


def test_a_solve_without_the_net_is_stale_once_the_net_is_trained_and_is_redone(small, tmp_path):
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert _status(tmp_path, small, 0, "solve") == "done"
    assert "align_net" not in _history(tmp_path, small, 0)
    run_setting(small, 0, tmp_path, **QUIET)  # train
    assert _status(tmp_path, small, 0, "solve") == "stale"
    lines: list[str] = []
    run_setting(small, 0, tmp_path, stage="solve", log=lines.append)
    assert any("solved without the net" in line for line in lines)
    assert _status(tmp_path, small, 0, "solve") == "done"
    assert "align_net" in _history(tmp_path, small, 0)
    lines.clear()
    run_setting(small, 0, tmp_path, stage="solve", log=lines.append)  # now a no-op
    assert any("already done" in line for line in lines)


def test_a_no_net_solve_of_another_config_is_stale_not_redone_when_the_net_is_trained(
    small, tmp_path
):
    run_setting(small, 0, tmp_path, **QUIET)  # train
    final = _dirs(tmp_path, small, 0).meanfield / "final.pt"
    save_artefact(final, {"x": 0, "net_Phi": None}, "otherhash")
    assert _status(tmp_path, small, 0, "solve") == "stale"
    with pytest.raises(StaleCacheError):
        run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert final.exists()


def test_an_unreadable_solve_with_a_trained_net_is_stale_with_one_line_in_the_cli(
    small, root, capsys
):
    _cli(capsys, "run", root, "--index", 0)  # train
    final = _dirs(root, small, 0).meanfield / "final.pt"
    final.parent.mkdir(parents=True)
    final.write_bytes(b"PK\x03\x04truncated")
    assert _status(root, small, 0, "solve") == "stale"
    with pytest.raises(StaleCacheError, match="unreadable"):
        run_setting(small, 0, root, stage="solve", **QUIET)
    code, _, err = _cli(capsys, "run", root, "--index", 0, "--stage", "solve")
    assert code == 1 and "Traceback" not in err
    assert final.exists()


def test_resuming_with_a_checkpoint_made_with_the_net_after_it_is_gone_is_refused(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)  # train
    _write_checkpoint(small, tmp_path, with_net=True)
    _dirs(tmp_path, small, 0).train.joinpath("final.pt").unlink()
    with pytest.raises(ExpError, match=r"with the trained net, but there is no trained net now"):
        run_setting(small, 0, tmp_path, stage="solve", **QUIET)


def test_a_solve_with_the_net_stays_done(small, tmp_path):
    run_setting(small, 0, tmp_path, **QUIET)
    run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert _status(tmp_path, small, 0, "solve") == "done"


def _write_checkpoint(small, root, with_net=False):
    """A sampled solve's checkpoint of setting 0, written with or without the net: only its
    net_Phi entry is read. The exact solve writes none, but one left by a sampled solve must
    still not be resumed against the other net situation."""
    net_Phi = torch.zeros(1, 2, 2) if with_net else None
    save_artefact(_dirs(root, small, 0).meanfield / "ckpt_00001.pt", {"net_Phi": net_Phi},
                  _solve_hash(small, 0))  # fmt: skip


def test_resuming_a_partial_solve_after_training_is_refused_with_an_exp_error(small, tmp_path):
    _write_checkpoint(small, tmp_path)
    run_setting(small, 0, tmp_path, **QUIET)  # train
    with pytest.raises(ExpError, match=r"ckpt_00001\.pt.*without the trained net.*delete"):
        run_setting(small, 0, tmp_path, stage="solve", **QUIET)
    assert not (_dirs(tmp_path, small, 0).meanfield / "final.pt").exists()


def test_cli_turns_the_partial_solve_mismatch_into_one_line(small, root, capsys):
    _write_checkpoint(small, root)
    _cli(capsys, "run", root, "--index", 0)  # train
    code, _, err = _cli(capsys, "run", root, "--index", 0, "--stage", "solve")
    assert code == 1
    assert "without the trained net" in err and "Traceback" not in err


def test_solving_more_points_than_the_data_has_is_an_exp_error_but_training_is_fine(
    small, tmp_path
):
    tree = small.model_dump()
    tree["meanfield"]["n_points"] = small.P + 1
    too_many = ExpConfig.model_validate(tree)  # loads: a train-only experiment never reads it
    with pytest.raises(ExpError, match="n_points"):
        run_setting(too_many, 0, tmp_path, stage="solve", **QUIET)
    run_setting(too_many, 0, tmp_path, **QUIET)


def test_config_json_is_written_atomically(small, tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    save_config(setting_config(small, expand(small)[0]), path)
    before = path.read_text()
    assert not (tmp_path / "config.json.tmp").exists()

    def fail(src, dst):
        raise OSError("interrupted")

    monkeypatch.setattr("fct.config.os.replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_config(setting_config(_with_beta(small, 2e3), expand(small)[0]), path)
    assert path.read_text() == before
    assert not (tmp_path / "config.json.tmp").exists()


# ---------------------------------------------------------------------------- CLI
def _cli(capsys, *args) -> tuple[int, str, str]:
    code = main(["exp", *map(str, args)])
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def root(small, tmp_path):
    save_exp(small, tmp_path)
    return tmp_path


def test_cli_status_and_run_take_a_stage(small, root, capsys):
    assert _cli(capsys, "run", root, "--index", 0, "--stage", "solve")[0] == 0
    _, solve_status, _ = _cli(capsys, "status", root, "--stage", "solve")
    assert solve_status.splitlines()[0].split()[:2] == ["0", "done"]
    assert "1 done, 0 partial, 1 missing, 0 stale" in solve_status
    _, train_status, _ = _cli(capsys, "status", root)  # default stage: train
    assert "0 done, 0 partial, 2 missing, 0 stale" in train_status
    assert _cli(capsys, "status", root, "--stage", "train")[1] == train_status


def test_cli_run_all_solves_every_setting(root, capsys):
    assert _cli(capsys, "run", root, "--stage", "solve")[0] == 0
    _, status, _ = _cli(capsys, "status", root, "--stage", "solve")
    assert "2 done, 0 partial, 0 missing, 0 stale" in status


def test_cli_rejects_an_unknown_stage(root, capsys):
    with pytest.raises(SystemExit):
        main(["exp", "status", str(root), "--stage", "plot"])
    capsys.readouterr()


def test_cli_inadequate_sampler_exits_nonzero_with_a_message(small, root, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise InadequateSamplerError("the prior proposal is inadequate here")

    monkeypatch.setattr(mf, "_solve_exact", fail)
    code, _, err = _cli(capsys, "run", root, "--index", 0, "--stage", "solve")
    assert code == 1
    assert "inadequate" in err and "Traceback" not in err
    assert not (_dirs(root, small, 0).meanfield / "final.pt").exists()


def test_cli_tripped_tilt_tripwire_exits_nonzero_with_one_line(small, root, capsys, monkeypatch):
    def trip(*args, **kwargs):
        raise mf.UnconvergedSolveError("tilt tripwire: the test")

    monkeypatch.setattr(mf, "_solve_exact", trip)
    code, _, err = _cli(capsys, "run", root, "--index", 0, "--stage", "solve")
    assert code == 1
    assert "tilt tripwire" in err and "Traceback" not in err
    code, _, err = _cli(capsys, "run", root, "--stage", "solve")
    assert code == 1
    assert "setting 0 failed: UnconvergedSolveError" in err and "Traceback" not in err


def test_cli_run_all_reports_an_inadequate_setting_and_continues(small, root, capsys, monkeypatch):
    real = mf._solve_exact
    calls = []

    def fail_first_call(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise InadequateSamplerError("inadequate once")
        return real(*args, **kwargs)

    monkeypatch.setattr(mf, "_solve_exact", fail_first_call)
    code, _, err = _cli(capsys, "run", root, "--stage", "solve")
    assert code == 1
    assert "setting 0 failed: InadequateSamplerError" in err
    assert _status(root, small, 1, "solve") == "done"


def test_list_and_count_are_unchanged_by_the_solver_section(small, root, capsys):
    assert _cli(capsys, "count", root)[1].strip() == "2"
    names = [line.split()[1] for line in _cli(capsys, "list", root)[1].splitlines()]
    assert names == [str(setting_dir(root, s).relative_to(root)) for s in expand(small)]


def test_cli_init_sets_the_solver_by_dotted_key(tmp_path, capsys):
    _cli(
        capsys, "init", tmp_path, "--preset", "tiny",
        "--set", "meanfield.n_points=7", "--set", "meanfield.solver.sampler=importance",
    )  # fmt: skip
    meanfield = load_exp(tmp_path).meanfield
    assert meanfield.n_points == 7 and meanfield.solver.sampler == "importance"


# ---------------------------------------------------------------------------- unhealthy cache
def _write_solved_with_history(root, exp, i, history, **record_changes):
    """final.pt of setting i with its hash, its record (changed by `record_changes`) and
    `history`."""
    save_artefact(
        _dirs(root, exp, i).meanfield / "final.pt",
        {"history": mf._history_to_lists(history)} | _record(exp, i) | record_changes,
        _solve_hash(exp, i),
    )


def test_a_wrong_record_is_stale_before_an_unhealthy_history_is_audited(small, tmp_path):
    """The order is hash, record, audit: a solve of another gamma is stale whatever its health."""
    save_exp(small, tmp_path)
    _write_solved_with_history(tmp_path, small, 0, _sampled_history(3e3), gamma=0.999)
    assert _status(tmp_path, small, 0, "solve") == "stale"
    s = expand(small)[0]
    with pytest.raises(StaleCacheError, match="gamma") as loaded:
        load_meanfield(setting_dir(tmp_path, s), setting_config(small, s), "cpu")
    assert not isinstance(loaded.value, mf.UnhealthyCacheError)
    with pytest.raises(StaleCacheError) as run:
        run_setting(small, 0, tmp_path, log=QUIET, stage="solve")
    assert not isinstance(run.value, mf.UnhealthyCacheError)


def test_a_netless_solve_with_a_wrong_record_is_refused_not_redone_once_the_net_exists(
    small, tmp_path
):
    """Only a solve of the current config and action is redone with the net; one with another
    record is stale, as its status says, and is left in place."""
    save_exp(small, tmp_path)
    history = {"outer_step": [0], "exact_resid": [np.zeros(1)]}
    _write_solved_with_history(tmp_path, small, 0, history, gamma=0.999, net_Phi=None)
    train_final = _dirs(tmp_path, small, 0).train / "final.pt"
    train_final.parent.mkdir(parents=True)
    train_final.touch()  # a trained net exists
    assert _status(tmp_path, small, 0, "solve") == "stale"
    lines = []
    with pytest.raises(StaleCacheError):
        run_setting(small, 0, tmp_path, log=lines.append, stage="solve")
    assert not [line for line in lines if "solved without the net" in line]
    assert (_dirs(tmp_path, small, 0).meanfield / "final.pt").exists()


def _sampled_history(h2):
    """One outer step, two layers, every column the audit reads."""
    zeros = np.zeros(2)
    return {
        "outer_step": [0],
        "hmc_h2_ratio": [np.array([1.0, h2])],
        "hmc_div": [zeros],
        "hmc_reset": [zeros],
        "hmc_ess_frac": [zeros + 0.5],
    }


def test_solve_status_is_unhealthy_for_a_done_solve_that_fails_the_health_checks(small, tmp_path):
    _write_solved_with_history(tmp_path, small, 0, _sampled_history(3e3))
    _write_solved_with_history(tmp_path, small, 1, _sampled_history(1.0))
    assert _status(tmp_path, small, 0, "solve") == "unhealthy"
    assert _status(tmp_path, small, 1, "solve") == "done"


def test_run_setting_refuses_an_unhealthy_solve_naming_the_step(small, tmp_path):
    save_exp(small, tmp_path)
    _write_solved_with_history(tmp_path, small, 0, _sampled_history(3e3))
    with pytest.raises(
        mf.UnhealthyCacheError, match=r"(?s)setting 0.*outer step 0, layer 1.*3e\+03"
    ):
        run_setting(small, 0, tmp_path, log=QUIET, stage="solve")


def test_cli_status_counts_unhealthy_solves_on_their_own(small, root, capsys):
    _write_solved_with_history(root, small, 0, _sampled_history(3e3))
    _, out, _ = _cli(capsys, "status", root, "--stage", "solve")
    assert out.splitlines()[0].split()[:2] == ["0", "unhealthy"]
    assert "0 done, 0 partial, 1 missing, 0 stale, 1 unhealthy" in out


def test_cli_run_of_an_unhealthy_solve_is_one_line_without_a_traceback(small, root, capsys):
    _write_solved_with_history(root, small, 0, _sampled_history(3e3))
    code, _, err = _cli(capsys, "run", root, "--index", 0, "--stage", "solve")
    assert code == 1 and "outer step 0, layer 1" in err and "Traceback" not in err


def test_a_done_solve_missing_an_audited_column_stays_done(small, tmp_path):
    history = _sampled_history(1.0)
    del history["hmc_h2_ratio"]
    _write_solved_with_history(tmp_path, small, 0, history)
    assert _status(tmp_path, small, 0, "solve") == "done"


def test_a_history_of_no_known_solver_is_malformed_not_stale(small, tmp_path):
    save_exp(small, tmp_path)
    _write_solved_with_history(tmp_path, small, 0, {"outer_step": [0]})
    assert _status(tmp_path, small, 0, "solve") == "malformed"
    with pytest.raises(ExpError, match=r"neither") as err:
        run_setting(small, 0, tmp_path, log=QUIET, stage="solve")
    assert "different config" not in str(err.value)


def test_cli_status_counts_malformed_solves_on_their_own(small, root, capsys):
    _write_solved_with_history(root, small, 0, {"outer_step": [0]})
    _, out, _ = _cli(capsys, "status", root, "--stage", "solve")
    assert out.splitlines()[0].split()[:2] == ["0", "malformed"]
    assert "0 done, 0 partial, 1 missing, 0 stale, 1 malformed" in out


def test_the_solve_status_reads_each_final_once(small, tmp_path, monkeypatch):
    save_artefact(
        _dirs(tmp_path, small, 0).meanfield / "final.pt",
        {"history": mf._history_to_lists(_sampled_history(1.0)), "net_Phi": torch.zeros(1)}
        | _record(small, 0),
        _solve_hash(exp=small, i=0),
    )
    train_final = _dirs(tmp_path, small, 0).train / "final.pt"
    train_final.parent.mkdir(parents=True)
    train_final.touch()  # a trained net exists, so the solve is checked for having used it
    reads = []
    real_load = torch.load

    def counting_load(path, *args, **kwargs):
        reads.append(str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", counting_load)
    assert _status(tmp_path, small, 0, "solve") == "done"
    assert sum(path.endswith("meanfield/final.pt") for path in reads) == 1


def test_a_final_without_a_history_is_malformed(small, tmp_path):
    payload = {"x": 0} | _record(small, 0)
    save_artefact(_dirs(tmp_path, small, 0).meanfield / "final.pt", payload, _solve_hash(small, 0))
    assert _status(tmp_path, small, 0, "solve") == "malformed"


def test_run_setting_reads_the_solve_once_for_its_refusal(small, tmp_path, monkeypatch):
    save_exp(small, tmp_path)
    _write_solved_with_history(tmp_path, small, 0, _sampled_history(3e3))
    reads = []
    real_load = torch.load

    def counting_load(path, *args, **kwargs):
        reads.append(str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", counting_load)
    with pytest.raises(mf.UnhealthyCacheError, match="outer step 0, layer 1"):
        run_setting(small, 0, tmp_path, log=QUIET, stage="solve")
    assert sum(path.endswith("meanfield/final.pt") for path in reads) == 1
