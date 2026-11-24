"""A setting whose spatial mean-field solve reaches no saddle point from the prior by its damping
back-off is a result of the solve stage, recorded in meanfield/no_saddle.json, not an error to
retry. The record claims no more than that: a warm start or a continuation may reach a saddle, so
it says how the saddle was looked for (solver settings, cold start, reach version).

"No saddle reached" is a spatial exact solve that fails at every one of the back-off's dampings,
after accepting some sweeps, with one of the kinds the back-off retries
(`fct.meanfield.NO_SADDLE_REASONS`: the non-normalisable window, the damping floor, a rising
residual). Everything else stays an error and records nothing: the sweep cap, a non-finite
residual, a prior that is not normalisable, a back-off cut short by linear_eta_min, an attempt that
accepted no sweep, and any failure of the isotropic solve.

The failing case is the shrunk phase_transition setting at L = 2 (`phase_exp`), which W4 found
reaches no saddle at the preset's beta; its L = 1 setting solves. The record's margins
are checked against a direct back-off of `config_linear_problem` (`backed_off` with
`lin.saddle_margins` of the last accepted sweep), not against the wiring under test.
"""

import json
import math
import pickle
import subprocess
import warnings

import pytest
import torch

import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct import no_saddle as ns
from fct import ring_view
from fct.cache import StaleCacheError
from fct.cli import main
from fct.config import EXACT_LINEAR_FIELDS, SPATIAL_MEANFIELD_VERSION
from fct.data import make_dataset
from fct.exp import (
    expand,
    extend_experiment,
    load_exp,
    run_setting,
    save_exp,
    setting_config,
    setting_dir,
    setting_status,
    with_axes,
)
from fct.meanfield import (
    NO_SADDLE_FILE,
    NoSaddleError,
    UnconvergedSolveError,
    load_meanfield,
    load_spatial_meanfield,
    load_theory_meanfield,
    theory_hash,
)
from fct.train import with_ensemble_size
from tests.test_exp_theory_solve import phase_exp, ring_exp
from tests.test_meanfield_spatial import run, wide_config_and_inputs, with_linear

WINDOW = lin.IterationFailure.NOT_NORMALISABLE_WINDOW
OUTCOME = ns.NO_SADDLE_OUTCOME
ALL_DAMPINGS = [1.0, 0.5, 0.25, 0.125, 0.0625]


def silent(_msg):
    pass


def record_path(root, exp, index):
    return setting_dir(root, expand(exp)[index]) / "meanfield" / NO_SADDLE_FILE


def final_path(root, exp, index):
    return setting_dir(root, expand(exp)[index]) / "meanfield" / "final.pt"


def solve_all(root, *extra) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return main(["exp", "run", str(root), "--stage", "solve", *extra])


def direct_failure(cfg):
    """The kind, dampings, sweeps and per-layer margins of a direct back-off of the setting's
    problem: the reference the record is checked against."""
    cfg = with_ensemble_size(cfg, 1)
    dataset = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    problem, settings = mf.config_linear_problem(cfg, dataset)
    last: list[lin.Sweep] = []

    def attempt(damped):
        last.clear()
        return lin.solve_linear(problem, damped, lambda _k, sweep: last.append(sweep))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(lin.LinearIterationError) as err:
            mf.backed_off(settings, attempt, silent)
    margins = lin.saddle_margins(problem, last[-1].point)
    return err.value.reason, list(err.value.dampings), len(last), margins


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """The shrunk phase_transition ensemble (B = 8, L in [1, 2]) after one solve stage."""
    root = tmp_path_factory.mktemp("no_saddle")
    phase_exp(root)
    assert solve_all(root) == 0
    return root


def read_record(root, index=1) -> dict:
    return json.loads(record_path(root, load_exp(root), index).read_text())


# ------------------------------------------------------------------ the record
def test_a_setting_without_a_saddle_is_recorded_and_the_run_succeeds(recorded):
    exp = load_exp(recorded)
    assert all(setting_config(exp, s).net.B > 1 for s in expand(exp))
    assert final_path(recorded, exp, 0).exists()  # L = 1 solves
    assert not record_path(recorded, exp, 0).exists()
    assert not final_path(recorded, exp, 1).exists()
    record = read_record(recorded)
    cfg = setting_config(exp, expand(exp)[1])
    kind, dampings, sweeps, margins = direct_failure(cfg)
    assert kind is WINDOW  # the precondition: a kind that means no saddle
    assert (
        record["outcome"] == OUTCOME == "no saddle reached from the prior by the damping back-off"
    )
    assert record["kind"] == WINDOW.name
    assert record["dampings"] == dampings == ALL_DAMPINGS
    assert record["sweeps"] == sweeps
    assert record["margins"] == pytest.approx(list(margins), rel=1e-10, abs=1e-12)
    assert record["min_margin"] == min(record["margins"]) < 0
    assert record["spatial_version"] == SPATIAL_MEANFIELD_VERSION
    assert "code_version" in record
    assert record["config_hash"] == theory_hash(cfg)
    assert mf.record_matches(record, cfg)  # the same record a final.pt carries
    assert record["reach_version"] == ns.NO_SADDLE_REACH_VERSION
    assert record["start"] == "prior (cold)"
    assert record["solver"] == cfg.meanfield.solver.model_dump(
        mode="json", include=set(EXACT_LINEAR_FIELDS)
    )


def test_the_run_says_so_in_one_line_without_an_error(tmp_path, capsys):
    phase_exp(tmp_path)
    capsys.readouterr()
    assert solve_all(tmp_path) == 0
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err and "failed" not in captured.err
    notes = [line for line in captured.out.splitlines() if line.startswith("setting 1: " + OUTCOME)]
    assert len(notes) == 1
    assert WINDOW.name in notes[0] and str(record_path(tmp_path, load_exp(tmp_path), 1)) in notes[0]


def test_one_index_exits_0_too(tmp_path):
    phase_exp(tmp_path)
    assert solve_all(tmp_path, "--index", "1") == 0
    assert record_path(tmp_path, load_exp(tmp_path), 1).exists()


# ------------------------------------------------------------------ status, skip, retry
def test_status_shows_no_saddle_as_its_own_state(recorded, capsys):
    exp = load_exp(recorded)
    statuses = [setting_status(recorded, exp, s, "solve") for s in expand(exp)]
    assert statuses == ["done", "no-saddle"]
    capsys.readouterr()
    assert main(["exp", "status", str(recorded), "--stage", "solve"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[1] for line in lines[:2]] == ["done", "no-saddle"]
    assert "1 done, 0 partial, 0 missing, 0 stale, 1 no-saddle" in lines


def test_a_rerun_skips_a_recorded_setting_with_a_note(recorded, capsys):
    path = record_path(recorded, load_exp(recorded), 1)
    stamp = path.stat().st_mtime_ns
    capsys.readouterr()
    assert solve_all(recorded) == 0
    out = capsys.readouterr().out
    assert "halving linear_eta" not in out  # nothing solved
    skipped = [line for line in out.splitlines() if line.startswith("setting 1:")]
    assert len(skipped) == 1
    assert OUTCOME in skipped[0] and "--retry-no-saddle" in skipped[0]
    assert path.stat().st_mtime_ns == stamp


def test_retry_solves_a_recorded_setting_again(tmp_path, capsys):
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    path = record_path(tmp_path, exp, 1)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"sweeps": -1}))
    capsys.readouterr()
    assert solve_all(tmp_path, "--retry-no-saddle") == 0
    out = capsys.readouterr().out
    assert "halving linear_eta" in out  # solved again, and still no saddle
    assert json.loads(path.read_text())["sweeps"] == 50  # the record is the new outcome's
    assert "already done (solve)" in out  # the solved setting is not redone


def test_a_retry_that_solves_replaces_the_record_with_the_solve(tmp_path):
    """A record of the solvable L = 1 setting (made by hand, under its own key) is skipped; a retry
    solves it, writes final.pt and removes the record."""
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    record = read_record(tmp_path) | {
        "config_hash": theory_hash(setting_config(exp, expand(exp)[0]))
    }
    final_path(tmp_path, exp, 0).unlink()
    record_path(tmp_path, exp, 0).write_text(json.dumps(record))
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "no-saddle"
    run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    assert not final_path(tmp_path, exp, 0).exists()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_setting(exp, 0, tmp_path, log=silent, stage="solve", retry_no_saddle=True)
    assert final_path(tmp_path, exp, 0).exists()
    assert not record_path(tmp_path, exp, 0).exists()
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "done"


def test_a_record_of_another_config_is_stale(tmp_path):
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    path = record_path(tmp_path, exp, 1)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"config_hash": "another"}))
    setting = expand(exp)[1]
    assert setting_status(tmp_path, exp, setting, "solve") == "stale"
    with pytest.raises(StaleCacheError, match=f"{NO_SADDLE_FILE} .*Delete that file"):
        run_setting(exp, 1, tmp_path, log=silent, stage="solve")
    with pytest.raises(StaleCacheError, match=NO_SADDLE_FILE):
        load_theory_meanfield(setting_dir(tmp_path, setting), setting_config(exp, setting), "cpu")


def test_growing_the_ensemble_keeps_the_record(tmp_path):
    phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    extended = extend_experiment(tmp_path, 2)
    assert setting_status(tmp_path, extended, expand(extended)[1], "solve") == "no-saddle"


# ------------------------------------------------------------------ the loaders
def test_the_loaders_raise_no_saddle_with_the_record(recorded):
    exp = load_exp(recorded)
    setting = expand(exp)[1]
    cfg, directory = setting_config(exp, setting), setting_dir(recorded, setting)
    record = read_record(recorded)
    with pytest.raises(NoSaddleError) as err:
        load_theory_meanfield(directory, cfg, "cpu")
    assert err.value.record == record
    assert isinstance(err.value, UnconvergedSolveError)
    assert OUTCOME in str(err.value) and "solve the theory first" not in str(err.value)
    one = with_ensemble_size(cfg, 1)  # the single network of the same theory
    for loader in (load_meanfield, load_spatial_meanfield):
        with pytest.raises(NoSaddleError) as err:
            loader(directory, one, "cpu")
        assert err.value.record == record
    assert mf.current_no_saddle(directory, cfg) == record


def test_the_error_survives_a_pickle(recorded):
    err = NoSaddleError(OUTCOME, read_record(recorded))
    again = pickle.loads(pickle.dumps(err))
    assert str(again) == str(err) and again.record == err.record


def test_the_ring_view_says_no_saddle_instead_of_the_solve_advice(tmp_path, recorded):
    """A ring setting given a record (by hand, under its own key and record) has no theory: the
    view's loader raises NoSaddleError and its table says so instead of naming the solve."""
    exp = ring_exp()
    save_exp(exp, tmp_path)
    (run_, *_) = ring_view.load_ring_settings(tmp_path)
    cfg = setting_config(exp, run_.chosen.setting)
    record = read_record(recorded) | mf._config_provenance(cfg) | {"config_hash": theory_hash(cfg)}
    path = mf.no_saddle_path(run_.chosen.directory)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record))
    with pytest.raises(NoSaddleError):
        ring_view.load_ring_theory(run_)
    section = ring_view.theory_section(run_, None)
    assert OUTCOME in section
    assert WINDOW.name in section and "exp run" not in section


# ------------------------------------------------------------------ what is not recorded
def test_the_sweep_cap_is_an_error_and_records_nothing(tmp_path, capsys):
    exp = phase_exp(tmp_path)
    solver = exp.meanfield.solver.model_copy(update={"linear_max_sweeps": 3})
    exp = exp.model_copy(update={"meanfield": exp.meanfield.model_copy(update={"solver": solver})})
    save_exp(exp, tmp_path)
    capsys.readouterr()
    assert solve_all(tmp_path, "--index", "0") == 1
    assert "sweep cap" in capsys.readouterr().err
    assert not record_path(tmp_path, exp, 0).exists()
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "missing"


def test_the_sweep_cap_of_run_meanfield_is_not_no_saddle(tmp_path, monkeypatch):
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_max_sweeps=3)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    with pytest.warns(lin.ReferenceSolveFailedWarning), pytest.raises(UnconvergedSolveError) as err:
        run(cfg, ds, tmp_path)
    assert not isinstance(err.value, NoSaddleError)
    assert not (tmp_path / "meanfield" / NO_SADDLE_FILE).exists()


def test_a_prior_that_is_not_normalisable_records_nothing(tmp_path, monkeypatch):
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)

    def not_normalisable(_prob):
        raise lin.LinearIterationError(
            "the prior is not normalisable", lin.IterationFailure.PRIOR_NOT_NORMALISABLE
        )

    monkeypatch.setattr(lin, "_start", not_normalisable)
    with pytest.warns(lin.ReferenceSolveFailedWarning), pytest.raises(UnconvergedSolveError) as err:
        run(cfg, ds, tmp_path)
    assert not isinstance(err.value, NoSaddleError)
    assert not (tmp_path / "meanfield" / NO_SADDLE_FILE).exists()


def test_the_no_saddle_kinds_are_the_retried_kinds():
    assert (
        mf.NO_SADDLE_REASONS
        == mf.SPATIAL_RETRY_REASONS
        == {
            WINDOW,
            lin.IterationFailure.DAMPING_FLOOR,
            lin.IterationFailure.RESIDUAL_ROSE,
        }
    )


# ------------------------------------------------------------------ one network (B = 1)
def test_a_single_network_records_no_saddle_and_keeps_it_once_trained(tmp_path, capsys):
    """B = 1, trained: the solve with the net records no saddle under meanfield_hash (= the
    theory key); training does not make the record stale; `fct solve` on the setting's
    directory reports the record in one line and exits 0."""
    base = phase_exp(tmp_path).model_copy(
        update={"B": 1, "n_epochs": 20, "log_int": 10, "save_int": 10, "monitor_int": 10}
    )
    exp = with_axes(base, {"spatial.d": [2], "spatial.lambda_max": [0.5], "net.L": [2]})
    save_exp(exp, tmp_path)
    setting = expand(exp)[0]
    cfg, directory = setting_config(exp, setting), setting_dir(tmp_path, setting)
    run_setting(exp, 0, tmp_path, log=silent)  # train the one network
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    record = json.loads(record_path(tmp_path, exp, 0).read_text())
    assert record["config_hash"] == mf.meanfield_hash(cfg) == theory_hash(cfg)
    assert setting_status(tmp_path, exp, setting, "solve") == "no-saddle"
    with pytest.raises(NoSaddleError):
        load_meanfield(directory, cfg, "cpu")
    capsys.readouterr()
    assert main(["solve", str(directory)]) == 0
    out = capsys.readouterr().out
    assert OUTCOME in out and "--retry-no-saddle" in out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["solve", str(directory), "--retry-no-saddle"]) == 0
    assert "halving linear_eta" in capsys.readouterr().out


def test_a_single_untrained_network_records_no_saddle(tmp_path):
    exp = phase_exp(tmp_path).model_copy(update={"B": 1})
    save_exp(exp, tmp_path)
    assert solve_all(tmp_path) == 0
    assert [setting_status(tmp_path, exp, s, "solve") for s in expand(exp)] == [
        "done",
        "no-saddle",
    ]


# ------------------------------------------------------------------ what is reached, and how far
def test_a_back_off_cut_short_by_eta_min_records_nothing(tmp_path, monkeypatch):
    """The reviewer's false positive: linear_eta_min = 0.5 leaves the back-off two dampings, which
    stop at the floor before any sweep is accepted, although the full back-off converges."""
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    run(cfg, ds, tmp_path / "full")  # the default back-off reaches the saddle
    short = with_linear(cfg, linear_eta_min=0.5)
    assert mf.spatial_dampings(mf._iteration_settings(short.meanfield.solver)) == [1.0, 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UnconvergedSolveError, match="tried 2 of its 5 dampings") as err:
            run(short, ds, tmp_path / "short")
    assert not isinstance(err.value, NoSaddleError)
    assert not (tmp_path / "short" / "meanfield" / NO_SADDLE_FILE).exists()


def failing_after(reason, n_sweeps: int):
    """A `lin.solve_linear` that runs the real iteration but raises `reason` once `n_sweeps`
    sweeps have been accepted (at once for 0): a failure of that kind at every damping."""
    real = lin.solve_linear

    def solve_linear(problem, settings, on_sweep=None, reference=None):
        if n_sweeps == 0:
            raise lin.LinearIterationError("made to fail", reason)

        def counted(k, sweep):
            on_sweep(k, sweep)
            if k + 1 == n_sweeps:
                raise lin.LinearIterationError("made to fail", reason)

        return real(problem, settings, counted, reference)

    return solve_linear


def test_an_attempt_that_accepted_no_sweep_records_nothing(tmp_path, monkeypatch):
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    monkeypatch.setattr(lin, "solve_linear", failing_after(WINDOW, 0))
    with pytest.raises(UnconvergedSolveError, match="accepted no sweep") as err:
        run(cfg, ds, tmp_path)
    assert not isinstance(err.value, NoSaddleError)
    assert "tried linear_eta 1, 0.5, 0.25, 0.125, 0.0625" in str(err.value)
    assert not (tmp_path / "meanfield" / NO_SADDLE_FILE).exists()


@pytest.mark.parametrize(
    "reason", [lin.IterationFailure.DAMPING_FLOOR, lin.IterationFailure.RESIDUAL_ROSE]
)
def test_the_damping_floor_and_a_rising_residual_are_recorded(reason, tmp_path, monkeypatch):
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    monkeypatch.setattr(lin, "solve_linear", failing_after(reason, 2))
    with pytest.raises(NoSaddleError) as err:
        run(cfg, ds, tmp_path)
    record = json.loads((tmp_path / "meanfield" / NO_SADDLE_FILE).read_text())
    assert record == err.value.record
    assert record["kind"] == reason.name and record["sweeps"] == 2
    assert record["dampings"] == ALL_DAMPINGS and len(record["margins"]) == 1


def test_a_failed_isotropic_solve_records_nothing(tmp_path, monkeypatch):
    """The isotropic solve does not back off, so even a window failure is not a finding."""
    cfg, ds, *_ = wide_config_and_inputs(N=8)
    cfg = cfg.model_copy(update={"spatial": None})
    monkeypatch.setattr(lin, "solve_linear", failing_after(WINDOW, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UnconvergedSolveError) as err:
            run(cfg, ds, tmp_path)
    assert not isinstance(err.value, NoSaddleError)
    assert not (tmp_path / "meanfield" / NO_SADDLE_FILE).exists()


# ------------------------------------------------------------------ the solver's reach version
def test_a_record_of_another_reach_version_is_stale_and_solved_again(tmp_path, capsys):
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    setting = expand(exp)[1]
    cfg, directory = setting_config(exp, setting), setting_dir(tmp_path, setting)
    path = record_path(tmp_path, exp, 1)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"reach_version": 0}))
    assert setting_status(tmp_path, exp, setting, "solve") == "stale"
    assert mf.no_saddle_state(directory, cfg) == "outdated"
    with pytest.raises(StaleCacheError, match="reach version"):
        load_theory_meanfield(directory, cfg, "cpu")
    capsys.readouterr()
    assert solve_all(tmp_path, "--index", "1") == 0
    out = capsys.readouterr().out
    assert "older solver; solving again" in out and "halving linear_eta" in out
    assert read_record(tmp_path)["reach_version"] == ns.NO_SADDLE_REACH_VERSION
    assert setting_status(tmp_path, exp, setting, "solve") == "no-saddle"


# ------------------------------------------------------------------ leftovers and retries
def test_a_record_beside_a_final_pt_is_ignored_and_removed(tmp_path):
    """The solve removes its record before it solves, so a record beside a final.pt comes only
    from older code, a hand-made file or a concurrent writer: the final.pt is the result for the
    status and the loaders, and the solve's cached path removes the record."""
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    setting = expand(exp)[0]
    cfg, directory = setting_config(exp, setting), setting_dir(tmp_path, setting)
    leftover = read_record(tmp_path) | {"config_hash": theory_hash(cfg)}
    record_path(tmp_path, exp, 0).write_text(json.dumps(leftover))
    assert setting_status(tmp_path, exp, setting, "solve") == "done"
    load_theory_meanfield(directory, cfg, "cpu")
    dataset = make_dataset(cfg.data, torch.device("cpu"), torch.float64)
    mf.run_theory_meanfield(cfg, dataset, directory, log=silent)
    assert not record_path(tmp_path, exp, 0).exists()


def test_the_ring_view_ignores_a_record_beside_a_final_pt(tmp_path, recorded):
    exp = ring_exp()
    save_exp(exp, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_setting(exp, 0, tmp_path, log=silent, stage="solve")
    (run_, *_) = ring_view.load_ring_settings(tmp_path)
    cfg = setting_config(exp, run_.chosen.setting)
    record = read_record(recorded) | mf._config_provenance(cfg) | {"config_hash": theory_hash(cfg)}
    mf.no_saddle_path(run_.chosen.directory).write_text(json.dumps(record))
    assert ring_view.no_saddle(run_) is None
    assert OUTCOME not in ring_view.theory_section(run_, None)
    ring_view.load_ring_theory(run_)


def test_a_retry_that_ends_in_another_error_leaves_no_record(tmp_path, recorded, capsys):
    """A hand-made record on the L = 1 setting, retried under a sweep cap of 3: the retry fails
    with the sweep cap, which is no finding, so the old record must not outlive it."""
    exp = phase_exp(tmp_path)
    solver = exp.meanfield.solver.model_copy(update={"linear_max_sweeps": 3})
    exp = exp.model_copy(update={"meanfield": exp.meanfield.model_copy(update={"solver": solver})})
    save_exp(exp, tmp_path)
    cfg = setting_config(exp, expand(exp)[0])
    record = read_record(recorded) | {"config_hash": theory_hash(cfg)}
    path = record_path(tmp_path, exp, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "no-saddle"
    capsys.readouterr()
    assert solve_all(tmp_path, "--index", "0", "--retry-no-saddle") == 1
    assert "sweep cap" in capsys.readouterr().err
    assert not path.exists()
    assert setting_status(tmp_path, exp, expand(exp)[0], "solve") == "missing"


# ------------------------------------------------------------------ the CLI
def test_retry_is_refused_for_the_train_stage(tmp_path, capsys):
    phase_exp(tmp_path)
    capsys.readouterr()
    assert main(["exp", "run", str(tmp_path), "--retry-no-saddle"]) == 1
    assert "--stage solve only" in capsys.readouterr().err


def test_the_run_ends_with_a_count_of_the_settings_without_a_saddle(tmp_path, capsys):
    phase_exp(tmp_path)
    capsys.readouterr()
    assert solve_all(tmp_path) == 0
    assert f"1 of 2 settings: {OUTCOME}: [1]" in capsys.readouterr().out.splitlines()
    assert solve_all(tmp_path) == 0  # a skipped setting is counted too
    assert f"1 of 2 settings: {OUTCOME}: [1]" in capsys.readouterr().out.splitlines()


# ------------------------------------------------------------------ the record's I/O
def test_margins_are_written_as_finite_json():
    margins, smallest = ns.finite_margins([1.0, math.nan, -math.inf, -2.0])
    assert margins == [1.0, None, None, -2.0] and smallest == -2.0
    assert ns.finite_margins([math.nan]) == ([None], None)


def test_a_record_with_a_nan_is_refused_before_anything_is_written(tmp_path):
    path = tmp_path / NO_SADDLE_FILE
    with pytest.raises(ValueError):
        ns.write_record(path, {"outcome": OUTCOME, "min_margin": math.nan})
    assert not path.exists() and not list(tmp_path.iterdir())


def test_the_code_version_is_the_commit_and_dirty_flag(monkeypatch):
    answers = {"rev-parse": "abc1234\n", "status": " M fct/meanfield.py\n"}
    monkeypatch.setattr(ns, "_git", lambda command, *_args: answers[command])
    assert ns.code_version() == "abc1234-dirty"
    answers["status"] = ""
    assert ns.code_version() == "abc1234"


def test_the_code_version_is_none_without_git(monkeypatch):
    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert ns.code_version() is None


def test_the_code_version_takes_no_index_lock(monkeypatch):
    seen = []
    real = subprocess.run

    def spy(args, **kwargs):
        seen.append((args, kwargs["env"].get("GIT_OPTIONAL_LOCKS")))
        return real(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)
    ns.code_version()
    assert [args[1] for args, _ in seen][:1] == ["rev-parse"]
    assert {args[1] for args, _ in seen} <= {"rev-parse", "status"}
    assert all(lock == "0" for _, lock in seen)
    assert "describe" not in str(seen)


# ------------------------------------------------------------------ review round 2
def test_an_infinite_sampler_field_does_not_stop_the_record(tmp_path, monkeypatch):
    """The record holds the exact solve's settings only: a sampler field the solve never reads
    may be infinite (max_h2_growth > 0), which strict JSON would refuse."""
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, max_h2_growth=math.inf)
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    monkeypatch.setattr(lin, "solve_linear", failing_after(lin.IterationFailure.DAMPING_FLOOR, 2))
    with pytest.raises(NoSaddleError):
        run(cfg, ds, tmp_path)
    record = json.loads((tmp_path / "meanfield" / NO_SADDLE_FILE).read_text())
    assert set(record["solver"]) == set(EXACT_LINEAR_FIELDS)
    assert record["solver"]["linear_eta"] == cfg.meanfield.solver.linear_eta


def test_a_last_damping_at_eta_min_records_nothing(tmp_path, monkeypatch):
    """With linear_eta_min equal to the last damping (1/16) every damping is tried, but the last
    attempt cannot halve its damping once: the back-off is full in name only."""
    cfg, ds, inputs, *_ = wide_config_and_inputs(N=8)
    cfg = with_linear(cfg, linear_eta_min=1 / 16)
    assert mf.spatial_dampings(mf._iteration_settings(cfg.meanfield.solver)) == ALL_DAMPINGS
    monkeypatch.setattr(mf, "spatial_meanfield_inputs", lambda *_args, **_kw: inputs)
    monkeypatch.setattr(lin, "solve_linear", failing_after(lin.IterationFailure.DAMPING_FLOOR, 2))
    with pytest.raises(UnconvergedSolveError, match="not above linear_eta_min") as err:
        run(cfg, ds, tmp_path)
    assert not isinstance(err.value, NoSaddleError)
    assert not (tmp_path / "meanfield" / NO_SADDLE_FILE).exists()


@pytest.mark.parametrize(
    ("change", "note"),
    [
        ({"reach_version": 0}, "of an older solver: exp run will solve it again"),
        ({"config_hash": "another"}, "of another config: delete "),
    ],
)
def test_exp_status_says_why_a_record_is_stale(change, note, tmp_path, capsys):
    exp = phase_exp(tmp_path)
    assert solve_all(tmp_path) == 0
    path = record_path(tmp_path, exp, 1)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    capsys.readouterr()
    assert main(["exp", "status", str(tmp_path), "--stage", "solve"]) == 0
    line = capsys.readouterr().out.splitlines()[1]
    assert line.split()[:2] == ["1", "stale"] and note in line
