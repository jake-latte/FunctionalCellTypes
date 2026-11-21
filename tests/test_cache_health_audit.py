"""Auditing a cached mean-field history against the solver's health checks.

No hash covers the health checks, so a solve cached before the outer-gradient run was checked
keeps its hash. `audit_history` finds what the checks would have caught in the recorded
history; `load_meanfield` / `run_meanfield` refuse such a cache, and `exp status` lists it as
"unhealthy". Histories here are synthetic (two layers, one row per outer step) except where a
test runs a real solve.
"""

import math
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

import fct.meanfield as mf
from fct.cache import StaleCacheError, cache_paths, save_artefact
from fct.config import MeanFieldConfig, SolverConfig, default_config
from tests.pinned_runs import FIXTURES, PINNED_SOLVES
from tests.test_meanfield import (
    Interrupted,
    importance_cfg,
    interrupt_on_call,
    relu_problem,
    resume_cfg,
    small_net,
    solve_relu,
)

L, N_CHAINS, N_TRANS = 2, 100, 5
HMC = SolverConfig(n_chains=N_CHAINS, n_trans_outer=N_TRANS, sampler="hmc")
IMPORTANCE = SolverConfig(n_chains=N_CHAINS, n_trans_outer=N_TRANS, sampler="importance")


def hmc_history(steps=4, *, h2=1.0, div=0, reset=0, ess=0.5):
    """A clean sampled history; each keyword is the value in every step and layer."""

    def column(value):
        return [np.full(L, value, dtype=float) for _ in range(steps)]

    return {
        "outer_step": list(range(steps)),
        "hmc_h2_ratio": column(h2),
        "hmc_div": column(div),
        "hmc_reset": column(reset),
        "hmc_ess_frac": column(ess),
    }


def set_entry(history, key, step, layer, value):
    history[key][step] = history[key][step].copy()
    history[key][step][layer] = value


def exact_history(steps=3):
    return {
        "outer_step": list(range(steps)),
        "exact_resid": [np.zeros(L) for _ in range(steps)],
        "exact_error_estimate": [0.0] * steps,
    }


# ----------------------------------------------------------------------------- audit_history
def test_a_clean_history_has_no_findings():
    assert mf.audit_history(hmc_history(), HMC) == []
    assert mf.audit_history(hmc_history(), IMPORTANCE) == []


def test_an_escaped_outer_run_is_named_with_step_layer_and_value():
    history = hmc_history()
    set_entry(history, "hmc_h2_ratio", 2, 1, 3e3)
    (finding,) = mf.audit_history(history, HMC)
    assert "outer step 2" in finding and "layer 1" in finding
    assert "3e+03" in finding and "max_h2_prior_ratio=100" in finding


def test_a_nan_sample_scale_fails_its_check():
    history = hmc_history()
    set_entry(history, "hmc_h2_ratio", 0, 0, float("nan"))
    (finding,) = mf.audit_history(history, HMC)
    assert "outer step 0" in finding and "layer 0" in finding


def test_one_reset_is_a_finding_under_hmc():
    history = hmc_history()
    set_entry(history, "hmc_reset", 1, 0, 1)
    (finding,) = mf.audit_history(history, HMC)
    assert "outer step 1" in finding and "layer 0" in finding and "reset" in finding


def test_the_divergent_fraction_is_per_chain_and_transition():
    bound = HMC.max_div_frac * N_CHAINS * N_TRANS  # 10 divergent transitions
    history = hmc_history(div=0)
    set_entry(history, "hmc_div", 3, 1, bound)  # at the bound: allowed
    assert mf.audit_history(history, HMC) == []
    set_entry(history, "hmc_div", 3, 1, bound + 1)
    (finding,) = mf.audit_history(history, HMC)
    assert "outer step 3" in finding and "layer 1" in finding and "divergent" in finding


def test_resets_and_divergences_are_not_audited_under_importance_sampling():
    history = hmc_history(div=math.nan, reset=math.nan)
    assert mf.audit_history(history, IMPORTANCE) == []


def test_an_outer_run_below_min_ess_frac_is_a_finding_under_importance_sampling():
    """The absolute bound `_accept_point` holds every accepted point to, at the boundary and
    in the first step too (it needs no step before)."""
    history = hmc_history(ess=0.5)
    set_entry(history, "hmc_ess_frac", 0, 0, IMPORTANCE.min_ess_frac)  # at the bound: allowed
    assert mf.audit_history(history, IMPORTANCE) == []
    set_entry(history, "hmc_ess_frac", 2, 1, IMPORTANCE.min_ess_frac * 0.9)
    (finding,) = mf.audit_history(history, IMPORTANCE)
    assert "outer step 2" in finding and "layer 1" in finding
    assert "ESS fraction" in finding and "min_ess_frac=0.01" in finding
    set_entry(history, "hmc_ess_frac", 0, 0, IMPORTANCE.min_ess_frac * 0.9)
    assert len(mf.audit_history(history, IMPORTANCE)) == 2


def test_a_drop_in_the_ess_from_step_to_step_is_not_audited():
    """The solver's reference is the last accepted inner point, which the history does not
    hold: comparing with the previous outer run would accuse solves the solver accepted."""
    history = hmc_history(ess=0.9)
    set_entry(history, "hmc_ess_frac", 3, 0, 0.02)  # a 45-fold drop, above min_ess_frac
    assert mf.audit_history(history, IMPORTANCE) == []


def test_the_ess_is_not_audited_under_hmc():
    history = hmc_history()
    set_entry(history, "hmc_ess_frac", 2, 0, 1e-9)
    assert mf.audit_history(history, HMC) == []


def test_the_sample_scale_is_allowed_up_to_and_including_the_bound():
    history = hmc_history(h2=HMC.max_h2_prior_ratio)
    assert mf.audit_history(history, HMC) == []
    set_entry(history, "hmc_h2_ratio", 1, 0, HMC.max_h2_prior_ratio * 1.0001)
    assert len(mf.audit_history(history, HMC)) == 1


def test_every_failing_step_and_layer_is_listed():
    history = hmc_history()
    set_entry(history, "hmc_h2_ratio", 0, 0, 1e3)
    set_entry(history, "hmc_h2_ratio", 3, 1, 2e3)
    set_entry(history, "hmc_reset", 3, 0, 2)
    assert len(mf.audit_history(history, HMC)) == 3


def test_a_missing_column_skips_its_check_with_a_warning_and_the_rest_still_run():
    history = hmc_history()
    del history["hmc_h2_ratio"]
    set_entry(history, "hmc_reset", 1, 0, 1)
    with pytest.warns(mf.UnauditedCacheWarning, match="hmc_h2_ratio"):
        findings = mf.audit_history(history, HMC)
    assert len(findings) == 1 and "reset" in findings[0]
    assert mf._unaudited_columns(history, HMC) == ["hmc_h2_ratio"]


def test_a_complete_history_raises_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mf.audit_history(hmc_history(), HMC)
        mf.audit_history(exact_history(), HMC)
    assert mf._unaudited_columns(exact_history(), HMC) == []


def test_a_cache_without_the_h2_column_still_loads_with_a_warning(tmp_path, cfg):
    history = hmc_history(steps=3)
    del history["hmc_h2_ratio"]
    write_final(tmp_path, cfg, history)
    with pytest.warns(mf.UnauditedCacheWarning, match="hmc_h2_ratio"):
        mf.load_meanfield(tmp_path, cfg, "cpu")


def test_a_history_of_the_exact_linear_solve_has_nothing_to_audit():
    """It has no sampler columns at all, whatever the sampler fields of the config say."""
    assert mf.audit_history(exact_history(), HMC) == []
    assert mf.audit_history(exact_history(), IMPORTANCE) == []


def test_an_exact_history_written_before_the_error_estimate_existed_is_recognised():
    """Any `exact_` column marks the exact solve; exact_error_estimate came later."""
    old = {k: v for k, v in exact_history().items() if k != "exact_error_estimate"}
    assert mf.audit_history(old, HMC) == []
    assert mf._unaudited_columns(old, HMC) == []


def test_a_history_of_neither_solver_is_refused_by_name():
    with pytest.raises(mf.MalformedHistoryError, match="neither"):
        mf.audit_history({"outer_step": [0, 1]}, HMC)
    assert issubclass(mf.MalformedHistoryError, ValueError)


def test_the_warning_points_at_the_callers_line():
    history = hmc_history()
    del history["hmc_h2_ratio"]
    with pytest.warns(mf.UnauditedCacheWarning) as record:
        mf.audit_history(history, HMC)
    assert Path(record[0].filename) == Path(__file__)


def test_a_real_accepted_importance_solve_passes_the_audit():
    """The solver's own acceptance, with a tight min_ess_drop, must never be contradicted by
    the audit: a refusal is never a false accusation."""
    cfg = importance_cfg(seed=7, n_outer=10, min_ess_drop=0.8)
    X, Y = relu_problem(8, 8, seed=59)
    result = solve_relu(X, Y, cfg, small_net(8))
    assert mf.audit_history(result.history, cfg.solver) == []


def test_the_pinned_solves_pass_the_audit():
    for name, spec in PINNED_SOLVES.items():
        history = torch.load(FIXTURES / f"hmc_solve_{name}.pt", weights_only=True)["history"]
        solver = MeanFieldConfig(**spec["meanfield"]).solver
        assert mf.audit_history(mf.history_from_lists(history), solver) == [], name


# ----------------------------------------------------------------------------- load / run
def write_final(cache_dir, cfg, history):
    kernels = torch.zeros(L, 2, 2, dtype=torch.float64)
    payload = {"Phi": kernels, "Phi_hat": kernels, "history": mf._history_to_lists(history)}
    payload |= mf._config_provenance(cfg)  # the record the loaders check before the audit
    save_artefact(cache_paths(cache_dir).meanfield / mf.FINAL_NAME, payload, mf.meanfield_hash(cfg))


@pytest.fixture
def cfg():
    return default_config()


@pytest.fixture
def linear_cfg(cfg):
    return cfg.model_copy(update={"net": cfg.net.model_copy(update={"phi": "id"})})


def unhealthy_history():
    history = hmc_history(steps=3)
    set_entry(history, "hmc_h2_ratio", 1, 0, 3e3)
    return history


def test_load_meanfield_returns_a_clean_cache_with_its_columns_unchanged(tmp_path, cfg):
    history = hmc_history(steps=3)
    write_final(tmp_path, cfg, history)
    _, _, loaded = mf.load_meanfield(tmp_path, cfg, "cpu")
    for key in history:
        assert all(np.array_equal(a, b) for a, b in zip(loaded[key], history[key])), key


def test_load_meanfield_returns_every_column_a_restored_checkpoint_has(tmp_path, cfg):
    """Both read paths complete an old history the same way: NaN for what it never recorded
    (nothing for the net columns, which exist only with a net)."""
    history = hmc_history(steps=3)
    write_final(tmp_path, cfg, history)
    _, _, loaded = mf.load_meanfield(tmp_path, cfg, "cpu")
    assert set(loaded) == set(mf.HISTORY_KEYS) - set(mf.NET_KEYS)
    assert all(np.isnan(row).all() for row in loaded["n_retry_outer_run"])
    assert all(len(column) == 3 for column in loaded.values())


def test_the_missing_column_warning_of_a_load_points_at_the_callers_line(tmp_path, cfg):
    history = hmc_history(steps=3)
    del history["hmc_h2_ratio"]
    write_final(tmp_path, cfg, history)
    with pytest.warns(mf.UnauditedCacheWarning, match="hmc_h2_ratio") as record:
        mf.load_meanfield(tmp_path, cfg, "cpu")
    assert Path(record[0].filename) == Path(__file__)


def test_load_meanfield_refuses_an_unhealthy_cache_naming_step_layer_and_value(tmp_path, cfg):
    write_final(tmp_path, cfg, unhealthy_history())
    with pytest.raises(mf.UnhealthyCacheError, match=r"outer step 1.*layer 0.*3e\+03") as err:
        mf.load_meanfield(tmp_path, cfg, "cpu")
    assert isinstance(err.value, StaleCacheError)
    message = str(err.value)
    assert "allow_unhealthy" in message and "max_h2_prior_ratio=100" in message
    assert "solved before" not in message  # names the failing check, guesses no history


def test_allow_unhealthy_returns_the_history_and_logs_the_findings(tmp_path, cfg):
    write_final(tmp_path, cfg, unhealthy_history())
    messages = []
    _, _, loaded = mf.load_meanfield(
        tmp_path, cfg, "cpu", allow_unhealthy=True, log=messages.append
    )
    assert len(loaded["hmc_h2_ratio"]) == 3
    assert any("outer step 1" in m and "3e+03" in m for m in messages)


def test_load_meanfield_of_an_exact_linear_cache_passes(tmp_path, cfg):
    write_final(tmp_path, cfg, exact_history())
    mf.load_meanfield(tmp_path, cfg, "cpu")


def test_the_audited_columns_are_never_completed():
    """NaN means "not recorded", which the audit would fail for h2 and resets: a column the
    audit reads stays absent, so the audit skips it with a warning."""
    history = hmc_history(steps=2)
    for column in mf.AUDITED_COLUMNS:
        partial = {k: v for k, v in history.items() if k != column}
        assert column not in mf.complete_history(partial, L)


def test_the_solver_and_the_audit_share_their_predicates():
    assert mf._h2_ok(100.0, 100.0) and not mf._h2_ok(100.1, 100.0)
    assert not mf._h2_ok(math.nan, 100.0)  # a NaN sample scale fails
    assert mf._div_ok(0.02, 0.02) and not mf._div_ok(0.021, 0.02) and not mf._div_ok(math.nan, 0.02)
    assert mf._reset_ok(0) and not mf._reset_ok(1)
    assert mf._ess_floor_ok(0.01, 0.01) and not mf._ess_floor_ok(0.0099, 0.01)
    assert mf._ess_floor_ok(math.nan, 0.01)  # a NaN ESS passes, as in `_accept_point`


# ----------------------------------------------------------------------------- run_meanfield
@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """A real exact solve of a tiny exemplar: (cfg, run, solve directory)."""
    from fct import exemplar
    from tests.test_exemplar import QUIET, config

    root = tmp_path_factory.mktemp("solved")
    cfg = config(phi="id")
    run = exemplar.train_exemplar(cfg, root, **QUIET)
    directory = exemplar.exemplar_dirs(root, cfg).solve
    mf.run_meanfield(cfg, run.dataset, run.net, directory, log=lambda message: None)
    return cfg, run, directory


def tampered(solved, tmp_path, **changes):
    """(cfg, run, a copy of the solve directory whose final.pt has `changes` applied)."""
    cfg, run, directory = solved
    copy = tmp_path / "solve"
    shutil.copytree(directory, copy)
    final = copy / "meanfield" / mf.FINAL_NAME
    payload = torch.load(final, weights_only=True) | changes
    torch.save({k: v for k, v in payload.items() if v is not DROP}, final)
    return cfg, run, copy


DROP = object()


def run_on(cfg, run, directory, **kwargs):
    return mf.run_meanfield(
        cfg, run.dataset, run.net, directory, log=lambda message: None, **kwargs
    )


def lists(history):
    return mf._history_to_lists(history)


def test_run_meanfield_refuses_an_unhealthy_cache_hit(solved, tmp_path):
    cfg, run, directory = tampered(solved, tmp_path, history=lists(unhealthy_history()))
    with pytest.raises(mf.UnhealthyCacheError, match="outer step 1"):
        run_on(cfg, run, directory)


def test_run_meanfield_with_the_opt_out_logs_and_returns_the_cache(solved, tmp_path):
    cfg, run, directory = tampered(solved, tmp_path, history=lists(unhealthy_history()))
    messages = []
    result = mf.run_meanfield(
        cfg, run.dataset, run.net, directory, log=messages.append, allow_unhealthy=True
    )
    assert len(result.history["hmc_h2_ratio"]) == 3
    assert any("outer step 1" in m for m in messages)


def test_a_cache_hit_checks_provenance_before_the_audit(solved, tmp_path):
    """hash, then provenance, then audit: a solve made at another gain is stale, whatever its
    history says."""
    cfg, run, directory = tampered(
        solved, tmp_path, history=lists(unhealthy_history()), readout_gain=7.0
    )
    with pytest.raises(StaleCacheError) as err:
        run_on(cfg, run, directory)
    assert not isinstance(err.value, mf.UnhealthyCacheError)


def test_a_cache_hit_without_a_history_is_a_malformed_history_error(solved, tmp_path):
    cfg, run, directory = tampered(solved, tmp_path, history=DROP)
    with pytest.raises(mf.MalformedHistoryError, match="no history"):
        run_on(cfg, run, directory)
    with pytest.raises(mf.MalformedHistoryError, match="no history"):
        mf.load_meanfield(directory, cfg, "cpu")


def test_a_healthy_cache_hit_returns_the_cache_untouched(solved, tmp_path):
    cfg, run, directory = tampered(solved, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run_on(cfg, run, directory)


# ----------------------------------------------------------------------------- old checkpoints
def test_a_history_is_completed_with_nan_in_every_column_it_lacks():
    history = hmc_history(steps=3)
    filled = mf.complete_history(history, L)
    expected = set(mf.HISTORY_KEYS) - set(mf.NET_KEYS)
    assert set(filled) == expected
    assert all(len(filled[k]) == 3 for k in expected)
    assert all(np.isnan(row).all() and row.shape == (L,) for row in filled["n_retry_outer_run"])
    assert all(np.isnan(v) for v in filled["inner_steps"])  # a scalar column: a scalar NaN
    assert list(history) == list(hmc_history(steps=3))  # the argument is not mutated


def test_a_complete_history_is_left_alone():
    history = mf.complete_history(hmc_history(steps=2), L)
    history["n_retry_outer_run"] = [np.zeros(L)] * 2
    filled = mf.complete_history(history, L)
    assert all(np.array_equal(a, np.zeros(L)) for a in filled["n_retry_outer_run"])


def test_resuming_an_old_checkpoint_appends_to_every_column(tmp_path, monkeypatch):
    """A checkpoint saved before some columns existed resumes with them backfilled, so the
    steps run now append to every column: all have one entry per outer step."""
    X, Y = relu_problem(8, 8, seed=50)
    net, cfg = small_net(8), resume_cfg()
    restore = interrupt_on_call(monkeypatch, 3)
    with pytest.raises(Interrupted):
        solve_relu(X, Y, cfg, net, checkpoint_dir=tmp_path, config_hash="h0")
    restore()
    ckpt = tmp_path / "ckpt_00002.pt"
    payload = torch.load(ckpt, weights_only=True)
    dropped = ("n_retry_outer_run", "outer_run_dropped", "hmc_mc_err", "inner_steps")
    payload["history"] = {k: v for k, v in payload["history"].items() if k not in dropped}
    torch.save(payload, ckpt)

    resumed = solve_relu(X, Y, cfg, net, checkpoint_dir=tmp_path, config_hash="h0")

    assert resumed.history["outer_step"] == [0, 1, 2, 3]
    assert set(resumed.history) == set(mf.HISTORY_KEYS)
    assert all(len(column) == 4 for column in resumed.history.values())
    retries = np.array(resumed.history["n_retry_outer_run"])
    assert np.isnan(retries[:2]).all() and not np.isnan(retries[2:]).any()


def test_a_resumed_solve_missing_an_audited_column_loads_with_a_warning_and_no_findings(
    tmp_path, monkeypatch, cfg
):
    """The solver accepts the resumed steps; the audit cannot check a column that was never
    recorded, and says so, rather than reading the gap as a failure."""
    X, Y = relu_problem(8, 8, seed=50)
    net, solve_cfg = small_net(8), resume_cfg()
    directory = cache_paths(tmp_path).meanfield
    restore = interrupt_on_call(monkeypatch, 3)
    with pytest.raises(Interrupted):
        solve_relu(
            X, Y, solve_cfg, net, checkpoint_dir=directory, config_hash=mf.meanfield_hash(cfg)
        )
    restore()
    ckpt = directory / "ckpt_00002.pt"
    payload = torch.load(ckpt, weights_only=True)
    payload["history"] = {k: v for k, v in payload["history"].items() if k != "hmc_h2_ratio"}
    torch.save(payload, ckpt)
    solve_relu(X, Y, solve_cfg, net, checkpoint_dir=directory, config_hash=mf.meanfield_hash(cfg))
    # The solve ran on its own small problem, not cfg's, so its record is cfg's only once stamped.
    final = directory / mf.FINAL_NAME
    stamped = torch.load(final, weights_only=True) | mf._config_provenance(cfg)
    del stamped["config_hash"]
    save_artefact(final, stamped, mf.meanfield_hash(cfg))

    with pytest.warns(mf.UnauditedCacheWarning, match="hmc_h2_ratio"):
        _, _, history = mf.load_meanfield(tmp_path, cfg, "cpu")
    assert "hmc_h2_ratio" not in history and len(history["outer_step"]) == 4


def test_the_exemplar_defaults_pass_the_audit(tmp_path):
    """A solve of the exemplar at its default solver, as the notebook runs it, loads back
    without findings or warnings."""
    from fct import exemplar
    from tests.test_exemplar import QUIET, config

    cfg = config(phi="id")
    run = exemplar.train_exemplar(cfg, tmp_path, **QUIET)
    directory = exemplar.exemplar_dirs(tmp_path, cfg).solve
    mf.run_meanfield(cfg, run.dataset, run.net, directory, log=lambda message: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mf.load_meanfield(directory, cfg, "cpu")
        mf.run_meanfield(cfg, run.dataset, run.net, directory, log=lambda message: None)
