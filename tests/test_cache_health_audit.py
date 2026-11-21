"""Auditing a cached mean-field history against the solver's health checks.

No hash covers the health checks, so a solve cached before the outer-gradient run was checked
keeps its hash. `audit_history` finds what the checks would have caught in the recorded
history; `load_meanfield` / `run_meanfield` refuse such a cache, and `exp status` lists it as
"unhealthy". Histories here are synthetic: two layers, one row per outer step.
"""

import math
import warnings

import numpy as np
import pytest
import torch

import fct.meanfield as mf
from fct.cache import StaleCacheError, cache_paths, save_artefact
from fct.config import MeanFieldConfig, SolverConfig, default_config
from tests.pinned_runs import FIXTURES, PINNED_SOLVES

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


def test_an_ess_drop_below_min_ess_drop_of_the_step_before_is_a_finding():
    history = hmc_history(ess=0.5)
    floor = IMPORTANCE.min_ess_drop * 0.5
    set_entry(history, "hmc_ess_frac", 2, 0, floor)  # at the floor: allowed
    assert mf.audit_history(history, IMPORTANCE) == []
    set_entry(history, "hmc_ess_frac", 2, 0, floor * 0.9)
    (finding,) = mf.audit_history(history, IMPORTANCE)
    assert "outer step 2" in finding and "layer 0" in finding and "ESS" in finding


def test_the_first_step_has_no_step_before_to_compare_its_ess_with():
    history = hmc_history()
    set_entry(history, "hmc_ess_frac", 0, 0, 1e-9)
    assert mf.audit_history(history, IMPORTANCE) == []


def test_the_ess_is_not_audited_under_hmc():
    history = hmc_history()
    set_entry(history, "hmc_ess_frac", 2, 0, 1e-9)
    assert mf.audit_history(history, HMC) == []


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
    assert mf.unaudited_columns(history, HMC) == ["hmc_h2_ratio"]


def test_a_complete_history_raises_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mf.audit_history(hmc_history(), HMC)
        mf.audit_history(exact_history(), HMC)
    assert mf.unaudited_columns(exact_history(), HMC) == []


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


def test_a_history_of_neither_solver_is_refused():
    with pytest.raises(ValueError, match="neither"):
        mf.audit_history({"outer_step": [0, 1]}, HMC)


def test_the_pinned_solves_pass_the_audit():
    for name, spec in PINNED_SOLVES.items():
        history = torch.load(FIXTURES / f"hmc_solve_{name}.pt", weights_only=True)["history"]
        solver = MeanFieldConfig(**spec["meanfield"]).solver
        assert mf.audit_history(mf._history_from_lists(history), solver) == [], name


# ----------------------------------------------------------------------------- load / run
def write_final(cache_dir, cfg, history):
    kernels = torch.zeros(1, 2, 2, dtype=torch.float64)
    payload = {"Phi": kernels, "Phi_hat": kernels, "history": mf._history_to_lists(history)}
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


def test_load_meanfield_returns_a_clean_cache_unchanged(tmp_path, cfg):
    history = hmc_history(steps=3)
    write_final(tmp_path, cfg, history)
    _, _, loaded = mf.load_meanfield(tmp_path, cfg, "cpu")
    assert list(loaded) == list(history)
    for key in history:
        assert all(np.array_equal(a, b) for a, b in zip(loaded[key], history[key])), key


def test_load_meanfield_refuses_an_unhealthy_cache_naming_step_layer_and_value(tmp_path, cfg):
    write_final(tmp_path, cfg, unhealthy_history())
    with pytest.raises(mf.UnhealthyCacheError, match=r"outer step 1.*layer 0.*3e\+03") as err:
        mf.load_meanfield(tmp_path, cfg, "cpu")
    assert isinstance(err.value, StaleCacheError)
    assert "allow_unhealthy" in str(err.value)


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


def test_run_meanfield_refuses_an_unhealthy_cache_hit_before_solving(
    tmp_path, linear_cfg, monkeypatch
):
    write_final(tmp_path, linear_cfg, unhealthy_history())
    monkeypatch.setattr(mf, "solve", lambda *a, **k: pytest.fail("solved"))
    monkeypatch.setattr(mf, "_solver_inputs", lambda *a, **k: (None, None))
    with pytest.raises(mf.UnhealthyCacheError, match="outer step 1"):
        mf.run_meanfield(linear_cfg, None, None, tmp_path)


def test_run_meanfield_with_the_opt_out_logs_and_goes_on_to_solve(
    tmp_path, linear_cfg, monkeypatch
):
    write_final(tmp_path, linear_cfg, unhealthy_history())
    monkeypatch.setattr(mf, "solve", lambda *a, **k: "solved")
    monkeypatch.setattr(mf, "_solver_inputs", lambda *a, **k: (None, None))
    messages = []
    result = mf.run_meanfield(
        linear_cfg, None, None, tmp_path, log=messages.append, allow_unhealthy=True
    )
    assert result == "solved"
    assert any("outer step 1" in m for m in messages)


# ----------------------------------------------------------------------------- old checkpoints
def test_a_history_restored_without_the_guard_columns_gets_nan_for_every_step():
    """_outer_step appends only the keys the history has, so without the backfill an old
    checkpoint would stay without these columns for steps run under the guard."""
    history = hmc_history(steps=3)
    filled = mf._backfill_guard_columns(history, L)
    for key in ("n_retry_outer_run", "outer_run_dropped"):
        assert len(filled[key]) == 3
        assert all(np.isnan(row).all() and row.shape == (L,) for row in filled[key])
    assert list(history) == list(hmc_history(steps=3))  # the argument is not mutated


def test_a_history_that_has_the_guard_columns_is_left_alone():
    history = hmc_history(steps=2)
    history["n_retry_outer_run"] = [np.zeros(L)] * 2
    history["outer_run_dropped"] = [np.zeros(L)] * 2
    filled = mf._backfill_guard_columns(history, L)
    assert all(np.array_equal(a, b) for a, b in zip(filled["n_retry_outer_run"], np.zeros((2, L))))
