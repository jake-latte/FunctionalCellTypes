"""The pure analysis of scripts/large_data_compare.py, on synthetic chains and theory values."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import large_data_compare as cmp


def test_chain_statistic_is_the_mean_and_se_over_chain_means():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(5, 40, 2))
    mean, se = cmp.chain_statistic(values)
    chain_means = values.mean(axis=1)
    np.testing.assert_allclose(mean, chain_means.mean(axis=0))
    np.testing.assert_allclose(se, chain_means.std(axis=0, ddof=1) / np.sqrt(5))


def synthetic_inputs(rng, B=6, S=30):
    """Run arrays centred on known theory values, with the vector observables of the
    notebook's shapes."""
    truth = {
        "mse": 0.12,
        "test_mse": 0.13,
        "phi_trace": 0.15,
        "phi_top_eigs": np.array([20.0, 2.0, 1.0]),
        "phi_proj": np.array([19.0, 2.1, 0.9]),
        "diag_mean": 0.15,
        "diag_std": 0.1,
        "offdiag_mean": 0.11,
        "offdiag_std": 0.07,
        "fro_over_P": 0.13,
        "lambda_max_over_P": 0.13,
    }
    run = {
        k: np.asarray(v) + 0.01 * np.abs(np.asarray(v)) * rng.normal(size=(B, S, *np.shape(v)))
        for k, v in truth.items()
    }
    theory = {k: (np.asarray(v, dtype=float), np.zeros(np.shape(v))) for k, v in truth.items()}
    prior = {k: 1.2 * np.asarray(v) for k, v in truth.items() if "mse" not in k}
    return run, theory, prior


def test_comparison_flattens_vectors_drops_duplicates_and_scores_z():
    run, theory, prior = synthetic_inputs(np.random.default_rng(1))
    rows = cmp.comparison(run, theory, prior)
    names = [r["observable"] for r in rows]
    assert not {"diag_mean", "phi_top_eigs[0]", "fro_over_P"} & set(names)
    assert {"phi_top_eigs[1]", "phi_proj[0]", "phi_trace", "lambda_max_over_P"} <= set(names)
    assert len(names) == len(set(names)) == 12  # 2 errors and 10 Phi observables
    for r in rows:
        assert r["z"] == pytest.approx((r["run"] - r["theory"]) / r["run_se"])
        assert (r["prior"] is None) == ("mse" in r["observable"])
    # the run is centred on the theory: z is of order one, not systematically signed
    z = np.array([r["z"] for r in rows])
    assert np.all(np.abs(z) < 5)


def test_comparison_sees_a_shifted_run():
    run, theory, prior = synthetic_inputs(np.random.default_rng(2))
    run["mse"] = run["mse"] * 1.05
    row = next(r for r in cmp.comparison(run, theory, prior) if r["observable"] == "mse")
    assert row["rel"] == pytest.approx(0.05, abs=0.005)
    assert row["z"] > 10


def test_effective_count_is_one_for_copies_and_n_for_independent_columns():
    rng = np.random.default_rng(3)
    w = np.full(4000, 1 / 4000)
    x = rng.normal(size=4000)
    assert cmp.effective_count({"a": x, "b": 2 * x + 1, "c": -x}, w) == pytest.approx(1.0)
    independent = {k: rng.normal(size=4000) for k in "abcd"}
    assert cmp.effective_count(independent, w) == pytest.approx(4.0, rel=0.02)


def test_measured_shrinkage_recovers_a_known_a():
    rng = np.random.default_rng(4)
    K, D, P_test, B = 3, 20, 128, 8
    W_Y = rng.normal(size=(D, K)) / np.sqrt(K)
    Q = rng.normal(size=(K, K))
    A = Q @ Q.T @ np.linalg.inv(Q @ Q.T + np.diag([0.5, 2.0, 5.0]))  # similar to sym. positive
    Z_test = rng.uniform(size=(P_test, K))
    chain_means = Z_test @ A @ W_Y.T + 1e-3 * rng.normal(size=(B, P_test, D))
    eigs, se = cmp.measured_shrinkage(chain_means, Z_test, W_Y)
    np.testing.assert_allclose(eigs, cmp.sorted_eigs(A), atol=5 * se.max() + 1e-12)
    assert np.all(se > 0)
