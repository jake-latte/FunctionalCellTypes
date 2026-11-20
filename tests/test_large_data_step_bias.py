"""The step-bias arithmetic of scripts/large_data_step_bias.py, on synthetic comparison rows."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import large_data_step_bias as sb


def setting(N, beta, step, run, run_se, theory, theory_se=0.0, name="mse"):
    """A results.json setting holding one comparison row."""
    return {
        "N": N,
        "beta": beta,
        "sgld_step": step,
        "lr": step / N,
        "comparison": [
            {"observable": name, "run": run, "run_se": run_se, "theory": theory,
             "theory_se": theory_se}
        ],
    }  # fmt: skip


def test_excess_is_run_minus_theory_with_both_errors():
    p = sb.excess(setting(64, 10.0, 0.1, 0.13, 3e-4, 0.12, 4e-4), "mse")
    assert p.N == 64 and p.beta == 10.0 and p.step == 0.1
    assert p.value == pytest.approx(0.01)
    assert p.se == pytest.approx(5e-4)
    assert p.rel == pytest.approx(0.01 / 0.12)


def test_excess_refuses_a_missing_observable():
    with pytest.raises(KeyError, match="test_mse"):
        sb.excess(setting(64, 10.0, 0.1, 0.13, 3e-4, 0.12), "test_mse")


def test_a_bias_linear_in_the_step_halves_and_extrapolates_to_zero():
    # excess = 0.02 h exactly: halving the step halves it, Richardson removes it
    coarse = sb.excess(setting(1024, 10.0, 0.1, 0.1 + 0.002, 1e-4, 0.1), "mse")
    fine = sb.excess(setting(1024, 10.0, 0.05, 0.1 + 0.001, 1e-4, 0.1), "mse")
    ratio, ratio_se = sb.halving_ratio(coarse, fine)
    assert ratio == pytest.approx(0.5)
    assert ratio_se == pytest.approx(0.5 * np.hypot(1e-4 / 0.002, 1e-4 / 0.001))
    value, se = sb.richardson(coarse, fine)
    assert value == pytest.approx(0.0, abs=1e-12)
    assert se == pytest.approx(np.sqrt(4e-8 + 1e-8))
    coef, coef_se = sb.step_coefficient(fine)
    assert coef == pytest.approx(0.02) and coef_se == pytest.approx(1e-4 / 0.05)


def test_pairing_needs_the_same_setting_at_half_the_step():
    coarse = sb.excess(setting(1024, 10.0, 0.1, 0.102, 1e-4, 0.1), "mse")
    other_n = sb.excess(setting(64, 10.0, 0.05, 0.101, 1e-4, 0.1), "mse")
    third = sb.excess(setting(1024, 10.0, 0.03, 0.101, 1e-4, 0.1), "mse")
    with pytest.raises(ValueError, match="same N and beta"):
        sb.richardson(coarse, other_n)
    with pytest.raises(ValueError, match="half"):
        sb.halving_ratio(coarse, third)


def test_halving_pairs_finds_every_coarse_fine_pair():
    points = [
        sb.excess(setting(1024, 10.0, h, 0.1 + 0.02 * h, 1e-4, 0.1), "mse")
        for h in (0.1024, 0.0512)
    ] + [sb.excess(setting(64, 10.0, 0.0064, 0.1, 1e-3, 0.1), "mse")]
    pairs = sb.halving_pairs(points)
    assert [(c.step, f.step) for c, f in pairs] == [(0.1024, 0.0512)]


def test_step_for_bias_inverts_the_linear_coefficient():
    assert sb.step_for_bias(0.02, 2e-4) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="positive"):
        sb.step_for_bias(-0.01, 2e-4)


def quadratic_pair(a, b, h=0.1, theory=0.1, se=1e-5, N=1024, beta=10.0):
    """(coarse, fine) excesses of a bias a h + b h^2 at steps h and h/2."""
    return tuple(
        sb.excess(setting(N, beta, s, theory + a * s + b * s**2, se, theory), "mse")
        for s in (h, h / 2)
    )


def test_richardson_leaves_the_second_order_term():
    # 2 m(h/2) - m(h) = 2 (a h/2 + b h^2/4) - (a h + b h^2) = -b h^2 / 2
    coarse, fine = quadratic_pair(a=0.02, b=0.5)
    value, _ = sb.richardson(coarse, fine)
    assert value == pytest.approx(-0.5 * 0.5 * 0.1**2, rel=1e-9)


def test_halving_ratio_refuses_a_coarse_excess_that_is_not_significant():
    coarse = sb.excess(setting(1024, 10.0, 0.1, 0.1001, 1e-4, 0.1), "mse")  # 1 SE
    fine = sb.excess(setting(1024, 10.0, 0.05, 0.1, 1e-4, 0.1), "mse")
    with pytest.raises(ValueError, match="not significant"):
        sb.halving_ratio(coarse, fine)


def test_pair_row_takes_the_step_for_the_bias_from_the_fine_run():
    # coefficients 0.03 (coarse) and 0.02 (fine): the step for a bias of 1e-3 is 0.05, not 0.033
    coarse = sb.excess(setting(1024, 10.0, 0.1, 0.103, 1e-5, 0.1), "mse")
    fine = sb.excess(setting(1024, 10.0, 0.05, 0.101, 1e-5, 0.1), "mse")
    cells = [c.strip() for c in sb.pair_row(coarse, fine, 1e-3).strip("|").split("|")]
    assert cells[0] == "1024" and cells[1] == "10"
    assert cells[-1] == "0.0500"


def test_pair_row_reports_a_non_positive_coefficient_and_an_insignificant_excess():
    coarse = sb.excess(setting(1024, 10.0, 0.1, 0.102, 1e-5, 0.1), "mse")
    fine = sb.excess(setting(1024, 10.0, 0.05, 0.0999, 1e-5, 0.1), "mse")
    assert "n/a, non-positive coefficient" in sb.pair_row(coarse, fine, 1e-3)
    flat = sb.excess(setting(1024, 10.0, 0.1, 0.1, 1e-3, 0.1), "mse")
    assert "n/a, coarse excess not significant" in sb.pair_row(flat, fine, 1e-3)


def test_halving_pairs_does_not_pair_different_betas():
    points = [
        sb.excess(setting(1024, 10.0, 0.1, 0.102, 1e-4, 0.1), "mse"),
        sb.excess(setting(1024, 15.0, 0.05, 0.101, 1e-4, 0.1), "mse"),
    ]
    assert sb.halving_pairs(points) == []


def test_main_reports_the_train_and_the_held_out_error(tmp_path, capsys):
    def both(step, mse, test_mse):
        s = setting(1024, 10.0, step, mse, 1e-4, 0.1)
        held_out = setting(1024, 10.0, step, test_mse, 1e-4, 0.2, name="test_mse")
        s["comparison"] += held_out["comparison"]
        return s

    path = tmp_path / "results.json"
    path.write_text(json.dumps({"settings": [both(0.1, 0.102, 0.204), both(0.05, 0.101, 0.202)]}))
    assert sb.main([str(path), "--target-bias", "1e-3"]) == 0
    out = capsys.readouterr().out
    assert "## mse" in out and "## test_mse" in out
    assert "+0.00400" in out  # the held-out excess at h = 0.1, only in the test_mse section
