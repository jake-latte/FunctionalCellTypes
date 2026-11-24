"""fct.gibbs_scan: the exact posterior against the ring theory, its denominators, and the
large-N regime of linear_ring, where the exact posterior must agree with `predicted_spectra`."""

import numpy as np
import pytest
import torch

from fct import gibbs
from fct import gibbs_scan as gs
from fct.exp import preset
from fct.linear_ring import budget_se, law_statistics, predicted_law
from fct.linear_theory import theory_parameters

CUDA = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


def test_theory_spectra_at_the_measured_s2_is_predicted_spectra():
    law = predicted_law(gs.smoke_exp(16), 0)
    measured = theory_parameters(law.cfg, law.dataset).s2
    np.testing.assert_array_equal(gs.theory_spectra(law.cfg, law.dataset, measured), law.D.numpy())


def test_the_formula_denominator_is_the_uniform_latent_limit():
    law = predicted_law(gs.smoke_exp(16), 0)
    # P a^2 (3K + 1) / 12 and P a^2 / 12 at P = 32, K = 2, a = 1
    np.testing.assert_allclose(gs.formula_s2(law.cfg), [32 * 7 / 12, 32 / 12], rtol=1e-15)
    refs = gs.denominators(law, mean_field=law.D.numpy())
    # with measured s_1^2 = 18.82 against 18.67, the formula lowers the q = 0 power of mode 1
    # by about 1.07% (docs/results/ring_meanfield_vs_predicted_2026-11.md)
    lower = 1 - refs["predicted_formula"][0, 0] / refs["predicted"][0, 0]
    assert 0.009 < lower < 0.012, lower
    # the prior is lambda_q sx2_k, so its two conventions differ by exactly s2_formula / s2
    s2 = theory_parameters(law.cfg, law.dataset).s2
    np.testing.assert_allclose(
        refs["prior_formula"] / refs["prior"],
        (gs.formula_s2(law.cfg) / s2)[:, None] * np.ones_like(refs["prior"]),
        rtol=1e-12,
    )


def test_the_formula_refuses_latents_not_on_zero_to_a():
    cfg = predicted_law(gs.smoke_exp(16), 0).cfg
    shifted = cfg.model_copy(update={"data": cfg.data.model_copy(update={"latent_min": -1.0})})
    with pytest.raises(ValueError, match=r"\[0, a\]"):
        gs.formula_s2(shifted)


def test_scan_statistic_is_the_ring_statistics_then_the_q0_power():
    law = predicted_law(gs.smoke_exp(16), 0)
    values = gs.scan_statistic(law)(law.D)
    torch.testing.assert_close(values[:-1], law_statistics(law)(law.D))
    assert float(values[-1]) == float(law.D[0, 0])
    assert len(gs.scan_labels(law)) == values.shape[0]


def test_compare_gives_ratios_with_the_se_carried_over():
    law = predicted_law(gs.smoke_exp(16), 0)
    run = gibbs.run_chains(
        gibbs.problem_from_config(law.cfg, law.dataset),
        gibbs.monitor_frame(law.dataset), 16, 10, 400, seed=0,
    )  # fmt: skip
    refs = {"predicted": law.D.numpy(), "half": 0.5 * law.D.numpy()}
    rows = gs.compare(run, law, refs)
    q0 = rows[-1]
    assert q0.statistic == "q0 power, mode 1"
    assert q0.ratio["half"] == pytest.approx(2 * q0.ratio["predicted"], rel=1e-12)
    assert q0.ratio_se["predicted"] == pytest.approx(q0.se / float(law.D[0, 0]), rel=1e-12)


def test_linear_ring_is_in_the_large_n_regime():
    """linear_ring (N 512, beta 10, K 3): the exact posterior lies within the preset's accuracy
    budget (one delta-method SE at B_max = 4 x 32) of `predicted_spectra` on every primary
    statistic, allowing 3 Monte Carlo SEs of the exact value. The data term moves the same
    statistics by many budgets, so the test has power."""
    law = predicted_law(preset("linear_ring"), 0)
    problem = gibbs.problem_from_config(law.cfg, law.dataset)
    run = gibbs.run_chains(problem, gibbs.monitor_frame(law.dataset), 128, 50, 400, 0, CUDA)
    est = gibbs.chain_estimate(run, law_statistics(law))
    predicted = law_statistics(law)(law.D)
    budget = budget_se(law, base_B=32)
    excess = (est.value - predicted).abs() - 3 * est.se
    assert (excess <= budget).all(), (est.value - predicted) / budget
    prior = gs.denominators(law, law.D.numpy())["prior"]
    moved = (law_statistics(law)(torch.as_tensor(prior)) - predicted).abs() / budget
    assert moved[0] > 10  # R(1)/R(0) of mode 1: the data term is far outside the budget


def test_fit_remainder_recovers_known_coefficients_and_rejects_a_wrong_form():
    N = np.array([16.0, 32, 64, 128, 256, 512])
    se = np.full(N.shape, 1e-3)
    r = (-1.5 + 1.4 * np.log(N)) / N  # exact data of the log form
    fit = gs.fit_remainder(N, r, se, "(a + b ln N)/N")
    np.testing.assert_allclose(fit.coef, [-1.5, 1.4], rtol=1e-10)
    assert fit.chi2 < 1e-12 and fit.dof == 4 and fit.p > 0.99
    assert gs.fit_remainder(N, r, se, "a/N").p < 1e-6
    with pytest.raises(ValueError, match="cannot test"):
        gs.fit_remainder(N[:2], r[:2], se[:2], "a/N + d")


def test_fit_remainder_validates_its_input():
    N = np.array([16.0, 32, 64, 128])
    r, se = 1 / N, np.full(4, 1e-3)
    with pytest.raises(ValueError, match="unknown form"):
        gs.fit_remainder(N, r, se, "a/N^3")
    with pytest.raises(ValueError, match="one length"):
        gs.fit_remainder(N, r[:3], se, "a/N")
    for bad in (0.0, -1e-3, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            gs.fit_remainder(N, r, np.array([1e-3, bad, 1e-3, 1e-3]), "a/N")


def test_cut_fits_find_an_offset_and_extrapolate_with_the_fit_covariance():
    N = np.array([16.0, 32, 64, 128, 256, 512])
    se = np.full(N.shape, 1e-3)
    r = 2.0 / N + 0.004  # a known offset
    fits = gs.fit_remainder_cuts(N, r, se, cuts=(16, 128))
    by = {(cut, fit.form): fit for cut, fit in fits}
    np.testing.assert_allclose(by[(16, "a/N + d")].coef, [2.0, 0.004], rtol=1e-10)
    assert by[(16, "a/N")].p < 1e-6  # no vanishing form without the offset fits
    assert (128, "a/N + b/N^2 + d") not in by  # three points, three coefficients: no test
    value, err = gs.extrapolate(by[(16, "a/N + d")], 1024)
    assert value == pytest.approx(2.0 / 1024 + 0.004, rel=1e-10)
    fit = by[(16, "a/N + d")]
    x = np.array([1 / 1024, 1.0])
    assert err == pytest.approx(np.sqrt(x @ fit.cov @ x), rel=1e-12)


def test_design_cov_is_the_fit_covariance_and_shrinks_with_a_new_point():
    N = np.array([64.0, 128, 256, 512])
    se = np.array([1e-3, 1e-3, 1.2e-3, 1.3e-3])
    fit = gs.fit_remainder(N, 3 / N + 0.002, se, "a/N + d")
    np.testing.assert_allclose(gs.design_cov(N, se, "a/N + d", [], []), fit.cov, rtol=1e-12)
    more = gs.design_cov(N, se, "a/N + d", [2048.0], [1e-3])
    assert np.sqrt(more[1, 1]) < fit.se[1]
