"""The ring ensembles against two predictions: `predicted_spectra` and the finite-gamma mean field.

Ground truth first. Synthetic ensembles are drawn from a KNOWN spectrum D_true, each member's
tuning maps a real stationary Gaussian field of that spectrum (the law the delta-method SEs
assume, `tests.spectrum_helpers.gaussian_field`), through the same `mode_spectra` call the
monitor makes. The comparison (`fct.linear_ring.compare_predictions`) must then:
- recover D_true's statistics (lag1, lagl, band, the ratio and the q = 0 shares), with a
  delta-method SE at D_true equal to their spread across ensembles;
- falsify a prediction equal to D_true at no more than the rule's nominal rate;
- reject a wrong prediction at the rate its shift in SEs implies.
The two truths are the setting's `predicted_spectra` and its finite-gamma mean field
(`fct.ring_meanfield.solve_spectra`), each in turn, with the other as the second prediction.

Then the I/O: the mean field read from the cached theory solve of an experiment
(`fct.ring_meanfield.cached_theory_spectra`, `fct.ring_view.mean_field_spectra`) equals a fresh
solve, and the view's table and the script print the comparison of a trained ROOT.
"""

import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pytest
import torch

import fct.linear_meanfield as lin
from fct import linear_ring as lr
from fct import ring_meanfield as rm
from fct import ring_view as rv
from fct.cli import main
from fct.exp import preset
from fct.spectrum import mode_spectra
from tests.spectrum_helpers import gaussian_field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import ring_ensembles_vs_theory as script

PRESET = "linear_ring_tiny"
WHITENED = 3
N_ENSEMBLES = 200  # replicate ensembles of B = 256 members each
# The wrong prediction is the mean field's correction to `predicted_spectra` amplified WRONG_GAIN
# times: its statistics then sit 0.2 to 3.3 delta-method SEs from either truth at B = 256, so the
# rejection rates span 0 to about two thirds, where a measured rate is informative.
WRONG_GAIN = 5.0
# The seed of each truth's draw of members (any fixed values; these are the ones the numbers in
# the docstrings and docs/results/ring_ensembles_vs_theory_2026-11.md were measured with). The
# bootstrap of ensemble r is seeded with r.
DRAW_SEED = {"predicted_spectra": 17, "mean field": 10}
F64 = torch.float64


def _ensembles(law: lr.Law, D: torch.Tensor, seed: int) -> torch.Tensor:
    """(N_ENSEMBLES, B, K, N): latent rows of `mode_spectra` of members h = U t, t from D."""
    t = gaussian_field(D, N_ENSEMBLES * law.B, torch.Generator().manual_seed(seed))
    spectra = mode_spectra(law.U @ t, law.U)[:, :-1]
    return spectra.reshape(N_ENSEMBLES, law.B, *D.shape)


@pytest.fixture(scope="module")
def law() -> lr.Law:
    return lr.predicted_law(preset(PRESET), WHITENED)


@pytest.fixture(scope="module")
def spectra(law) -> dict[str, torch.Tensor]:
    """The three spectra of the ground-truth tests: `predicted_spectra`, the mean field at the
    preset's gamma, and the wrong prediction."""
    mean_field = torch.from_numpy(rm.solve_spectra(law.cfg, law.dataset).D)
    wrong = law.D + WRONG_GAIN * (mean_field - law.D)
    assert (wrong > 0).all()
    return {"predicted_spectra": law.D, "mean field": mean_field, "wrong": wrong}


@pytest.fixture(scope="module", params=["predicted_spectra", "mean field"])
def compared(request, law, spectra) -> tuple[str, list[lr.TheoryComparison]]:
    """The truth's name and the comparison of each of N_ENSEMBLES ensembles drawn from it with
    all three spectra."""
    truth = request.param
    drawn = _ensembles(law, spectra[truth], seed=DRAW_SEED[truth])
    return truth, [
        lr.compare_predictions(law, drawn[r], spectra, seed=r) for r in range(N_ENSEMBLES)
    ]


def _check(comparison: lr.TheoryComparison, name: str) -> lr.PredictionCheck:
    return next(c for c in comparison.checks if c.name == name)


def _stack(comparisons, field: str, name: str | None = None) -> torch.Tensor:
    if name is None:
        return torch.stack([getattr(c, field) for c in comparisons])
    return torch.stack([getattr(_check(c, name), field) for c in comparisons])


# ------------------------------------------------------------------ the statistics compared
def test_the_compared_statistics_are_the_primary_ones_then_the_q0_shares(law):
    K = law.D.shape[0]
    stats = lr.compared_list(K)
    assert stats[: 3 * K + 1] == lr.statistic_list(K)
    assert stats[3 * K + 1 :] == [lr.Statistic("share0", k) for k in range(1, K + 1)]
    values = lr.compared_statistics(law)(law.D)
    torch.testing.assert_close(values[: 3 * K + 1], lr.law_statistics(law)(law.D), rtol=0, atol=0)
    torch.testing.assert_close(
        values[3 * K + 1 :], lr.share0_statistic(law.keep)(law.D), rtol=0, atol=0
    )


def test_the_generic_delta_method_leaves_the_primary_ses_unchanged(law):
    generic = lr.delta_method_se_of(lr.law_statistics(law), law.D, law.B)
    assert torch.equal(generic, lr.delta_method_se(law))


def test_a_comparison_refuses_spectra_of_the_wrong_shape(law):
    members = torch.ones(4, *law.D.shape, dtype=F64)
    with pytest.raises(ValueError, match="prediction 'flat'"):
        lr.compare_predictions(law, members, {"flat": torch.ones(3, dtype=F64)})
    with pytest.raises(ValueError, match="at least one prediction"):
        lr.compare_predictions(law, members, {})
    with pytest.raises(ValueError, match="members"):
        lr.compare_predictions(law, members[:1], {"law": law.D})


# ------------------------------------------------------------------ ground truth
def test_the_comparison_recovers_the_statistics_of_the_true_spectrum(law, spectra, compared):
    """The member-mean statistics average to the truth's within 4 SE / sqrt(N_ENSEMBLES) (the
    O(1/B) bias of a ratio of means is far below that), their spread across ensembles is the
    delta-method SE at the truth (a spread over 200 ensembles has a 5% relative SE: allow
    three), and each prediction's column is its own statistics."""
    truth, comparisons = compared
    statistics = lr.compared_statistics(law)
    expected = statistics(spectra[truth])
    values = _stack(comparisons, "values")
    delta_se = _check(comparisons[0], truth).delta_se
    assert ((values.mean(0) - expected).abs() <= 4 * delta_se / N_ENSEMBLES**0.5).all()
    torch.testing.assert_close(values.std(0), delta_se, rtol=0.15, atol=0)
    for name, D in spectra.items():
        torch.testing.assert_close(_check(comparisons[0], name).predicted, statistics(D))
        torch.testing.assert_close(
            _check(comparisons[0], name).delta_se, lr.delta_method_se_of(statistics, D, law.B)
        )


def test_the_bootstrap_se_the_rule_uses_is_calibrated(law, spectra, compared):
    """The 3-SE rule divides by the bootstrap SE, so that SE must be the true one. Its mean over
    the ensembles is within 5% of the delta-method SE at the truth on every statistic (measured
    0.98-1.00; the mean of 200 bootstrap SEs has a noise well under 1%), and within 12% of the
    spread of the statistic across ensembles (measured 0.94-1.10; the spread itself has a 5%
    relative SE at 200 ensembles), 7% averaged over the statistics (measured 1.05 and 1.00)."""
    truth, comparisons = compared
    mean_se = _stack(comparisons, "se").mean(0)
    delta_se = lr.delta_method_se_of(lr.compared_statistics(law), spectra[truth], law.B)
    torch.testing.assert_close(mean_se, delta_se, rtol=0.05, atol=0)
    ratio = mean_se / _stack(comparisons, "values").std(0)
    assert ((ratio - 1).abs() <= 0.12).all(), ratio
    assert abs(float(ratio.mean()) - 1) <= 0.07, ratio


def test_a_prediction_equal_to_the_truth_is_falsified_at_no_more_than_the_nominal_rate(compared):
    """Each statistic is falsified by the experiments' rule (|observed - predicted| > 3
    bootstrap SEs) with probability 2 Phi(-3) = 0.27% when the prediction is true: 0.54 of
    N_ENSEMBLES expected per statistic. The bound is 4 of 200 per statistic: exceeding it
    (X >= 5) has probability 2.4e-4 at the nominal rate and 4.9e-3 at twice it, which leaves
    room for the bootstrap SE's own noise (measured: at most 3). The pipeline rule (3 x 1.35 delta-method SEs, and the bootstrap SE below 1.35 of
    them) never fails a true prediction."""
    truth, comparisons = compared
    falsified = _stack(comparisons, "disagree", truth).sum(0)
    assert (falsified <= 4).all(), falsified
    assert not _stack(comparisons, "pipeline_fails", truth).any()


def test_a_wrong_prediction_is_rejected_at_the_rate_its_shift_implies(law, spectra, compared):
    """A prediction whose statistic sits delta = shift / SE from the truth is falsified with
    probability Phi(-3 - delta) + Phi(-3 + delta) (a normal member mean, its SE known). The
    measured rate over N_ENSEMBLES must match it per statistic within 3 binomial SEs plus 0.02.

    What this can and cannot detect. At the strongly shifted statistics (expected rate 0.25-0.63)
    the tolerance is 0.11-0.13, so it catches an SE miscalibrated by about 10% (an SE 10% too
    large turns the 0.63 of a 3.3-SE shift into 0.50) or a rule applied at the wrong number of
    SEs, but not a few-percent bias. The measured rates do sit systematically off the normal
    prediction (below it by up to 0.07 with predicted_spectra as the truth, mostly above it by
    up to 0.065 with the mean field as the truth), within the tolerance; the skew of the
    ratio-of-means statistics, which the normal approximation ignores, and the bootstrap SE's
    few-percent excess over the spread (`test_the_bootstrap_se_the_rule_uses_is_calibrated`)
    are the likely causes."""
    truth, comparisons = compared
    statistics = lr.compared_statistics(law)
    delta_se = lr.delta_method_se_of(statistics, spectra[truth], law.B)
    shift = ((statistics(spectra["wrong"]) - statistics(spectra[truth])) / delta_se).abs()
    assert shift.max() > 2.5 and shift.min() < 1.0  # the rates span the informative range
    n = lr.FALSIFY_N_SE
    expected = torch.special.ndtr(-n - shift) + torch.special.ndtr(-n + shift)
    measured = _stack(comparisons, "disagree", "wrong").to(F64).mean(0)
    binomial_se = (expected * (1 - expected) / N_ENSEMBLES).sqrt()
    tolerance = 3 * binomial_se + 0.02
    assert ((measured - expected).abs() <= tolerance).all(), (measured, expected)


def test_the_rejection_rate_rises_with_the_shift(law, spectra, compared):
    """Wherever two statistics' expected rejection rates differ by more than 4 combined binomial
    SEs, the one shifted further is rejected more often: the rule's power is ordered by the
    shift in SEs, whatever the statistic. At least five such pairs must exist, so the check has
    something to order."""
    truth, comparisons = compared
    statistics = lr.compared_statistics(law)
    delta_se = lr.delta_method_se_of(statistics, spectra[truth], law.B)
    shift = ((statistics(spectra["wrong"]) - statistics(spectra[truth])) / delta_se).abs()
    n = lr.FALSIFY_N_SE
    expected = torch.special.ndtr(-n - shift) + torch.special.ndtr(-n + shift)
    measured = _stack(comparisons, "disagree", "wrong").to(F64).mean(0)
    variance = expected * (1 - expected) / N_ENSEMBLES
    gap = expected[:, None] - expected[None, :]
    separated = gap > 4 * (variance[:, None] + variance[None, :]).sqrt()
    assert int(separated.sum()) >= 5
    assert (measured[:, None] > measured[None, :])[separated].all(), (measured, expected)


def test_the_wrong_prediction_is_flagged_in_most_ensembles(compared):
    """At least one statistic of the wrong prediction is falsified in most ensembles drawn from
    either truth (its largest shift is about 3 SE from both)."""
    _, comparisons = compared
    flagged = _stack(comparisons, "disagree", "wrong").any(-1).to(F64).mean()
    assert flagged > 0.5


# ------------------------------------------------------------------ the cached theory
@pytest.fixture(scope="module")
def ring_root(tmp_path_factory) -> Path:
    """linear_ring_tiny at B = 8 trained briefly on its diagonal (settings 0 and 3), and the
    theory solved for setting 3 only."""
    root = tmp_path_factory.mktemp("ring_vs_theory")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # 32 x 16 matrices: one thread is faster
    sets = ["B=8", "n_epochs=200", "monitor_int=100", "log_int=100", "save_int=100"]
    try:
        args = ["exp", "init", str(root), "--preset", PRESET]
        assert main(args + [a for s in sets for a in ("--set", s)]) == 0
        for index in ("0", "3"):
            assert main(["exp", "run", str(root), "--index", index]) == 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
            assert main(["exp", "run", str(root), "--index", "3", "--stage", "solve"]) == 0
    finally:
        torch.set_num_threads(threads)
    return root


def _run(root: Path, index: int) -> rv.RingRun:
    return next(r for r in rv.load_ring_settings(root) if r.chosen.setting.index == index)


def test_the_cached_theory_gives_the_mean_field_spectra_of_a_fresh_solve(ring_root):
    run = _run(ring_root, WHITENED)
    cached = rv.mean_field_spectra(run, log=lambda _: None)
    fresh = torch.from_numpy(rm.solve_spectra(run.law.cfg, run.law.dataset).D)
    torch.testing.assert_close(cached, fresh, rtol=1e-8, atol=0)
    assert ((cached / run.law.D - 1).abs().max()) > 1e-3  # the readout term is in it


def test_a_cached_theory_of_another_problem_is_refused(ring_root):
    run = _run(ring_root, WHITENED)
    theory = rv.load_ring_theory(run, log=lambda _: None)
    other = replace(theory, C=1.01 * theory.C, Phi=1.01 * theory.Phi)
    with pytest.raises(ValueError, match="does not rebuild"):
        rm.cached_theory_spectra(run.law.cfg, run.law.dataset, other)
    poisoned = replace(theory, C=torch.full_like(theory.C, float("nan")))
    with pytest.raises(ValueError, match="does not rebuild.*C nan"):
        rm.cached_theory_spectra(run.law.cfg, run.law.dataset, poisoned)
    isotropic = replace(theory, spatial=None)
    with pytest.raises(ValueError, match="spatial"):
        rm.cached_theory_spectra(run.law.cfg, run.law.dataset, isotropic)


def test_the_view_compares_a_run_with_both_predictions(ring_root):
    run = _run(ring_root, WHITENED)
    comparison = rv.compare_with_theory(run, log=lambda _: None)
    assert [c.name for c in comparison.checks] == [rv.PREDICTED, rv.MEAN_FIELD]
    assert comparison.B == 8
    torch.testing.assert_close(
        comparison.checks[0].predicted, lr.compared_statistics(run.law)(run.law.D)
    )
    mean_field = rv.mean_field_spectra(run, log=lambda _: None)
    torch.testing.assert_close(
        comparison.checks[1].predicted, lr.compared_statistics(run.law)(mean_field)
    )


def test_the_theory_table_has_a_row_per_statistic_with_both_predictions(ring_root):
    run = _run(ring_root, WHITENED)
    comparison = rv.compare_with_theory(run, log=lambda _: None)
    table = rv.theory_table(comparison, run.law.ell)
    lines = [ln for ln in table.splitlines() if ln.startswith("|")]
    header, rows = lines[0], lines[2:]
    assert len(rows) == len(comparison.stats) == 9
    assert "predicted_spectra" in header and "mean field" in header
    first = [c.strip() for c in rows[0].strip("|").split("|")]
    assert first[:2] == ["R(1)/R(0)", "1"]
    assert float(first[2]) == pytest.approx(float(comparison.values[0]), abs=5e-6)
    assert float(first[4]) == pytest.approx(float(comparison.checks[0].predicted[0]), abs=5e-6)
    assert "q = 0 share" in rows[-1]


def test_theory_tables_report_an_unsolved_and_an_untrained_setting(ring_root):
    runs = {r.chosen.setting.index: r for r in rv.load_ring_settings(ring_root)}
    text = rv.theory_tables({"a": runs[0], "b": runs[3], "c": runs[1]}, log=lambda _: None)
    assert f"`python -m fct exp run {ring_root} --index 0 --stage solve`" in text
    assert "**Not trained**" in text and "setting 1" in text
    assert text.count("| R(1)/R(0) | 1 |") == 1  # one table, setting 3's


def test_the_script_prints_and_writes_the_comparison(ring_root, tmp_path, capsys):
    out = tmp_path / "table.md"
    csv_out = tmp_path / "table.csv"
    assert script.main([str(ring_root), "--out", str(out), "--csv", str(csv_out)]) == 0
    printed = capsys.readouterr().out
    assert "| R(1)/R(0) | 1 |" in printed and out.read_text() in printed
    rows = csv_out.read_text().splitlines()
    assert rows[0].startswith("index,parametrisation,lr,B,statistic,mode,observed,se")
    assert len(rows) == 1 + 9 * 2  # setting 3: nine statistics against two predictions
    assert all(row.startswith("3,whitened,") for row in rows[1:])


def test_the_script_writes_n_a_for_a_zero_se_as_the_view_does():
    assert script.z_text(1.5, 1.0, 0.0) == "n/a" == rv._z(1.5, 1.0, 0.0)
    assert script.z_text(1.5, 1.0, 0.25) == "2.0000"


def test_the_tables_use_the_comparisons_given_and_refuse_a_missing_one(ring_root):
    runs = {r.chosen.setting.index: r for r in rv.load_ring_settings(ring_root)}
    shown = {"whitened": runs[WHITENED]}
    comparisons = rv.compare_runs(shown, seed=5, log=lambda _: None)
    assert list(comparisons) == ["whitened"]
    table = rv.theory_table(comparisons["whitened"], runs[WHITENED].law.ell)
    assert rv.theory_tables(shown, comparisons=comparisons).endswith(table)
    with pytest.raises(ValueError, match="no comparison was given"):
        rv.theory_section(runs[WHITENED], None)
