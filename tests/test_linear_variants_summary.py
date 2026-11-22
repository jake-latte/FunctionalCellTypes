"""The derived numbers of `scripts/linear_variants_summary.py` that are not plain ranges."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import linear_variants_summary as lvs


def test_the_ratio_per_doubling_is_each_value_over_the_next_in_order_of_n():
    rows = [{"N": 256, "c": 1.0}, {"N": 64, "c": 8.0}, {"N": 128, "c": 2.0}]
    assert lvs.ratios_per_doubling(rows, "c") == [4.0, 2.0]


def _row(**values) -> dict:
    """A summary row with every column the tables read, the given ones set and the rest 1."""
    names = [
        "single_test_mse", "post_test_mse", "post_test_mse_se", "train_mean_predictor_test_mse",
        "zero_predictor_test_mse", "margin_se", "phi_of_learned", "trace", "trace_se",
        "trace_mf", "trace_prior", "trace_z", "mir_corrected", "mir_corrected_se",
        "mir_corrected_prior", "mir_corrected_prior_se", "alignment", "alignment_prior",
        "mi_contrast", "mi_contrast_prior",
        *(f"{d}{s}" for d in ("phi", "outputs") for s in ("", "_raw", "_noise", "_lo", "_hi", "_z")),
    ]  # fmt: skip
    return {"regime": "finite", "task": "(ii)", "N": 128, **dict.fromkeys(names, 1.0), **values}


def test_the_report_tables_show_each_setting_with_its_interval_and_z():
    row = _row(phi=0.0113, phi_lo=0.0029, phi_hi=0.0157, phi_z=2.14, post_test_mse=0.25,
               zero_predictor_test_mse=1.0, mir_corrected=0.62, mir_corrected_prior=0.60,
               mir_corrected_se=0.003, mir_corrected_prior_se=0.004)  # fmt: skip
    text = lvs.report_tables([row])
    assert "| finite | (ii) | 128 |" in text
    assert "1.13% [0.29%, 1.57%], z +2.14" in text
    assert "| 25.0% |" in text  # unexplained: posterior mse over the zero predictor's
    assert "| +4.0 |" in text  # MIR gap 0.02 over its SE 0.005


def test_the_ratio_per_doubling_refuses_widths_that_do_not_double():
    with pytest.raises(ValueError, match="double"):
        lvs.ratios_per_doubling([{"N": 64, "c": 1.0}, {"N": 192, "c": 1.0}], "c")
