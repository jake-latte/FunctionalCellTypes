"""The derived numbers of `scripts/linear_variants_summary.py` that are not plain ranges."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import linear_variants_summary as lvs


def test_the_ratio_per_doubling_is_each_value_over_the_next_in_order_of_n():
    rows = [{"N": 256, "c": 1.0}, {"N": 64, "c": 8.0}, {"N": 128, "c": 2.0}]
    assert lvs.ratios_per_doubling(rows, "c") == [4.0, 2.0]


def test_the_ratio_per_doubling_refuses_widths_that_do_not_double():
    with pytest.raises(ValueError, match="double"):
        lvs.ratios_per_doubling([{"N": 64, "c": 1.0}, {"N": 192, "c": 1.0}], "c")
