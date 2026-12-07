"""The toy notebook's sections (`fct.toy_report`) on the `toy_tiny` experiment trained through
the CLI (`toy_tiny_root`): every section of a done two-sector setting, a partial one and a
one-sector one yields its text and figures, and says what it cannot show."""

import pytest
from matplotlib.figure import Figure

from fct.toy_report import (
    MIR_UNAVAILABLE,
    chain_items,
    check_member,
    covariance_items,
    loss_items,
    mir_items,
    mixing_items,
    output_items,
    overview_items,
    rate_items,
    sector_weight_items,
    seed_items,
    temperature_items,
    tuning_average_items,
    tuning_items,
    weight_items,
)
from fct.toy_view import load_overview, load_toy_exp, load_toy_setting
from tests.conftest import TOY_TINY_DONE, TOY_TINY_PARTIAL, TOY_TINY_PARTIAL_STEP

ISO, TWO_LAMBDA = TOY_TINY_DONE


def _data(root, index):
    root, exp, settings = load_toy_exp(root)
    return load_toy_setting(root, exp, settings[index])


def _texts(items) -> str:
    return "\n".join(i for i in items if isinstance(i, str))


def _figures(items) -> int:
    return sum(isinstance(i, Figure) for i in items)


SECTIONS = {
    "loss": (loss_items, 1),
    "mir": (mir_items, 1),
    "tuning_average": (tuning_average_items, 2),
    "covariance": (covariance_items, 1),
    "sector_weights": (sector_weight_items, 1),
    "mixing": (mixing_items, 1),
    "rates": (rate_items, 1),
    "chain": (chain_items, 1),
    "temperature": (temperature_items, 1),
    "output": (output_items, 1),
}


@pytest.fixture(scope="module")
def two_lambda(toy_tiny_root):
    return _data(toy_tiny_root, TWO_LAMBDA)


@pytest.mark.parametrize("name", SECTIONS)
def test_every_section_of_a_done_two_sector_setting_draws(two_lambda, name):
    items_of, n_figures = SECTIONS[name]
    items = items_of(two_lambda)
    assert _figures(items) == n_figures
    assert _texts(items) and "PARTIAL" not in _texts(items)


def test_the_member_sections_name_the_member_and_draw(two_lambda):
    tuning = tuning_items(two_lambda, 1, per_sector=1)
    assert "Member 1" in _texts(tuning) and _figures(tuning) == 1
    assert "most mixed" in _texts(tuning) or _texts(tuning).count("rank 1") == 2
    weights = weight_items(two_lambda, 0)
    assert _figures(weights) == 3  # the member's two bases, every member, the Gram
    assert "gauge" in _texts(weights)
    with pytest.raises(IndexError, match="MEMBER 2"):
        check_member(two_lambda, 2)


def test_the_seed_section_compares_members_and_draws_each_2d_sector(two_lambda):
    items = seed_items(two_lambda)
    assert "between - null" in _texts(items) and "18 degrees" in _texts(items)
    assert "chain samples" in _texts(items)
    assert _figures(items) == 2  # two 2-d sectors


def test_the_mir_is_computed_from_every_chain_sample(two_lambda):
    text = _texts(mir_items(two_lambda))
    assert "3 chain samples" in text and "no MIR monitor" in text


def test_a_partial_setting_is_labelled_in_every_title(toy_tiny_root):
    data = _data(toy_tiny_root, TOY_TINY_PARTIAL)
    figure = loss_items(data)[1]
    assert f"PARTIAL: step {TOY_TINY_PARTIAL_STEP} of 300" in figure.get_suptitle()
    chain = chain_items(data)
    assert "2 chain samples" in _texts(chain) and _figures(chain) == 1


def test_a_single_sector_says_why_the_mir_and_mixing_are_not_shown(toy_tiny_root):
    data = _data(toy_tiny_root, ISO)
    assert mir_items(data) == [MIR_UNAVAILABLE]
    assert "0 by definition" in _texts(mixing_items(data))
    assert "1 by construction" in _texts(sector_weight_items(data))
    assert _figures(tuning_items(data, 0)) == 1  # the 4-d sector is sliced in a plane
    assert "d > 2" in _texts(tuning_items(data, 0))
    assert _figures(seed_items(data)) == 0  # no 2-d sector to draw
    assert "mixing" not in _texts(chain_items(data))  # 0 by definition, not a drift to check


def test_the_overview_items_count_the_statuses(toy_tiny_root):
    items = overview_items(load_overview(toy_tiny_root))
    assert items[0].startswith("9 settings: 2 done, 1 partial, 6 missing")
