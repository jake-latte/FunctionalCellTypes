"""A known answer for the notebook's Phi-against-N reading: the linear network (phi = id) under
its own prior, where the theory is exact.

With first-layer weights U_id iid N(0, 1) (the preset's prior: weight_lambda = 1 gives variance
1 / weight_lambda) and h_i^mu = sum_d U_id x_d^mu / sqrt(D),

    E Phi^{mu nu} = (1/N) sum_i E h_i^mu h_i^nu = x^mu . x^nu / D,

for every N. The preset's teacher has x = W_X z with a Gaussian W_X (D x K) and K fixed, so
x^mu . x^nu / D -> sigma_W^2 z^mu . z^nu stays O(1) as D = N grows: the Phi summaries are O(1)
(slope 0) at the prior. The posterior under data has no closed form in this repo, so the
notebook states only this expectation; here the pipeline is checked to recover it."""

import numpy as np
import pytest
import torch

from fct import large_data as ld
from fct.data import make_dataset
from fct.exp import expand, preset, setting_config

WIDTHS = (64, 128, 256, 512, 1024)  # the preset's five widths
B, S = 8, 2


def _prior_summaries_and_expected(N: int, seed: int):
    """The Phi summaries of B x S prior draws at width N, and the exact expectation of
    diag_mean, mean_mu |x_mu|^2 / D, of the preset's data at that width."""
    exp = preset("large_data")
    cfg = setting_config(exp, expand(exp)[WIDTHS.index(N)])
    cfg = cfg.model_copy(update={"dtype": "float64"})
    assert cfg.net.N == N
    X = make_dataset(cfg.data, torch.device("cpu"), torch.float64).x
    P, D = X.shape
    gen = torch.Generator().manual_seed(seed)
    U = torch.randn(B, S, N, D, generator=gen, dtype=torch.float64)
    F = torch.einsum("bsid,pd->bspi", U, X) / np.sqrt(D)  # phi = id
    expected = float((X.square().sum(1) / D).mean())
    return ld.phi_summary_from_features(F), expected


@pytest.fixture(scope="module")
def prior():
    results = [_prior_summaries_and_expected(N, seed=i) for i, N in enumerate(WIDTHS)]
    summaries, expected = zip(*results)
    return summaries, np.array(expected)


def test_the_diagonal_mean_of_phi_at_the_prior_is_the_exact_expectation_at_every_width(prior):
    summaries, expected = prior
    scaling = ld.phi_scaling_from_summaries(WIDTHS, summaries)
    z = (scaling.values["diag_mean"] - expected) / scaling.ses["diag_mean"]
    assert np.all(np.abs(z) < 4), z


def test_the_fitted_slopes_at_the_prior_are_zero_within_their_intervals_and_not_one_half(prior):
    """Five widths, so the t quantile is 3.18; with three it is 12.7 and no slope is excluded."""
    summaries, _ = prior
    scaling = ld.phi_scaling_from_summaries(WIDTHS, summaries)
    for name in ("diag_mean", "fro_over_P", "lambda_max_over_P"):
        lo, hi = scaling.slope_intervals[name]
        assert lo <= 0.0 <= hi, (name, lo, hi)
        assert hi < 0.5 and lo > -0.5, (name, lo, hi)  # the contrast slopes are excluded
