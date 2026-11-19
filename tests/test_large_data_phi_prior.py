"""A known answer for the notebook's Phi-against-N reading: the linear network (phi = id) under
its own prior, where the theory is exact.

With first-layer weights U_id iid N(0, 1 / weight_lambda) (the loss carries the weight prior
weight_lambda / (2 beta) |W|^2 and the law is exp(-beta L)) and h_i^mu = sum_d U_id x_d^mu /
sqrt(D),

    E Phi^{mu nu} = (1/N) sum_i E h_i^mu h_i^nu = x^mu . x^nu / (D weight_lambda),

for every N. The preset's teacher has x = W_X z with a Gaussian W_X (D x K) and K fixed, so
x^mu . x^nu / D -> sigma_W^2 z^mu . z^nu stays O(1) as D = N grows: the Phi summaries are O(1)
(slope 0) at the prior. The test draws the weights from the config's weight_lambda (4, not the
preset's 1, so the factor is tested), loads them into an EnsembleMLP and measures Phi through
`ld.hidden_features`, `ld.phi_summary_from_features` and `ld.phi_scaling_from_summaries`; the
trained-run path through `lv.phi_scaling` is checked in test_large_data_view.py. The posterior
under data has no closed form in this repo, so the notebook states only this expectation."""

import numpy as np
import pytest
import torch

from fct import large_data as ld
from fct.data import make_dataset
from fct.exp import expand, preset, setting_config
from fct.train import make_net_from_config

WIDTHS = (64, 128, 256, 512, 1024)  # the preset's five widths
B, S = 8, 2
WEIGHT_LAMBDA = 4.0  # not 1, so the 1 / weight_lambda in the prior variance is tested


def _prior_summaries_and_expected(N: int, seed: int):
    """The Phi summaries of B x S prior draws at width N, and the exact expectation of
    diag_mean, mean_mu |x_mu|^2 / (D weight_lambda), of the preset's data at that width.

    The draws are the weights of an EnsembleMLP built from the config (so its activation, sizes
    and layer layout are the library's), each weight N(0, 1 / weight_lambda) with
    weight_lambda read from the config, and Phi's features come from `ld.hidden_features`."""
    exp = preset("large_data")
    cfg = setting_config(exp, expand(exp)[WIDTHS.index(N)])
    cfg = cfg.model_copy(
        update={
            "dtype": "float64",
            "train": cfg.train.model_copy(update={"weight_lambda": WEIGHT_LAMBDA}),
        }
    )
    assert cfg.net.N == N and cfg.train.weight_lambda == WEIGHT_LAMBDA
    cpu, f64 = torch.device("cpu"), torch.float64
    X = make_dataset(cfg.data, cpu, f64).x
    D = X.shape[1]
    net = make_net_from_config(cfg, D, D, cpu, f64)
    gen = torch.Generator().manual_seed(seed)
    scale = 1 / np.sqrt(cfg.train.weight_lambda)
    features = []
    for _ in range(S):
        draw = {
            name: scale * torch.randn(value.shape, generator=gen, dtype=f64)
            for name, value in net.state_dict().items()
        }
        net.load_state_dict(draw)
        features.append(ld.hidden_features(net, X))  # (B, P, N)
    F = torch.stack(features, dim=1)  # (B, S, P, N)
    expected = float((X.square().sum(1) / (D * cfg.train.weight_lambda)).mean())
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
