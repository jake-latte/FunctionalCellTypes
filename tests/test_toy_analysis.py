"""The toy-model measures (fct.toy_analysis) on hand-built encoders with known answers.

Every encoder is built in the sector basis (U~, rows = neurons) and rotated into data
coordinates by W = U~ S^T, so the measures have to undo a random S to recover the values.
"""

import math

import numpy as np
import pytest
import torch

from fct.activations import get_phi
from fct.config import Config, DataConfig, save_config
from fct.data import make_dataset
from fct.toy_analysis import (
    Sectors,
    active_neurons,
    cross_sector_mixing,
    effective_support,
    frame_angles,
    hidden_rates,
    load_toy_run,
    loading_norms,
    loading_similarity,
    mixing_summary,
    negativity,
    network_support,
    nonneg_fraction,
    off_block_mass,
    predicted_bias,
    predicted_sector_weights,
    prior_shift,
    required_bias,
    sector_block_anisotropy,
    sector_data_stats,
    sector_gram,
    sector_weights,
    seed_comparison,
    summarise_members,
    toy_encoders,
    toy_measures,
    toy_sectors,
    weight_ratios,
)

CPU, F64 = torch.device("cpu"), torch.float64
ID = get_phi("id")


def _rotation(k: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(k, k, dtype=F64, generator=gen))
    return q * torch.sign(torch.diagonal(r))


def _sectors(dims, seed: int = 0) -> Sectors:
    return Sectors(S=_rotation(sum(dims), seed), dims=tuple(dims))


def _to_data(u_tilde: torch.Tensor, sectors: Sectors) -> torch.Tensor:
    """Data-coordinate encoder W of sector-basis loadings U~ (U~ = W S)."""
    return u_tilde @ sectors.S.T


def _rot2(theta: float) -> torch.Tensor:
    c, s = math.cos(theta), math.sin(theta)
    return torch.tensor([[c, -s], [s, c]], dtype=F64)


def _disentangled(dims, q) -> torch.Tensor:
    """Sector-basis loadings with Q~ = blockdiag(q_a I): per sector, 2 d_a neurons on
    +-sqrt(q_a / 2) e_j, each loading a single sector; plus one silent neuron."""
    k = sum(dims)
    rows, start = [], 0
    for d, qa in zip(dims, q, strict=True):
        for j in range(d):
            for sign in (1.0, -1.0):
                row = torch.zeros(k, dtype=F64)
                row[start + j] = sign * math.sqrt(qa / 2)
                rows.append(row)
        start += d
    rows.append(torch.zeros(k, dtype=F64))
    return torch.stack(rows)


# ----------------------------------------------------------------------------- (a) disentangled
DIMS = (2, 1, 3)
Q_TRUE = (0.5, 2.0, 1.25)


def test_a_disentangled_encoder_is_block_diagonal_with_its_weights():
    sec = _sectors(DIMS)
    W = _to_data(_disentangled(DIMS, Q_TRUE), sec)
    gram = sector_gram(W, sec)
    expected = torch.diag(torch.tensor([0.5, 0.5, 2.0, 1.25, 1.25, 1.25], dtype=F64))
    torch.testing.assert_close(gram, expected)
    assert off_block_mass(W, sec) == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(sector_weights(W, sec), torch.tensor(Q_TRUE, dtype=F64))
    torch.testing.assert_close(
        sector_block_anisotropy(W, sec), torch.zeros(3, dtype=F64), atol=1e-12, rtol=0
    )


def test_a_disentangled_encoder_has_zero_mixing_and_marks_the_silent_neuron():
    sec = _sectors(DIMS)
    W = _to_data(_disentangled(DIMS, Q_TRUE), sec)
    mixing = cross_sector_mixing(loading_norms(W, sec))
    assert torch.isnan(mixing[-1])  # the silent neuron has no direction to mix
    torch.testing.assert_close(
        mixing[:-1], torch.zeros(len(mixing) - 1, dtype=F64), atol=1e-7, rtol=0
    )
    assert mixing_summary(loading_norms(W, sec)) == pytest.approx(0.0, abs=1e-12)


def test_the_weights_of_the_prediction_have_unit_ratios_and_the_fitted_scale():
    lambdas = torch.tensor([1.0, 3.0, 0.25], dtype=F64)
    radii = torch.tensor([0.0, 1.0, 1.5], dtype=F64)
    q_pred = predicted_sector_weights(lambdas, radii)
    torch.testing.assert_close(q_pred, torch.tensor([1.0, 0.5, 1 / math.sqrt(2.5)], dtype=F64))
    sec = _sectors(DIMS)
    W = _to_data(_disentangled(DIMS, (3 * q_pred).tolist()), sec)
    scale, ratios = weight_ratios(sector_weights(W, sec), q_pred)
    assert scale == pytest.approx(3.0)
    torch.testing.assert_close(ratios, torch.ones(3, dtype=F64))


def test_weight_ratios_report_a_sector_off_the_prediction():
    q_pred = torch.tensor([1.0, 1.0], dtype=F64)
    q_hat = torch.tensor([1.0, 3.0], dtype=F64)
    # least squares: scale = (1 + 3) / 2 = 2, ratios = (1/2, 3/2)
    scale, ratios = weight_ratios(q_hat, q_pred)
    assert scale == pytest.approx(2.0)
    torch.testing.assert_close(ratios, torch.tensor([0.5, 1.5], dtype=F64))


# ------------------------------------------------------------------------------------ (b) mixed
@pytest.mark.parametrize("theta", [0.0, 0.3, math.pi / 4, 1.2])
def test_b_one_mixed_neuron_has_its_analytic_off_block_mass_and_mixing(theta):
    sec = _sectors((1, 1), seed=3)
    W = _to_data(torch.tensor([[math.cos(theta), math.sin(theta)]], dtype=F64), sec)
    # Q~ = [[c^2, cs], [cs, s^2]]: ||Q_off|| / ||Q|| = sqrt(2) |c s| = |sin 2 theta| / sqrt(2)
    assert off_block_mass(W, sec) == pytest.approx(abs(math.sin(2 * theta)) / math.sqrt(2))
    # 2 n_1 n_2 / (n_1^2 + n_2^2) = |sin 2 theta|
    mixing = cross_sector_mixing(loading_norms(W, sec))
    assert mixing.item() == pytest.approx(abs(math.sin(2 * theta)))


def test_b_mixed_neurons_can_cancel_off_block_mass_but_not_mixing():
    theta = 0.4
    c, s = math.cos(theta), math.sin(theta)
    sec = _sectors((1, 1), seed=4)
    W = _to_data(torch.tensor([[c, s], [c, -s]], dtype=F64), sec)
    assert off_block_mass(W, sec) == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(
        cross_sector_mixing(loading_norms(W, sec)),
        torch.full((2,), abs(math.sin(2 * theta)), dtype=F64),
    )


def test_b_mixing_is_normalised_over_three_sectors_and_summarised_by_energy():
    sec = _sectors((1, 2, 1), seed=5)
    u = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # single-sector: 0
            [1.0, 0.6, 0.8, 1.0],  # norms (1, 1, 1): maximal, 1
            [1.0, 0.0, 1.0, 0.0],  # norms (1, 1, 0): (4 - 2) / (2 * 2) = 1/2
        ],
        dtype=F64,
    )
    norms = loading_norms(_to_data(u, sec), sec)
    torch.testing.assert_close(norms[1], torch.ones(3, dtype=F64))
    torch.testing.assert_close(cross_sector_mixing(norms), torch.tensor([0.0, 1.0, 0.5], dtype=F64))
    # energy-weighted: (0 + (9 - 3) + (4 - 2)) / (2 * (1 + 3 + 2)) = 8 / 12
    assert mixing_summary(norms) == pytest.approx(8 / 12)


def test_a_single_sector_has_no_cross_sector_terms():
    sec = _sectors((3,), seed=6)
    W = torch.randn(5, 3, dtype=F64, generator=torch.Generator().manual_seed(0))
    assert off_block_mass(W, sec) == 0.0
    torch.testing.assert_close(
        cross_sector_mixing(loading_norms(W, sec)), torch.zeros(5, dtype=F64)
    )
    assert mixing_summary(loading_norms(W, sec)) == 0.0


def test_anisotropy_of_a_sector_block_is_known():
    sec = _sectors((2, 1), seed=7)
    u = torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=F64)
    # block diag(4, 1): ||diag(1.5, -1.5)|| / ||diag(4, 1)|| = 1.5 sqrt 2 / sqrt 17
    aniso = sector_block_anisotropy(_to_data(u, sec), sec)
    torch.testing.assert_close(aniso, torch.tensor([1.5 * math.sqrt(2 / 17), 0.0], dtype=F64))


# ---------------------------------------------------------------------------- (c) seed rotation
def _anisotropic_seed(sec: Sectors, theta: float) -> torch.Tensor:
    """Sector 0 (d = 2): neurons along R(theta) e_1 (norm 2) and R(theta) e_2 (norm 1);
    sector 1 (d = 1): one neuron."""
    r = _rot2(theta)
    u = torch.zeros(3, 3, dtype=F64)
    u[0, :2] = 2.0 * r[:, 0]
    u[1, :2] = r[:, 1]
    u[2, 2] = 1.0
    return _to_data(u, sec)


@pytest.mark.parametrize(("theta", "folded"), [(0.3, 0.3), (2.0, math.pi - 2.0), (0.0, 0.0)])
def test_c_frame_angle_recovers_a_rotation_within_a_sector(theta, folded):
    sec = _sectors((2, 1), seed=8)
    a, b = _anisotropic_seed(sec, 0.0), _anisotropic_seed(sec, theta)
    angles = frame_angles(a, b, sec)
    # a line's angle is defined mod pi and folded into [0, pi / 2]; a 1-d sector has none
    torch.testing.assert_close(angles, torch.tensor([folded, 0.0], dtype=F64), atol=1e-7, rtol=0)


def _rotated_similarity(theta: float, kappa: float) -> float:
    """The kernel cosine of `_anisotropic_seed` at 0 and at theta in sector 0: weights 4 and 1
    on e_1 and e_2, against the same rotated by theta (e_1 . R e_2 = -sin, e_2 . R e_1 = sin)."""
    c, s = math.cos(theta), math.sin(theta)

    def k(dot: float) -> float:
        return math.exp(kappa * (dot - 1))

    self_term = 16 + 1 + 2 * 4 * k(0.0)
    cross = (16 + 1) * k(c) + 4 * k(-s) + 4 * k(s)
    return cross / self_term


def test_c_loading_similarity_is_one_for_the_same_neurons_and_known_rotated():
    sec = _sectors((2, 1), seed=9)
    a = _anisotropic_seed(sec, 0.0)
    shuffled = a[torch.tensor([2, 0, 1])]  # neuron order carries no meaning
    torch.testing.assert_close(
        loading_similarity(a, shuffled, sec), torch.ones(2, dtype=F64), atol=1e-12, rtol=0
    )
    for kappa in (1.0, 10.0):
        torch.testing.assert_close(
            loading_similarity(a, _anisotropic_seed(sec, 0.3), sec, kappa=kappa),
            torch.tensor([_rotated_similarity(0.3, kappa), 1.0], dtype=F64),
        )


def test_c_loading_similarity_resolves_dense_arrangements_that_differ():
    """Two seeds whose neurons both cover the circle, in clusters at different angles: a
    best-match cosine would be close to 1, the kernel similarity is not."""
    sec = _sectors((2,), seed=18)
    spread = torch.linspace(-0.05, 0.05, 5, dtype=F64)

    def clusters(centres) -> torch.Tensor:
        angles = torch.cat([c + spread for c in centres])
        return _to_data(torch.stack([angles.cos(), angles.sin()], dim=1), sec)

    quarter = math.pi / 2
    a = clusters([0.0, quarter, 2 * quarter, 3 * quarter])
    b = clusters([quarter / 2 + j * quarter for j in range(4)])  # rotated by 45 degrees
    assert loading_similarity(a, b, sec).item() < 0.2
    assert loading_similarity(a, a, sec).item() == pytest.approx(1.0)


def test_c_seed_comparison_is_pairwise_over_members():
    sec = _sectors((2, 1), seed=10)
    thetas = (0.0, 0.3, 0.5)
    Ws = torch.stack([_anisotropic_seed(sec, t) for t in thetas])
    comp = seed_comparison(Ws, sec)
    assert comp.angles.shape == (3, 3, 2) and comp.similarities.shape == (3, 3, 2)
    torch.testing.assert_close(comp.angles[0, 2, 0], torch.tensor(0.5, dtype=F64))
    torch.testing.assert_close(comp.angles[1, 2, 0], torch.tensor(0.2, dtype=F64))
    torch.testing.assert_close(comp.angles[2, 1], comp.angles[1, 2])
    torch.testing.assert_close(
        torch.diagonal(comp.angles, dim1=0, dim2=1), torch.zeros(2, 3, dtype=F64), atol=1e-7, rtol=0
    )
    torch.testing.assert_close(
        comp.similarities[0, 1, 0], torch.tensor(_rotated_similarity(0.3, 10.0), dtype=F64)
    )
    # frame gap: (4 - 1) / 4 in sector 0, so the frame is well defined; 1-d sector: undefined
    torch.testing.assert_close(comp.frame_gaps[:, 0], torch.full((3,), 0.75, dtype=F64))


# ------------------------------------------------------------------------- rates with biases
def _grid_latents(sec: Sectors) -> torch.Tensor:
    """x for sector-basis latents on a symmetric grid: both 1-d sectors take the 100 values
    -0.99, -0.97, ..., 0.99 (75 of them are >= -0.5, 50 are >= 0)."""
    grid = torch.linspace(-0.99, 0.99, 100, dtype=F64)
    return torch.stack([grid, grid.flip(0)], dim=1) @ sec.S.T


def test_nonneg_fraction_with_biases_is_known():
    sec = _sectors((1, 1), seed=11)
    x = _grid_latents(sec)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=F64), sec)
    b = torch.tensor([0.5, 1.0, -2.0], dtype=F64)
    per, overall = nonneg_fraction(hidden_rates(W, b, x, ID))
    torch.testing.assert_close(per, torch.tensor([0.75, 1.0, 0.0], dtype=F64))
    assert overall == pytest.approx(1.75 / 3)
    per_tanh, _ = nonneg_fraction(hidden_rates(W, b, x, get_phi("tanh")))
    torch.testing.assert_close(per_tanh, per)
    per_relu, overall_relu = nonneg_fraction(hidden_rates(W, b, x, get_phi("relu")))
    torch.testing.assert_close(per_relu, torch.ones(3, dtype=F64))
    assert overall_relu == 1.0


def test_nonneg_fraction_without_biases_is_half_on_symmetric_latents():
    sec = _sectors((1, 1), seed=12)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=F64), sec)
    per, overall = nonneg_fraction(hidden_rates(W, None, _grid_latents(sec), ID))
    torch.testing.assert_close(per, torch.full((2,), 0.5, dtype=F64))
    assert overall == 0.5


def test_the_toy_bias_makes_every_rate_nonnegative():
    sec = _sectors((2, 1), seed=13)
    gen = torch.Generator().manual_seed(1)
    blocks = torch.cat(
        [
            torch.nn.functional.normalize(torch.randn(500, 2, dtype=F64, generator=gen), dim=1)
            * 2.0
            * torch.rand(500, 1, dtype=F64, generator=gen).sqrt(),
            0.5 * (2 * torch.rand(500, 1, dtype=F64, generator=gen) - 1),
        ],
        dim=1,
    )
    x = blocks @ sec.S.T
    _, radii = sector_data_stats(x, sec)
    W = torch.randn(6, 3, dtype=F64, generator=gen)  # mixed: the bias still covers it
    b = predicted_bias(loading_norms(W, sec), radii)
    _, overall = nonneg_fraction(hidden_rates(W, b, x, ID))
    assert overall == 1.0


def test_sector_data_stats_are_the_empirical_variance_and_support():
    sec = _sectors((2, 1), seed=14)
    blocks = torch.tensor(
        [[2.0, 0.0, 0.5], [-2.0, 0.0, -0.5], [0.0, 2.0, 0.1], [0.0, -2.0, -0.1]], dtype=F64
    )
    lambdas, radii = sector_data_stats(blocks @ sec.S.T, sec)
    # sector 0: mean |z|^2 / d = 4 / 2; sector 1: (0.25 + 0.25 + 0.01 + 0.01) / 4
    torch.testing.assert_close(lambdas, torch.tensor([2.0, 0.13], dtype=F64))
    torch.testing.assert_close(radii, torch.tensor([2.0, 0.5], dtype=F64))


def test_predicted_bias_is_the_support_function():
    sec = _sectors((2, 1), seed=15)
    u = torch.tensor([[0.6, 0.8, 0.0], [0.0, 0.0, -2.0], [3.0, 4.0, 1.0]], dtype=F64)
    b = predicted_bias(loading_norms(_to_data(u, sec), sec), torch.tensor([2.0, 0.5], dtype=F64))
    # b_i = sum_a a_a ||u~_{a,i}||
    torch.testing.assert_close(b, torch.tensor([2.0, 1.0, 10.5], dtype=F64))


# ---------------------------------------------------------------------------- a whole network
def test_toy_measures_of_the_predicted_solution():
    """The toy solution itself (q_a = 1/sqrt(lambda_a + a_a^2) with the effective support,
    b = s(-u) with the support radius) gives every predicted value."""
    sec = _sectors((2, 1), seed=16)
    gen = torch.Generator().manual_seed(2)
    blocks = torch.cat(
        [
            torch.nn.functional.normalize(torch.randn(400, 2, dtype=F64, generator=gen), dim=1)
            * torch.rand(400, 1, dtype=F64, generator=gen).sqrt(),
            3.0 * (2 * torch.rand(400, 1, dtype=F64, generator=gen) - 1),
        ],
        dim=1,
    )
    x = blocks @ sec.S.T
    lambdas, radii = sector_data_stats(x, sec)
    q = predicted_sector_weights(lambdas, effective_support(x, sec))
    W = _to_data(_disentangled((2, 1), (5 * q).tolist()), sec)
    b = predicted_bias(loading_norms(W, sec), radii)
    m = toy_measures(W, b, x, sec, ID)
    assert m.off_block_mass == pytest.approx(0.0, abs=1e-12)
    assert m.mixing_summary == pytest.approx(0.0, abs=1e-12)
    assert m.weight_scale == pytest.approx(5.0)
    torch.testing.assert_close(m.weight_ratios, torch.ones(2, dtype=F64))
    torch.testing.assert_close(m.sector_weights, 5 * q)
    torch.testing.assert_close(m.lambdas, lambdas)
    torch.testing.assert_close(m.radii, radii)
    torch.testing.assert_close(m.radii_eff, effective_support(x, sec))
    torch.testing.assert_close(m.predicted_weights_max, predicted_sector_weights(lambdas, radii))
    # the max-radius prediction is a different, reported alternative
    assert not torch.allclose(m.weight_ratios_max, torch.ones(2, dtype=F64))
    assert m.shift == 0.0 and m.shift_fraction == 0.0
    assert m.nonneg_overall == 1.0 and m.n_silent == 1
    assert m.min_rate >= 0.0 and m.mean_negative == 0.0
    assert m.mixing.shape == m.nonneg_per_neuron.shape == (W.shape[0],)
    # the trained bias against toy.tex's b* and against the bias the data require
    active = active_neurons(W)
    torch.testing.assert_close(
        m.bias_ratio_predicted[active], torch.ones(int(active.sum()), dtype=F64)
    )
    assert bool(torch.isnan(m.bias_ratio_predicted[~active]).all())
    assert bool((m.bias_ratio_required[active] >= 1.0).all())
    torch.testing.assert_close(m.required_bias, required_bias(W, x))


def test_toy_measures_without_bias_has_no_bias_ratios():
    sec = _sectors((1, 1), seed=19)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=F64), sec)
    m = toy_measures(W, None, _grid_latents(sec), sec, ID)
    assert m.bias_ratio_predicted is None and m.bias_ratio_required is None
    assert m.nonneg_overall == 0.5


# ----------------------------------------------------------------- finite-sample support
def _ball_directional_support(d: int, P: int) -> float:
    """sqrt E[(max_p e.z_p)^2] for P points uniform in the unit d-ball and a fixed unit e: the
    projection e.z has density proportional to (1 - t^2)^((d - 1) / 2) on [-1, 1]."""
    t = np.linspace(-1.0, 1.0, 400_001)
    cdf = np.cumsum((1 - t**2) ** ((d - 1) / 2))
    cdf /= cdf[-1]
    density = np.gradient(cdf**P, t)
    return float(np.sqrt(np.trapezoid(t**2 * density, t)))


@pytest.mark.parametrize(("d", "expected"), [(2, 0.9873), (3, 0.9676), (6, 0.8885)])
def test_effective_support_is_the_finite_sample_directional_support(d, expected):
    from fct.tasks import _uniform_ball

    P = 1000
    assert _ball_directional_support(d, P) == pytest.approx(expected, abs=2e-4)
    sec = _sectors((d, 1), seed=20)
    # sector 0 a ball, sector 1 the interval [-1, 1], whose support is its two end points
    gen = torch.Generator().manual_seed(d)
    blocks = torch.cat(
        [_uniform_ball(d, 1.0, P, gen, F64), 2 * torch.rand(P, 1, dtype=F64, generator=gen) - 1],
        dim=1,
    )
    x = blocks @ sec.S.T
    eff = effective_support(x, sec)
    # the spread across data seeds is about 0.002 at every d
    assert eff[0].item() == pytest.approx(expected, abs=0.01)
    # a 1-d sector's directions are +-1: the rms of max z and max -z, in some proportion
    top, bottom = blocks[:, -1].max(), -blocks[:, -1].min()
    assert eff[1].item() == pytest.approx(((top**2 + bottom**2) / 2).sqrt().item(), rel=0.02)
    _, radii = sector_data_stats(x, sec)
    assert radii[0].item() > eff[0].item()
    torch.testing.assert_close(effective_support(x, sec), eff)  # deterministic


def test_effective_support_does_not_share_the_datas_random_stream():
    """Directions drawn from torch's generator with the data's own seed would reproduce sample
    points, and the support would come out near the radius (0.92 instead of 0.89 at d = 6)."""
    from fct.tasks import _uniform_ball

    sec = Sectors(S=torch.eye(6, dtype=F64), dims=(6,))
    for seed in (0, 1):
        z = _uniform_ball(6, 1.0, 1000, torch.Generator().manual_seed(seed), F64)
        assert effective_support(z, sec, seed=seed).item() == pytest.approx(0.8885, abs=0.01)


def test_required_bias_is_the_largest_negative_drive():
    sec = _sectors((1, 1), seed=21)
    x = _grid_latents(sec)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, -2.0], [0.0, 0.0]], dtype=F64), sec)
    b = required_bias(W, x)
    torch.testing.assert_close(b, torch.tensor([0.99, 1.98, 0.0], dtype=F64))
    assert nonneg_fraction(hidden_rates(W, b, x, ID))[1] == 1.0


# ------------------------------------------------------------ the prior's isotropic shift
def test_the_prior_shift_moves_the_prediction_isotropically():
    lambdas = torch.tensor([1.0, 0.25], dtype=F64)
    radii = torch.tensor([1.0, 0.5], dtype=F64)
    q = predicted_sector_weights(lambdas, radii, shift=0.5)
    torch.testing.assert_close(q, torch.tensor([1 / math.sqrt(2.5), 1.0], dtype=F64))


def test_prior_shift_is_weight_lambda_D_in_over_rate_lambda_P():
    cfg = Config(
        data=_toy_data_cfg(P=200),
        net={"N": 4, "L": 1, "bias": True},
        train={"weight_lambda": 1e-3, "rate_lambda": 0.05},
    )
    assert prior_shift(cfg) == pytest.approx(1e-3 * 3 / (0.05 * 200))
    no_rate = cfg.model_copy(update={"train": cfg.train.model_copy(update={"rate_lambda": 0.0})})
    with pytest.raises(ValueError, match="rate_lambda"):
        prior_shift(no_rate)


def test_the_prior_shift_is_the_weight_prior_in_units_of_the_rate_penalty():
    """The derivation checked against compute_loss: for phi = id and one neuron loading a
    1-d sector, weight prior + rate penalty = rate/2 * P * w^2 * (lambda_a + shift)."""
    from fct.model import MLP
    from fct.train import compute_loss, loss_coefficients

    cfg = Config(
        data=_toy_data_cfg(P=50),
        net={"N": 2, "L": 1, "phi": "id", "bias": True},
        train={"weight_lambda": 0.3, "rate_lambda": 0.7},
    )
    ds = make_dataset(cfg.data, CPU, F64)
    sec = toy_sectors(ds)
    lambdas, _ = sector_data_stats(ds.x, sec)
    w = 0.8
    U = torch.zeros(2, 3, dtype=F64)
    U[0] = math.sqrt(3) * w * sec.S[:, 2]  # W = U / sqrt(D_in) loads sector 1 with norm w
    net = MLP.from_weights(
        U,
        [],
        torch.zeros(2, 3, dtype=F64),
        1.0,
        ID,
        b=torch.zeros(1, 2, dtype=F64),
        c=torch.zeros(3, dtype=F64),
    )
    coeff = loss_coefficients(cfg.train)
    _, parts = compute_loss(net, ds.x, torch.zeros_like(ds.y), coeff)
    penalty = coeff.prior * parts["weight_l2"] + coeff.rate * parts["rate_l2"]
    expected = 0.7 / 2 * 50 * w**2 * (lambdas[1].item() + prior_shift(cfg))
    assert penalty.item() == pytest.approx(expected)


# ----------------------------------------------------------- silent neurons and rates
def test_silent_neurons_are_left_out_of_the_nonneg_fraction_and_counted():
    sec = _sectors((1, 1), seed=22)
    x = _grid_latents(sec)
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], dtype=F64)
    W = _to_data(u, sec)
    b = torch.tensor([0.5, 1.0, 1e-9, -1e-9], dtype=F64)
    active = active_neurons(W)
    assert active.tolist() == [True, True, False, False]
    per, overall = nonneg_fraction(hidden_rates(W, b, x, ID), active)
    torch.testing.assert_close(per, torch.tensor([0.75, 1.0, 1.0, 0.0], dtype=F64))
    assert overall == pytest.approx(1.75 / 2)
    m = toy_measures(W, b, x, sec, ID)
    assert m.n_silent == 2 and m.nonneg_overall == pytest.approx(1.75 / 2)


def test_negativity_reports_the_size_of_negative_rates():
    rates = torch.tensor([[1.0, -0.5, -9.0], [3.0, 0.5, 9.0]], dtype=F64)
    active = torch.tensor([True, True, False])
    lowest, mean_negative, relative = negativity(rates, active)
    assert lowest == -0.5
    assert mean_negative == pytest.approx(0.5 / 4)
    assert relative == pytest.approx(0.5 / 5.0)


def test_frame_angles_are_nan_for_a_sector_a_member_does_not_load():
    sec = _sectors((2, 2), seed=23)
    a = _to_data(torch.tensor([[2.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 3.0]], dtype=F64), sec)
    b = _to_data(torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=F64), sec)
    angles = frame_angles(a, b, sec)
    assert angles[0].item() == pytest.approx(0.0, abs=1e-7)
    assert math.isnan(angles[1].item())
    assert math.isnan(loading_similarity(a, b, sec)[1].item())


def test_anisotropy_is_largest_for_a_rank_one_block():
    sec = _sectors((3,), seed=24)
    W = _to_data(torch.tensor([[0.0, 2.0, 0.0]], dtype=F64), sec)
    assert sector_block_anisotropy(W, sec).item() == pytest.approx(math.sqrt(1 - 1 / 3))


def test_summarise_members_gives_mean_and_standard_error():
    sec = _sectors((1, 1), seed=17)
    x = _grid_latents(sec)
    thetas = (0.0, 0.0, math.pi / 4)  # off-block mass 0, 0, 1/sqrt(2)
    members = [
        toy_measures(
            _to_data(torch.tensor([[math.cos(t), math.sin(t)]], dtype=F64), sec), None, x, sec, ID
        )
        for t in thetas
    ]
    s = summarise_members(members)
    values = torch.tensor([0.0, 0.0, 1 / math.sqrt(2)], dtype=F64)
    assert s.mean["off_block_mass"].item() == pytest.approx(values.mean().item())
    assert s.sem["off_block_mass"].item() == pytest.approx(values.std().item() / math.sqrt(3))
    assert s.mean["mixing_summary"].item() == pytest.approx(1 / 3)
    assert s.mean["weight_ratios"].shape == (2,)
    assert s.B == 3


# ---------------------------------------------------------------------------------- refusals
def test_refuses_inconsistent_shapes():
    sec = _sectors((2, 1))
    with pytest.raises(ValueError, match="K = 3"):
        off_block_mass(torch.zeros(4, 4, dtype=F64), sec)
    W = torch.ones(4, 3, dtype=F64)
    with pytest.raises(ValueError, match="bias"):
        hidden_rates(W, torch.zeros(5, dtype=F64), torch.zeros(10, 3, dtype=F64), ID)
    with pytest.raises(ValueError, match="x"):
        hidden_rates(W, None, torch.zeros(10, 4, dtype=F64), ID)
    with pytest.raises(ValueError, match="members"):
        seed_comparison(W, sec)
    with pytest.raises(ValueError, match="zero"):
        off_block_mass(torch.zeros(4, 3, dtype=F64), sec)


def test_sectors_refuse_a_non_orthogonal_basis_or_wrong_dims():
    with pytest.raises(ValueError, match="orthogonal"):
        Sectors(S=2 * torch.eye(3, dtype=F64), dims=(2, 1))
    with pytest.raises(ValueError, match="sum"):
        Sectors(S=torch.eye(3, dtype=F64), dims=(2, 2))


def _toy_data_cfg(**kw) -> DataConfig:
    fields = {
        "task": "toy",
        "P": 64,
        "D_in": 3,
        "toy_sector_dims": [2, 1],
        "toy_sector_radii": [1.0, 0.5],
    }
    return DataConfig(**{**fields, **kw})


def test_toy_sectors_reads_a_toy_dataset_and_refuses_others():
    ds = make_dataset(_toy_data_cfg(), CPU, F64)
    sec = toy_sectors(ds)
    assert sec.dims == (2, 1)
    torch.testing.assert_close(sec.S, ds.extras["S"])
    other = make_dataset(DataConfig(task="linear_teacher", P=16), CPU, F64)
    with pytest.raises(ValueError, match="toy"):
        toy_sectors(other)


def test_toy_sectors_agree_with_the_datasets_factors():
    ds = make_dataset(_toy_data_cfg(), CPU, F64)
    sec = toy_sectors(ds)
    torch.testing.assert_close(ds.x @ sec.S[:, 2], ds.factors["z1_0"])


def _train_toy(tmp_path, B: int = 2, L: int = 1):
    from fct.train import train_from_config

    cfg = Config(
        data=_toy_data_cfg(),
        net={"N": 6, "L": L, "phi": "id", "bias": True, "B": B},
        train={"n_epochs": 3, "log_int": 1, "save_int": 3, "monitor_int": 0, "rate_lambda": 0.1},
        dtype="float64",
        device="cpu",
    )
    ds = make_dataset(cfg.data, CPU, F64)
    net, _ = train_from_config(cfg, ds, tmp_path, log=lambda _: None)
    save_config(cfg, tmp_path / "config.json")
    return cfg, ds, net


def test_toy_encoders_match_the_forward_pass(tmp_path):
    _, ds, net = _train_toy(tmp_path)
    W, b = toy_encoders(net)
    assert W.shape == (2, 6, 3) and b.shape == (2, 6)
    H, _ = net(ds.x)  # (B, P, L, N)
    for j in range(2):
        torch.testing.assert_close(hidden_rates(W[j], b[j], ds.x, ID), H[j, :, 0])


def test_load_toy_run_reads_encoders_dataset_and_phi(tmp_path):
    _, ds, net = _train_toy(tmp_path)
    run = load_toy_run(tmp_path)
    torch.testing.assert_close(run.W, toy_encoders(net)[0].detach())
    torch.testing.assert_close(run.dataset.x, ds.x)
    assert run.sectors.dims == (2, 1)
    members = [
        toy_measures(run.W[j], run.b[j], run.dataset.x, run.sectors, run.phi) for j in range(2)
    ]
    assert all(0.0 <= m.nonneg_overall <= 1.0 for m in members)


def test_toy_encoders_refuse_a_deep_net(tmp_path):
    _, _, net = _train_toy(tmp_path, B=1, L=2)
    with pytest.raises(ValueError, match="L = 1"):
        toy_encoders(net)
    with pytest.raises(ValueError, match="L = 1"):
        load_toy_run(tmp_path)


def test_load_toy_run_reports_the_prior_shift(tmp_path):
    cfg, _, _ = _train_toy(tmp_path)
    assert load_toy_run(tmp_path).shift == pytest.approx(prior_shift(cfg))


def test_load_toy_run_refuses_a_spatial_prior_run(tmp_path):
    cfg = Config(
        data=_toy_data_cfg(),
        net={"N": 4, "L": 1},
        spatial={},
        dtype="float64",
        device="cpu",
    )
    save_config(cfg, tmp_path / "config.json")
    with pytest.raises(ValueError, match="spatial"):
        load_toy_run(tmp_path)


def test_load_toy_run_refuses_a_non_toy_run(tmp_path):
    cfg = Config(
        data={"task": "linear_teacher", "P": 16},
        net={"N": 4, "L": 1},
        dtype="float64",
        device="cpu",
    )
    save_config(cfg, tmp_path / "config.json")
    with pytest.raises(ValueError, match="toy"):
        load_toy_run(tmp_path)


# ------------------------------------------------------------- confirmation-review checks
def _skewed_latents(sec: Sectors) -> torch.Tensor:
    """x for two 1-d sectors on the asymmetric grid -0.5, -0.49, ..., 1.0 (151 values)."""
    grid = torch.linspace(-0.5, 1.0, 151, dtype=F64)
    return torch.stack([grid, grid.flip(0)], dim=1) @ sec.S.T


def test_required_bias_has_the_sign_of_the_negative_drive():
    sec = _sectors((1, 1), seed=25)
    x = _skewed_latents(sec)
    W = _to_data(torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0]], dtype=F64), sec)
    # z in [-0.5, 1]: neuron z needs 0.5, neuron -z needs 1, neuron 2z needs 1
    torch.testing.assert_close(required_bias(W, x), torch.tensor([0.5, 1.0, 1.0], dtype=F64))


def test_shift_fraction_is_the_shift_over_the_smallest_sector_term():
    sec = _sectors((1, 1), seed=26)
    x = _skewed_latents(sec)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=F64), sec)
    m = toy_measures(W, None, x, sec, ID, shift=0.5)
    terms = m.lambdas + m.radii_eff.square()
    assert terms[0] != terms[1]  # so min and max differ
    assert m.shift == 0.5
    assert m.shift_fraction == pytest.approx(0.5 / terms.min().item())
    torch.testing.assert_close(
        m.predicted_weights, predicted_sector_weights(m.lambdas, m.radii_eff, shift=0.5)
    )


def _star_latents(sec: Sectors) -> torch.Tensor:
    """x for one 2-d sector holding (10, 0), (-1, 0), (0, 1) and (0, -1): the directional
    support s(theta) = max(10 cos, -cos, |sin|) is far from constant."""
    pts = torch.tensor([[10.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=F64)
    return pts @ sec.S.T


def _star_support(power: int) -> float:
    """(mean over theta of s(theta)^power)^(1/power) for `_star_latents`, on a fine grid."""
    theta = np.linspace(0.0, 2 * np.pi, 200_001)[:-1]
    c, s = np.cos(theta), np.sin(theta)
    support = np.maximum.reduce([10 * c, -c, np.abs(s)])
    return float(np.mean(support**power) ** (1 / power))


def test_effective_support_is_the_root_mean_square_not_the_mean():
    sec = _sectors((2,), seed=27)
    rms, mean = _star_support(2), _star_support(1)
    assert rms > 1.3 * mean  # 5.04 against 3.65: a 5% tolerance tells them apart
    eff = effective_support(_star_latents(sec), sec).item()
    assert eff == pytest.approx(rms, rel=0.05)


def test_network_support_uses_each_neurons_own_direction():
    sec = _sectors((2,), seed=28)
    x = _star_latents(sec)
    # e = (1, 0), n = 1: s(-e) = max(-z_1) = 1; e = (-1, 0), n = 2: s(-e) = max(z_1) = 10
    W = _to_data(torch.tensor([[1.0, 0.0], [-2.0, 0.0], [0.0, 0.0]], dtype=F64), sec)
    expected = math.sqrt((1 * 1**2 + 4 * 10**2) / 5)
    torch.testing.assert_close(network_support(W, x, sec), torch.tensor([expected], dtype=F64))
    m = toy_measures(W, None, x, sec, ID)
    torch.testing.assert_close(m.radii_eff_net, torch.tensor([expected], dtype=F64))
    # the default prediction stays the data-only support
    torch.testing.assert_close(m.radii_eff, effective_support(x, sec))


def test_network_support_is_nan_for_an_unloaded_sector():
    sec = _sectors((1, 1), seed=29)
    W = _to_data(torch.tensor([[1.0, 0.0]], dtype=F64), sec)
    support = network_support(W, _skewed_latents(sec), sec)
    assert support[0].item() == pytest.approx(0.5)
    assert math.isnan(support[1].item())


def test_toy_measures_refuses_a_missing_shift_clearly():
    sec = _sectors((1, 1), seed=30)
    W = _to_data(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=F64), sec)
    with pytest.raises(ValueError, match="rate_lambda"):
        toy_measures(W, None, _skewed_latents(sec), sec, ID, shift=None)
