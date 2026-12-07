"""The pure analyses behind the toy notebook (`fct.toy_stats`), each on synthetic ground truth:
hand-built neurons whose tuning, loading order and representative choice are known, gauge-related
members whose sector Gram must agree, a sample with a known covariance, a chain with a known
drift, a history with a known temperature, and outputs with a known end-to-end map."""

import math

import numpy as np
import pytest
import torch

from fct.activations import get_phi
from fct.config import DataConfig
from fct.data import make_dataset
from fct.toy_analysis import (
    Sectors,
    cross_sector_mixing,
    haar_orthogonal,
    rotation_null_similarity,
)
from fct.toy_stats import (
    aligned_profile,
    block_self_rotation,
    chain_measures,
    chain_mir,
    chain_seed_measures,
    data_covariance,
    disk_grid,
    dominant_sector,
    drift_threshold,
    ensemble_tuning,
    gram_mean_sem,
    half_drift,
    history_array,
    neuron_order,
    output_agreement,
    plane_fraction,
    population_map,
    rate_nonlinearity,
    reference_block,
    reference_self_rotation,
    representative_neurons,
    sector_allocation,
    sector_plane,
    sector_rotations,
    seed_summary,
    slice_rates,
    temperature_windows,
)

F64 = torch.float64
IDENTITY, RELU = get_phi("id"), get_phi("relu")


def _sectors(dims: tuple[int, ...], seed: int = 3) -> Sectors:
    return Sectors(S=haar_orthogonal(sum(dims), seed), dims=dims)


def _encoder(sectors: Sectors, loadings: list[tuple[int, list[float]]]) -> torch.Tensor:
    """W (N, K) from sector-basis rows: neuron i loads sector a with the vector u~ (length d_a)
    and nothing else. U~ = W S, so W = U~ S^T."""
    starts = [0, *torch.tensor(sectors.dims).cumsum(0).tolist()]
    rows = torch.zeros(len(loadings), sectors.K, dtype=F64)
    for i, (a, u) in enumerate(loadings):
        rows[i, starts[a] : starts[a + 1]] = torch.tensor(u, dtype=F64)
    return rows @ sectors.S.T


# ------------------------------------------------------------------------------ tuning maps
def test_a_hand_built_neuron_has_the_tuning_of_its_sector_loading():
    sectors = _sectors((2, 2))
    e = torch.tensor([math.cos(0.3), math.sin(0.3)], dtype=F64)
    W = _encoder(sectors, [(1, (2 * e).tolist()), (0, [1.0, 0.0])])
    b = torch.tensor([0.5, -0.2], dtype=F64)
    coords = torch.randn(50, 2, dtype=F64)
    rates = slice_rates(W, b, sectors, 1, IDENTITY, coords, sector_plane(2))
    assert rates.shape == (50, 2)
    torch.testing.assert_close(rates[:, 0], 2 * coords @ e + 0.5)
    # the other neuron loads only sector 0, which the slice holds at 0: its rate is its bias
    torch.testing.assert_close(rates[:, 1], torch.full((50,), -0.2, dtype=F64))
    relu = slice_rates(W, b, sectors, 1, RELU, coords, sector_plane(2))
    torch.testing.assert_close(relu[:, 0], (2 * coords @ e + 0.5).clamp(min=0))


def test_a_four_dimensional_sector_is_sliced_in_its_first_two_axes():
    sectors = _sectors((2, 4))
    W = _encoder(sectors, [(1, [0.6, 0.0, 0.8, 0.0])])
    coords = torch.randn(20, 2, dtype=F64)
    plane = sector_plane(4)
    assert plane.shape == (4, 2)
    rates = slice_rates(W, torch.zeros(1, dtype=F64), sectors, 1, IDENTITY, coords, plane)
    torch.testing.assert_close(rates[:, 0], 0.6 * coords[:, 0])
    torch.testing.assert_close(
        plane_fraction(W, sectors, 1, plane), torch.tensor([0.36], dtype=F64)
    )
    with pytest.raises(ValueError, match="1-d"):
        sector_plane(1)


def test_the_disk_grid_covers_the_disk_of_the_radius():
    coords, inside, extent = disk_grid(0.5, 11)
    assert coords.shape == (121, 2) and inside.shape == (121,)
    assert extent == (-0.5, 0.5, -0.5, 0.5)
    assert (coords[inside].norm(dim=1) <= 0.5 + 1e-12).all()
    assert (coords[~inside].norm(dim=1) > 0.5).all()
    # row-major in (y, x): the first row is the bottom edge, x running fastest
    assert coords[0].tolist() == [-0.5, -0.5] and coords[1, 1] == -0.5


def test_the_aligned_profile_ignores_each_neurons_direction():
    """Aligned to its own preferred direction, every neuron of a sector with the same gain and
    bias has the same tuning, so the profile is phi(n t + b) whatever the arrangement."""
    sectors = _sectors((2, 2))
    angles = [0.1, 1.7, 3.0]
    W = _encoder(sectors, [(0, [2 * math.cos(t), 2 * math.sin(t)]) for t in angles])
    b = torch.full((3,), 0.3, dtype=F64)
    t = torch.linspace(-1, 1, 9, dtype=F64)
    profile = aligned_profile(W, b, sectors, RELU, t)
    assert profile.shape == (2, 9)
    torch.testing.assert_close(profile[0], (2 * t + 0.3).clamp(min=0))
    assert profile[1].isnan().all()  # no neuron's dominant sector is sector 1


def test_the_aligned_profile_averages_the_neurons_of_a_sector():
    sectors = _sectors((2, 2))
    W = _encoder(sectors, [(1, [1.0, 0.0]), (1, [0.0, 3.0]), (0, [1.0, 1.0])])
    b = torch.tensor([0.0, 1.0, 5.0], dtype=F64)
    t = torch.tensor([-1.0, 0.0, 1.0], dtype=F64)
    profile = aligned_profile(W, b, sectors, IDENTITY, t)
    torch.testing.assert_close(profile[1], ((t + 0.0) + (3 * t + 1.0)) / 2)
    torch.testing.assert_close(profile[0], math.sqrt(2) * t + 5.0)


def test_the_population_map_is_the_mean_rate_over_neurons():
    sectors = _sectors((2, 2))
    W = _encoder(sectors, [(0, [1.0, 0.0]), (0, [0.0, 2.0])])
    b = torch.tensor([1.0, 0.0], dtype=F64)
    coords = torch.randn(30, 2, dtype=F64)
    expected = ((coords[:, 0] + 1.0) + 2 * coords[:, 1]) / 2
    torch.testing.assert_close(
        population_map(W, b, sectors, 0, IDENTITY, coords, sector_plane(2)), expected
    )


# ------------------------------------------------------------------------------ neuron choice
NORMS = torch.tensor(
    [[3.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.0, 0.5], [1.0, 1.0], [0.0, 0.0]], dtype=F64
)


def test_neurons_are_ordered_by_dominant_sector_then_loading():
    assert dominant_sector(NORMS[:5]).tolist() == [0, 0, 1, 1, 0]
    # sector 0: neuron 0 (3), then 1 and 4 (tied at 1: the earlier index first); then sector 1
    order = neuron_order(NORMS[:5])
    assert order.tolist() == [0, 1, 4, 2, 3]


def test_the_representative_neurons_are_the_most_loaded_per_sector_and_the_most_mixed():
    mixing = cross_sector_mixing(NORMS)
    chosen = representative_neurons(NORMS, mixing, per_sector=1)
    assert [i for i, _ in chosen] == [0, 2, 4]
    assert "sector 0" in chosen[0][1] and "sector 1" in chosen[1][1] and "mixed" in chosen[2][1]
    two = representative_neurons(NORMS, mixing, per_sector=2)
    assert [i for i, _ in two] == [0, 1, 2, 3, 4]  # the silent neuron 5 is never chosen


def test_a_single_sector_has_no_mixed_neuron_to_show():
    norms = torch.tensor([[1.0], [3.0], [2.0]], dtype=F64)
    chosen = representative_neurons(norms, cross_sector_mixing(norms), per_sector=2)
    assert [i for i, _ in chosen] == [1, 2]


def test_a_mixed_neuron_already_shown_is_not_repeated():
    norms = torch.tensor([[2.0, 1.9], [0.0, 1.0]], dtype=F64)
    chosen = representative_neurons(norms, cross_sector_mixing(norms), per_sector=1)
    assert [i for i, _ in chosen] == [0, 1]


# ------------------------------------------------------------------------------ covariance
def test_the_data_covariance_is_block_diagonal_in_the_sector_basis():
    sectors = _sectors((2, 2))
    generator = torch.Generator().manual_seed(0)
    P = 40_000
    std = torch.tensor([1.0, 1.0, 0.5, 0.5], dtype=F64)
    z = torch.randn(P, 4, dtype=F64, generator=generator) * std
    x = z @ sectors.S.T
    law = torch.tensor([1.0, 0.25], dtype=F64)
    cov = data_covariance(x, sectors, law)
    torch.testing.assert_close(cov.data, cov.data.T)
    torch.testing.assert_close(cov.sector, torch.diag(std**2), atol=0.03, rtol=0)
    torch.testing.assert_close(cov.sector, sectors.S.T @ cov.data @ sectors.S)
    torch.testing.assert_close(cov.law, torch.tensor([1.0, 1.0, 0.25, 0.25], dtype=F64))
    assert (cov.eigenvalues[:-1] >= cov.eigenvalues[1:]).all()
    torch.testing.assert_close(cov.eigenvalues, cov.law, atol=0.03, rtol=0)
    torch.testing.assert_close(cov.sector_lambdas, law, atol=0.03, rtol=0)


# ------------------------------------------------------------------------------ gram average
def test_the_sector_gram_is_the_same_for_gauge_related_members():
    sectors = _sectors((2, 2))
    W = torch.randn(6, 4, dtype=F64)
    gauged = haar_orthogonal(6, 1) @ W
    mean, sem = gram_mean_sem(torch.stack([W, gauged]), sectors)
    torch.testing.assert_close(mean, sectors.S.T @ W.T @ W @ sectors.S)
    torch.testing.assert_close(sem, torch.zeros_like(sem), atol=1e-12, rtol=0)


def test_the_gram_mean_and_se_are_over_members():
    sectors = Sectors(S=torch.eye(2, dtype=F64), dims=(1, 1))
    Ws = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]], dtype=F64)  # (3, 1, 2)
    mean, sem = gram_mean_sem(Ws, sectors)
    grams = torch.stack([w.T @ w for w in Ws])
    torch.testing.assert_close(mean, grams.mean(dim=0))
    torch.testing.assert_close(sem, grams.std(dim=0) / math.sqrt(3))
    with pytest.raises(ValueError, match="2 members"):
        gram_mean_sem(Ws[:1], sectors)


# ------------------------------------------------------------------------------ the chain
def test_the_chain_measures_of_a_disentangled_net():
    sectors = _sectors((2, 2))
    W = _encoder(sectors, [(0, [1.0, 0.0]), (0, [0.0, 1.0]), (1, [2.0, 0.0]), (1, [0.0, 2.0])])
    Ws = torch.stack([torch.stack([W, W]), torch.stack([W, 2 * W])])  # (S=2, B=2, N, K)
    bs = torch.full((2, 2, 4), 100.0, dtype=F64)  # far above any |W z| on this data
    x = torch.randn(100, 4, dtype=F64, generator=torch.Generator().manual_seed(0))
    chain = chain_measures((5, 10), Ws, bs, x, sectors, IDENTITY)
    assert chain.epochs == (5, 10)
    assert chain.mixing.shape == (2, 2)
    torch.testing.assert_close(chain.mixing, torch.zeros(2, 2, dtype=F64))
    torch.testing.assert_close(chain.off_block, torch.zeros(2, 2, dtype=F64), atol=1e-12, rtol=0)
    # q^_a = ||U~_a||_F^2 / d_a: (1, 4) for W, (4, 16) for 2 W
    torch.testing.assert_close(chain.q[0, 0], torch.tensor([1.0, 4.0], dtype=F64))
    torch.testing.assert_close(chain.q[1, 1], torch.tensor([4.0, 16.0], dtype=F64))
    torch.testing.assert_close(chain.nonneg, torch.ones(2, 2, dtype=F64))


def test_the_half_drift_is_the_member_mean_of_the_second_half_minus_the_first():
    values = torch.tensor([[1.0, 0.0], [1.0, 0.0], [2.0, 2.0], [2.0, 2.0]], dtype=F64)  # (S, B)
    drift = half_drift(values)
    assert drift.mean == pytest.approx(1.5)
    assert drift.sem == pytest.approx(0.5)
    assert drift.first == pytest.approx(0.5) and drift.second == pytest.approx(2.0)
    # an odd number of samples leaves the middle one out
    odd = torch.cat([values[:2], torch.full((1, 2), 99.0, dtype=F64), values[2:]])
    assert half_drift(odd).mean == pytest.approx(1.5)
    with pytest.raises(ValueError, match="2 samples"):
        half_drift(values[:1])


def _toy_dataset(dims: list[int], radii: list[float], P: int = 3000):
    cfg = DataConfig(task="toy", P=P, D_in=sum(dims), toy_sector_dims=dims, toy_sector_radii=radii)
    return make_dataset(cfg, torch.device("cpu"), F64)


def test_the_chain_mir_of_disentangled_neurons_is_high_and_of_mixed_ones_low():
    dataset = _toy_dataset([2, 2], [1.0, 1.0])
    sectors = Sectors(S=dataset.extras["S"], dims=(2, 2))
    rows = [(a, [math.cos(t), math.sin(t)]) for a in (0, 1) for t in (0.0, 1.0, 2.0, 3.0)]
    pure = _encoder(sectors, rows)
    mixed = pure + _encoder(sectors, [(1 - a, u) for a, u in rows])
    Ws = torch.stack([torch.stack([pure, mixed])])  # (S=1, B=2, N, K)
    mir = chain_mir((7,), Ws, None, dataset, IDENTITY, n_bins=10, n_shuffles=2, seed=0)
    assert mir.epochs == (7,) and mir.corrected.shape == (1, 2)
    assert mir.corrected[0, 0] > 0.9
    assert mir.corrected[0, 1] < 0.3
    assert (mir.chance < 0.3).all()


def test_the_chain_mir_needs_two_sectors():
    dataset = _toy_dataset([4], [1.0], P=200)
    Ws = torch.randn(1, 2, 3, 4, dtype=F64)
    with pytest.raises(ValueError, match="two factor groups"):
        chain_mir((1,), Ws, None, dataset, IDENTITY, n_bins=10, n_shuffles=1, seed=0)


def test_the_chain_seed_measures_are_the_rotation_null_of_each_sample():
    sectors = _sectors((2, 2))
    Ws = torch.randn(2, 3, 5, 4, dtype=F64)  # (S, B, N, K)
    excess, self_rotation = chain_seed_measures(Ws, sectors, n_rotations=4, seed=0)
    assert excess.shape == (2, 2) and self_rotation.shape == (2, 3, 2)
    null = rotation_null_similarity(Ws[1], sectors, 4, 0)
    off = ~torch.eye(3, dtype=torch.bool)
    torch.testing.assert_close(excess[1], (null.between - null.null)[off].mean(dim=0))
    torch.testing.assert_close(self_rotation[1], torch.diagonal(null.null, dim1=0, dim2=1).T)


# ------------------------------------------------------------------------------ history
def test_a_history_column_becomes_a_steps_by_members_array():
    history = {"epoch": [1, 2], "mse": [[1.0, 2.0], [3.0, 4.0]], "loss": [5.0, 6.0]}
    assert history_array(history, "mse").tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert history_array(history, "loss").tolist() == [[5.0], [6.0]]
    with pytest.raises(KeyError, match="neg_l2"):
        history_array(history, "neg_l2")


def test_the_temperature_of_a_known_step_size():
    step, beta = 0.2, 1e5
    epochs = torch.arange(1, 101) * 10  # 10 .. 1000
    msd = torch.full((100, 2), 1.5 * 2 * step / beta, dtype=F64)
    msd[:, 1] *= 2
    edges, ratio = temperature_windows(epochs, msd, step, beta, n_windows=4)
    assert edges.tolist() == [0.0, 250.0, 500.0, 750.0, 1000.0]
    torch.testing.assert_close(ratio[:, 0], torch.full((4,), 1.5, dtype=F64))
    torch.testing.assert_close(ratio[:, 1], torch.full((4,), 3.0, dtype=F64))


# ------------------------------------------------------------------------------ the output
def test_the_output_agreement_with_the_target_map():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(500, 3, dtype=F64, generator=generator)
    M = haar_orthogonal(4, 2)[:, :3]
    y = x @ M.T
    Z = torch.stack([y, x @ (2 * M).T + 0.5, y + 0.1 * torch.randn(500, 4, dtype=F64)])
    out = output_agreement(x, y, Z, M)
    assert out.fit[0] == pytest.approx(0.0, abs=1e-20)
    assert out.map_error[0] == pytest.approx(0.0, abs=1e-12)
    assert out.map_error[1] == pytest.approx(1.0)
    torch.testing.assert_close(out.maps[1], 2 * M)
    assert out.offset[1] == pytest.approx(0.5 * 2)  # ||(0.5, 0.5, 0.5, 0.5)||
    assert out.fit[2] == pytest.approx(0.01 / (y.square().mean()).item(), rel=0.15)
    assert 0 < out.map_error[2] < 0.05


# ------------------------------------------------------------------------------ seed references
def _ring(n: int, weights=None, offset: float = 0.0) -> torch.Tensor:
    """(n, 2) rows at angles offset + 2 pi k / n with squared norms `weights` (default 1)."""
    angles = offset + 2 * math.pi * torch.arange(n, dtype=F64) / n
    norms = (
        torch.ones(n, dtype=F64) if weights is None else torch.as_tensor(weights, dtype=F64).sqrt()
    )
    return norms[:, None] * torch.stack([angles.cos(), angles.sin()], dim=1)


def test_the_block_self_rotation_is_the_rotation_nulls_diagonal():
    sectors = _sectors((2, 3))
    W = torch.randn(7, 5, dtype=F64, generator=torch.Generator().manual_seed(4))
    rotations = sector_rotations(sectors.dims, 6, seed=2)
    null = rotation_null_similarity(W[None], sectors, 6, 2).null[0, 0]
    blocks = (W @ sectors.S).split(sectors.dims, dim=1)
    for a, block in enumerate(blocks):
        found = block_self_rotation(block, [r[a] for r in rotations])
        assert found == pytest.approx(null[a].item(), rel=1e-10)


def test_the_gram_matched_reference_keeps_the_gram_and_the_weights_only_one_the_weights():
    block = torch.randn(12, 2, dtype=F64, generator=torch.Generator().manual_seed(1))
    rng = np.random.default_rng(0)
    matched = reference_block(block, rng, match_gram=True)
    torch.testing.assert_close(matched.T @ matched, block.T @ block)
    plain = reference_block(block, rng, match_gram=False)
    torch.testing.assert_close(plain.square().sum(dim=1), block.square().sum(dim=1))
    assert not torch.allclose(plain, block)


def test_a_member_drawn_from_the_reference_law_sits_at_its_reference():
    """Members whose directions are iid uniform, with fixed weights: self - weights-only
    reference is 0 in expectation."""
    rng = np.random.default_rng(5)
    weights = torch.linspace(0.2, 1.0, 10, dtype=F64)
    rotations = [haar_orthogonal(2, rng) for _ in range(30)]
    gaps = []
    for _ in range(40):
        member = reference_block(_ring(10, weights), rng, match_gram=False)
        ref = reference_self_rotation(member, rotations, rng, n_draws=10, match_gram=False)
        gaps.append(block_self_rotation(member, rotations) - ref[0])
    gaps = torch.tensor(gaps)
    assert abs(gaps.mean()) < 3 * gaps.std() / math.sqrt(len(gaps))


def test_an_even_ring_sits_above_and_tight_clusters_below_the_matched_reference():
    rng = np.random.default_rng(6)
    rotations = [haar_orthogonal(2, rng) for _ in range(30)]
    even = _ring(16)
    clustered = torch.cat([_ring(4, offset=0.02 * k) for k in range(4)])  # 4 clusters, 90 apart
    for block, sign in ((even, 1), (clustered, -1)):
        ref, sd = reference_self_rotation(block, rotations, rng, n_draws=20, match_gram=True)
        assert sign * (block_self_rotation(block, rotations) - ref) > 3 * sd / math.sqrt(20)


def test_the_seed_summary_holds_every_reference_per_member_and_sector():
    sectors = _sectors((2, 2))
    Ws = torch.randn(3, 8, 4, dtype=F64, generator=torch.Generator().manual_seed(2))
    summary = seed_summary(Ws, sectors, n_rotations=5, n_draws=3, n_gauge=2, seed=0)
    for name in ("self_rotation", "matched", "matched_sd", "weights_only", "gauge"):
        assert getattr(summary, name).shape == (3, 2)
    assert summary.excess.shape == (6, 2)  # ordered pairs of distinct members
    null = rotation_null_similarity(Ws, sectors, 5, 0)
    torch.testing.assert_close(summary.self_rotation, torch.diagonal(null.null, dim1=0, dim2=1).T)


# ------------------------------------------------------------------------------ allocation
def test_the_allocation_counts_argmax_pure_neurons_and_the_participation_ratio():
    norms = torch.tensor([[2.0, 0.0], [1.0, 0.0], [1.0, 0.9], [0.0, 1.0]], dtype=F64)
    allocation = sector_allocation(norms, quiet=0.1)
    assert allocation.argmax.tolist() == [3, 1]
    assert allocation.pure.tolist() == [2, 1]
    # PR_a = (sum n^2)^2 / sum n^4: sector 0 (4 + 1 + 1)^2 / (16 + 1 + 1), sector 1 by hand
    torch.testing.assert_close(allocation.participation[0], torch.tensor(36 / 18, dtype=F64))
    expected = torch.tensor(1.81**2 / (0.81**2 + 1), dtype=F64)
    torch.testing.assert_close(allocation.participation[1], expected)


# ------------------------------------------------------------------------------ ensemble tuning
def test_the_ensemble_tuning_stacks_each_members_profile_and_population_map():
    sectors = _sectors((2, 2))
    Ws = torch.randn(2, 6, 4, dtype=F64, generator=torch.Generator().manual_seed(3))
    bs = torch.rand(2, 6, dtype=F64)
    tuning = ensemble_tuning(Ws, bs, sectors, RELU, radii=(1.0, 0.5), n_points=9, grid=7)
    assert tuning.profiles.shape == (2, 9, 2)  # (M, T, B)
    torch.testing.assert_close(
        tuning.profiles[1, :, 0], aligned_profile(Ws[0], bs[0], sectors, RELU, tuning.t[1])[1]
    )
    coords, _, _ = disk_grid(0.5, 7)
    expected = population_map(Ws[1], bs[1], sectors, 1, RELU, coords, sector_plane(2))
    torch.testing.assert_close(tuning.maps[1][1], expected)
    assert tuning.counts.shape == (2, 2)


# ------------------------------------------------------------------------------ small helpers
def test_the_drift_threshold_is_the_t_quantile_with_B_minus_1_degrees_of_freedom():
    assert drift_threshold(8) == pytest.approx(2.3646, abs=1e-4)


def test_the_rate_nonlinearity_is_0_for_id_and_known_for_tanh():
    W = torch.tensor([[1.0]], dtype=F64)
    x = torch.tensor([[0.5], [-1.0]], dtype=F64)
    assert rate_nonlinearity(W, None, x, IDENTITY) == 0.0
    tanh = get_phi("tanh")
    expected = (abs(math.tanh(0.5) - 0.5) + abs(math.tanh(-1.0) + 1.0)) / 1.5
    assert rate_nonlinearity(W, None, x, tanh) == pytest.approx(expected)
