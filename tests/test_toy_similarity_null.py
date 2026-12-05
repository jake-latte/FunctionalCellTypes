"""The split-half null of the seed similarity (`fct.toy_analysis.split_half_similarity`).

`loading_similarity` is 1 for the same weighted directions and lower when two arrangements
differ, but how far below 1 two *independent draws of the same arrangement* sit depends on N
and kappa. The null answers that: the similarity between two random halves of one member's
neurons. The between-seed value is taken on halves too (half of A against half of B), so both
compare N/2 neurons with N/2 neurons. Synthetic cases with known answers, in the sector basis
rotated by a random S."""

import math

import pytest
import torch

from fct.toy_analysis import Sectors, split_half_similarity

F64 = torch.float64


def _sectors(dims, seed: int = 0) -> Sectors:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(sum(dims), sum(dims), dtype=F64, generator=gen))
    return Sectors(S=q * torch.sign(torch.diagonal(r)), dims=tuple(dims))


def _on_circle(angles: torch.Tensor, sec: Sectors) -> torch.Tensor:
    """Unit neurons at `angles` in a single 2-d sector, in data coordinates (W = U~ S^T)."""
    return torch.stack([angles.cos(), angles.sin()], dim=1) @ sec.S.T


def _clusters(centres, sec: Sectors, per_cluster: int = 8) -> torch.Tensor:
    """Tight clusters of neurons (spread 0.1 rad) at the given centre angles."""
    spread = torch.linspace(-0.05, 0.05, per_cluster, dtype=F64)
    return _on_circle(torch.cat([c + spread for c in centres]), sec)


QUARTER = math.pi / 2
SQUARE = [j * QUARTER for j in range(4)]
SQUARE_45 = [QUARTER / 2 + j * QUARTER for j in range(4)]


def _drawn_clusters(centres, sec: Sectors, seed: int, per_cluster: int = 16) -> torch.Tensor:
    """Neurons drawn independently around the centres (normal jitter, 0.3 rad)."""
    gen = torch.Generator().manual_seed(seed)
    jitter = 0.3 * torch.randn(len(centres), per_cluster, dtype=F64, generator=gen)
    return _on_circle((torch.tensor(centres, dtype=F64)[:, None] + jitter).reshape(-1), sec)


def test_two_draws_of_one_arrangement_sit_at_the_null():
    """Two members draw their neurons independently from one clustered law: their halves are
    as alike as two halves of one member, up to the split and draw noise."""
    sec = _sectors((2,), seed=1)
    Ws = torch.stack([_drawn_clusters(SQUARE, sec, seed) for seed in (2, 3)])
    null = split_half_similarity(Ws, sec, n_splits=200, seed=0)
    assert null.within.shape == (2, 1) and null.between.shape == (2, 2, 1)
    assert null.between[0, 1, 0].item() == pytest.approx(null.within.mean().item(), abs=0.03)
    assert null.within.min().item() > 0.8


def test_a_copy_of_one_member_sits_above_the_null():
    """A copy shares its neurons, so its halves can overlap the other member's, which two
    halves of one member never do: identical arrangements read above the null, not at it."""
    sec = _sectors((2,), seed=1)
    a = _drawn_clusters(SQUARE, sec, seed=2)
    b = a[torch.randperm(a.shape[0], generator=torch.Generator().manual_seed(2))]
    null = split_half_similarity(torch.stack([a, b]), sec, n_splits=200, seed=0)
    assert null.between[0, 1, 0].item() > null.within[0, 0].item()


def test_rotated_arrangements_sit_well_below_the_null():
    sec = _sectors((2,), seed=3)
    Ws = torch.stack([_clusters(SQUARE, sec), _clusters(SQUARE_45, sec)])
    null = split_half_similarity(Ws, sec, n_splits=50, seed=0)
    assert null.between[0, 1, 0].item() < 0.2
    assert null.within.min().item() > 0.8


def test_the_diagonal_of_between_is_within_and_between_is_symmetric_on_average():
    sec = _sectors((2, 1), seed=4)
    gen = torch.Generator().manual_seed(5)
    Ws = torch.randn(3, 16, 3, dtype=F64, generator=gen)
    null = split_half_similarity(Ws, sec, n_splits=400, seed=1)
    torch.testing.assert_close(torch.diagonal(null.between, dim1=0, dim2=1), null.within.T)
    # half 1 of a against half 2 of b, and the reverse, are the same law
    torch.testing.assert_close(null.between, null.between.transpose(0, 1), atol=0.03, rtol=0)


def test_a_member_whose_neurons_share_one_direction_has_a_null_of_one():
    sec = _sectors((2,), seed=6)
    a = _on_circle(torch.zeros(6, dtype=F64), sec) * torch.arange(1, 7, dtype=F64)[:, None]
    null = split_half_similarity(a[None], sec, n_splits=5, seed=0)
    torch.testing.assert_close(null.within, torch.ones(1, 1, dtype=F64))


def test_the_splits_are_reproducible_from_the_seed():
    sec = _sectors((2,), seed=7)
    Ws = torch.randn(2, 10, 2, dtype=F64, generator=torch.Generator().manual_seed(8))
    first = split_half_similarity(Ws, sec, n_splits=3, seed=11)
    torch.testing.assert_close(first.within, split_half_similarity(Ws, sec, 3, seed=11).within)
    assert not torch.equal(first.within, split_half_similarity(Ws, sec, 3, seed=12).within)
    assert first.n_splits == 3


def test_an_unloaded_sector_gives_nan():
    sec = _sectors((1, 1), seed=9)
    u = torch.zeros(4, 2, dtype=F64)
    u[:, 0] = 1.0
    null = split_half_similarity((u @ sec.S.T)[None], sec, n_splits=2, seed=0)
    assert null.within[0, 0].item() == pytest.approx(1.0)
    assert math.isnan(null.within[0, 1].item())


@pytest.mark.parametrize(
    ("shape", "n_splits", "match"),
    [((2, 1, 2), 1, "at least 2 neurons"), ((2, 4, 2), 0, "n_splits"), ((4, 2), 1, r"\(B, N, K\)")],
)
def test_bad_inputs_are_refused(shape, n_splits, match):
    sec = _sectors((2,), seed=10)
    with pytest.raises(ValueError, match=match):
        split_half_similarity(torch.ones(shape, dtype=F64), sec, n_splits=n_splits)
