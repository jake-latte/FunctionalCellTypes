"""The rotation null of the seed similarity (`fct.toy_analysis.rotation_null_similarity`).

`loading_similarity` is 1 for the same weighted directions and lower when two arrangements
differ, but its value for two *independent draws of one law* depends on N, kappa and the law.
The rotation null compares sim(a, b) with sim(a, R b), R Haar-random within each sector (in the
sector basis), at full N against full N. When the members' law is invariant under rotations
within the sectors, R b has the law of b and is independent of a, so the two have the same
expectation: the null is unbiased by construction. A split-half null (two halves of one
member) is not: the halves of a tight frame are complementary, which biases it low.

Synthetic cases with known answers, in the sector basis rotated by a random S. The laws:
- tight frames: each member a Haar O(N) rotation of one fixed Gram (the phi = id gauge);
- stratified: one neuron per arc of 2 pi / N, jittered within its arc;
- iid: rows iid uniform on the circle.
Each is rotation-invariant, so between = null must hold within the Monte Carlo error.
"""

import math

import numpy as np
import pytest
import torch

from fct.toy_analysis import (
    Sectors,
    gauge_reference,
    gauged,
    haar_orthogonal,
    loading_similarity,
    rotate_within_sectors,
    rotation_null_similarity,
)

F64 = torch.float64
N, B, REPLICATES = 64, 8, 6


def _sectors(dims, seed: int = 0) -> Sectors:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(sum(dims), sum(dims), dtype=F64, generator=gen))
    return Sectors(S=q * torch.sign(torch.diagonal(r)), dims=tuple(dims))


def _on_circle(angles: torch.Tensor, sec: Sectors) -> torch.Tensor:
    """Unit neurons at `angles` in a single 2-d sector, in data coordinates (W = U~ S^T)."""
    return torch.stack([angles.cos(), angles.sin()], dim=1) @ sec.S.T


def _tight(sec: Sectors, gen: torch.Generator) -> torch.Tensor:
    d = sec.K
    o, _ = torch.linalg.qr(torch.randn(N, N, dtype=F64, generator=gen))
    return o[:, :d] @ sec.S.T


def _stratified(sec: Sectors, gen: torch.Generator) -> torch.Tensor:
    arcs = torch.arange(N, dtype=F64) + torch.rand(N, dtype=F64, generator=gen)
    return _on_circle(2 * math.pi * arcs / N, sec)


def _iid(sec: Sectors, gen: torch.Generator) -> torch.Tensor:
    return _on_circle(2 * math.pi * torch.rand(N, dtype=F64, generator=gen), sec)


def _excess(Ws: torch.Tensor, sec: Sectors, seed: int) -> float:
    """Mean over ordered pairs a != b of between - null (sector 0)."""
    result = rotation_null_similarity(Ws, sec, n_rotations=40, seed=seed)
    off = ~torch.eye(Ws.shape[0], dtype=torch.bool)
    return (result.between[:, :, 0][off] - result.null[:, :, 0][off]).mean().item()


@pytest.mark.parametrize(("law", "d"), [("tight", 2), ("tight", 4), ("stratified", 2), ("iid", 2)])
def test_the_null_is_unbiased_for_rotation_invariant_laws(law, d):
    sec = _sectors((d,), seed=d)
    make = {"tight": _tight, "stratified": _stratified, "iid": _iid}[law]
    gen = torch.Generator().manual_seed(100 + d)
    excess = torch.tensor(
        [
            _excess(torch.stack([make(sec, gen) for _ in range(B)]), sec, seed=rep)
            for rep in range(REPLICATES)
        ]
    )
    se = excess.std() / math.sqrt(REPLICATES)
    # The split-half null's bias on these laws was +0.02 to +0.1; this must be far smaller.
    assert abs(excess.mean().item()) < max(3 * se.item(), 0.005)
    assert abs(excess.mean().item()) < 0.01


def _clusters(centres, sec: Sectors, per_cluster: int = 8) -> torch.Tensor:
    spread = torch.linspace(-0.05, 0.05, per_cluster, dtype=F64)
    return _on_circle(torch.cat([c + spread for c in centres]), sec)


QUARTER = math.pi / 2
SQUARE = [j * QUARTER for j in range(4)]
SQUARE_45 = [QUARTER / 2 + j * QUARTER for j in range(4)]


def test_arrangements_rotated_by_45_degrees_sit_below_the_null():
    """Two four-fold cluster patterns at their worst relative angle: the rotation null averages
    over every relative angle, so it sits clearly above their similarity."""
    sec = _sectors((2,), seed=3)
    result = rotation_null_similarity(
        torch.stack([_clusters(SQUARE, sec), _clusters(SQUARE_45, sec)]), sec, n_rotations=200
    )
    between, null = result.between[0, 1, 0].item(), result.null[0, 1, 0].item()
    assert between < 0.2
    assert null - between > 0.15


def test_the_same_arrangement_sits_above_the_null_and_self_rotation_reads_anisotropy():
    sec = _sectors((2,), seed=4)
    a = _clusters(SQUARE, sec)
    result = rotation_null_similarity(torch.stack([a, a.flip(0)]), sec, n_rotations=200)
    assert result.between[0, 1, 0].item() == pytest.approx(1.0)
    assert result.null[0, 1, 0].item() < 0.7
    # an isotropic member (stratified, dense) is barely changed by a rotation
    iso = rotation_null_similarity(
        _stratified(sec, torch.Generator().manual_seed(5))[None], sec, n_rotations=50
    )
    assert iso.null[0, 0, 0].item() > 0.95


def test_rotating_within_sectors_keeps_each_sectors_gram_spectrum_and_the_other_sectors():
    sec = _sectors((2, 3), seed=6)
    W = torch.randn(10, 5, dtype=F64, generator=torch.Generator().manual_seed(7))
    rng_rot = [haar_orthogonal(2, seed=1), torch.eye(3, dtype=F64)]
    rotated = rotate_within_sectors(W, sec, rng_rot)
    u, v = W @ sec.S, rotated @ sec.S
    torch.testing.assert_close(v[:, 2:], u[:, 2:])
    torch.testing.assert_close(v[:, :2].norm(dim=1), u[:, :2].norm(dim=1))
    q = haar_orthogonal(4, seed=2)
    torch.testing.assert_close(q.T @ q, torch.eye(4, dtype=F64))


def test_the_rotations_are_reproducible_from_the_seed_and_nan_marks_an_unloaded_sector():
    sec = _sectors((1, 2), seed=8)
    u = torch.zeros(6, 3, dtype=F64)
    u[:, 1:] = torch.randn(6, 2, dtype=F64, generator=torch.Generator().manual_seed(9))
    Ws = torch.stack([u @ sec.S.T, u.flip(0) @ sec.S.T])
    first = rotation_null_similarity(Ws, sec, n_rotations=5, seed=3)
    again = rotation_null_similarity(Ws, sec, n_rotations=5, seed=3)
    torch.testing.assert_close(first.null, again.null, equal_nan=True)
    assert math.isnan(first.null[0, 1, 0].item()) and math.isnan(first.between[0, 1, 0].item())
    assert math.isfinite(first.null[0, 1, 1].item())
    assert first.n_rotations == 5


@pytest.mark.parametrize(
    ("shape", "n_rotations", "match"),
    [((2, 4, 2), 0, "n_rotations"), ((4, 2), 1, r"\(B, N, K\)")],
)
def test_bad_inputs_are_refused(shape, n_rotations, match):
    sec = _sectors((2,), seed=10)
    with pytest.raises(ValueError, match=match):
        rotation_null_similarity(torch.ones(shape, dtype=F64), sec, n_rotations=n_rotations)


def test_the_batched_kernels_equal_loading_similarity_pair_by_pair():
    """between is loading_similarity of each pair, and one rotation's null is that of the pair
    with the second member rotated by rotate_within_sectors (two sectors, a silent neuron)."""
    sec = _sectors((2, 3), seed=11)
    gen = torch.Generator().manual_seed(12)
    Ws = torch.randn(3, 9, 5, dtype=F64, generator=gen)
    Ws[1, 4] = 0.0
    result = rotation_null_similarity(Ws, sec, n_rotations=1, seed=13)
    rng = np.random.default_rng(13)
    rotations = [haar_orthogonal(d, rng) for d in sec.dims]
    for a in range(3):
        for b in range(3):
            torch.testing.assert_close(result.between[a, b], loading_similarity(Ws[a], Ws[b], sec))
            rotated = rotate_within_sectors(Ws[b], sec, rotations)
            torch.testing.assert_close(result.null[a, b], loading_similarity(Ws[a], rotated, sec))


# ---------------------------------------------------------------------------- gauge reference
def _random_clusters(sec: Sectors, gen: torch.Generator, n_clusters: int = 4) -> torch.Tensor:
    """N neurons in tight clusters at random angles: a strongly anisotropic arrangement."""
    centres = 2 * math.pi * torch.rand(n_clusters, dtype=F64, generator=gen)
    spread = 0.05 * torch.randn(n_clusters, N // n_clusters, dtype=F64, generator=gen)
    return _on_circle((centres[:, None] + spread).reshape(-1), sec)


def test_the_gauge_reference_keeps_the_gram():
    sec = _sectors((2,), seed=20)
    W = _random_clusters(sec, torch.Generator().manual_seed(21))
    ref = gauge_reference(W, sec, n_gauge=3, n_rotations=5, seed=0)
    assert ref.mean.shape == (1,) and ref.sd.shape == (1,)
    torch.testing.assert_close(gauged(W, seed=0).T @ gauged(W, seed=0), W.T @ W)


def test_a_clustered_member_sits_far_below_its_gauge_reference():
    """Randomly oriented seeds: between = null (the rotation null cannot see them), but each
    member's self-rotation is far below the reference of its own Gram."""
    sec = _sectors((2,), seed=22)
    gen = torch.Generator().manual_seed(23)
    Ws = torch.stack([_random_clusters(sec, gen) for _ in range(4)])
    own = torch.diagonal(rotation_null_similarity(Ws, sec, n_rotations=60, seed=1).null[:, :, 0])
    refs = torch.stack([gauge_reference(W, sec, n_gauge=10, n_rotations=30, seed=2).mean[0]
                        for W in Ws])  # fmt: skip
    assert (refs - own).min().item() > 0.1


def test_an_unstructured_member_sits_at_its_gauge_reference():
    sec = _sectors((2,), seed=24)
    W = gauged(_random_clusters(sec, torch.Generator().manual_seed(25)), seed=7)
    own = rotation_null_similarity(W[None], sec, n_rotations=60, seed=3).null[0, 0, 0].item()
    ref = gauge_reference(W, sec, n_gauge=20, n_rotations=30, seed=4)
    assert abs(own - ref.mean[0].item()) < 3 * ref.sd[0].item() + 0.01
