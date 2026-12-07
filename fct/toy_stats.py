"""Pure analyses behind the toy notebook (`notebooks/build_toy.py`): what a trained toy net, its
chain samples and its history show beyond the per-network measures of `fct.toy_analysis`.

No file access and no plotting: tensors in, tensors (or small dataclasses) out. Conventions are
`fct.toy_analysis`'s: the encoder W (N, K) with h = W z + b, the sector basis z = S z~, the
sector-basis loadings U~ = W S, and n_{a,i} = ||u~_{a,i}|| (`loading_norms`).

  tuning maps     A neuron's rate over one sector's latents with every other sector held at 0
                  (`slice_rates`): z~_a = plane @ (t_1, t_2), so the map is exact and noise-free,
                  but it does not show what the other sectors add to a mixed neuron (its map in
                  each sector does). A 2-d sector is its own plane; a larger one is sliced in its
                  first two sector-basis axes (`sector_plane`), and `plane_fraction` says how
                  much of a neuron's loading lies in that plane.
  aligned profile Members are not aligned neuron by neuron (the gauge h -> R h for phi = id, and
                  the neurons' order), so raw neuron i is never averaged across members. Each
                  neuron is instead read in its own frame: along its preferred direction e in its
                  dominant sector its rate is phi(n t + b) (`aligned_profile`), which can be
                  averaged over a sector's neurons and then over members.
  population map  The mean rate over all of a member's neurons on one sector's disk
                  (`population_map`): invariant to the neurons' order and, for phi = id, to the
                  gauge. Members share S (one data seed), so it is averaged over members in the
                  sector basis.
  gram            Q~ = (W S)^T (W S) is invariant under h -> R h, so its member mean and SE
                  (`gram_mean_sem`) estimate E Q~; U itself is not averaged.
"""

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from fct.modularity import layer_mir_report
from fct.spectrum import member_mean_sem
from fct.tasks import Dataset
from fct.toy_analysis import (
    Sectors,
    ToyMeasures,
    active_neurons,
    hidden_rates,
    loading_norms,
    mixing_summary,
    nonneg_fraction,
    off_block_mass,
    rotation_null_similarity,
    sector_gram,
    sector_loadings,
    sector_weights,
)

Phi = Callable[[Tensor], Tensor]


# ------------------------------------------------------------------------------ neurons
def dominant_sector(norms: Tensor) -> Tensor:
    """(N,) the sector each neuron loads most (the first of tied sectors)."""
    if norms.ndim != 2:
        raise ValueError(f"norms must have shape (N, M), got {tuple(norms.shape)}")
    return norms.argmax(dim=1)


def neuron_order(norms: Tensor) -> Tensor:
    """(N,) neuron indices sorted by dominant sector, then by the loading on it, largest first;
    ties keep the earlier index first (a stable sort)."""
    dominant = dominant_sector(norms)
    loading = norms.gather(1, dominant[:, None])[:, 0]
    by_loading = torch.sort(-loading, stable=True).indices
    return by_loading[torch.sort(dominant[by_loading], stable=True).indices]


def representative_neurons(
    norms: Tensor, mixing: Tensor, per_sector: int = 2
) -> list[tuple[int, str]]:
    """Neurons to show, with a label each: per sector the `per_sector` neurons that load it most
    among those whose dominant sector it is, then (with two sectors or more) the most mixed
    active neuron if it is not shown already. Silent neurons (mixing NaN) are never chosen."""
    if per_sector < 1:
        raise ValueError(f"per_sector must be at least 1, got {per_sector}")
    active = ~mixing.isnan()
    dominant = dominant_sector(norms)
    chosen: list[tuple[int, str]] = []
    for a in range(norms.shape[1]):
        members = torch.nonzero(active & (dominant == a))[:, 0]
        ranked = members[torch.sort(-norms[members, a], stable=True).indices]
        chosen += [(int(i), f"sector {a}, rank {r + 1}") for r, i in enumerate(ranked[:per_sector])]
    if norms.shape[1] > 1 and active.any():
        most = int(torch.where(active, mixing, torch.full_like(mixing, -1.0)).argmax())
        if most not in [i for i, _ in chosen]:
            chosen.append((most, f"most mixed (m = {mixing[most]:.2f})"))
    return chosen


# ------------------------------------------------------------------------------ tuning maps
def sector_plane(d: int) -> Tensor:
    """(d, 2) the plane a sector's tuning map is drawn in, as orthonormal columns in the
    sector's own basis: its first two axes (the whole sector for d = 2). ValueError for d = 1,
    which has no 2-D map."""
    if d < 2:
        raise ValueError(f"a 1-d sector has no 2-D tuning map (d = {d})")
    return torch.eye(d, 2, dtype=torch.float64)


def disk_grid(radius: float, n: int) -> tuple[Tensor, Tensor, tuple[float, float, float, float]]:
    """An n x n grid over [-radius, radius]^2: (coords (n^2, 2) as (t_1, t_2), row-major in
    (t_2, t_1) so that coords.reshape(n, n, 2) is an image with t_2 up; inside (n^2,) bool, the
    points within the disk; extent (left, right, bottom, top) for imshow)."""
    if radius <= 0 or n < 2:
        raise ValueError(f"need a positive radius and n >= 2, got {radius} and {n}")
    t = torch.linspace(-radius, radius, n, dtype=torch.float64)
    t2, t1 = torch.meshgrid(t, t, indexing="ij")
    coords = torch.stack([t1.reshape(-1), t2.reshape(-1)], dim=1)
    inside = coords.norm(dim=1) <= radius * (1 + 1e-12)
    return coords, inside, (-radius, radius, -radius, radius)


def _sector_inputs(sectors: Sectors, sector: int, coords: Tensor, plane: Tensor) -> Tensor:
    """(G, K) data-basis inputs z = S_a (plane @ t) with every other sector at 0."""
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (G, 2), got {tuple(coords.shape)}")
    d = sectors.dims[sector]
    if plane.shape != (d, 2):
        raise ValueError(f"the plane of sector {sector} must be ({d}, 2), got {tuple(plane.shape)}")
    start = sum(sectors.dims[:sector])
    S_a = sectors.S[:, start : start + d]
    return coords.to(S_a.dtype) @ plane.to(S_a.dtype).T @ S_a.T


def slice_rates(
    W: Tensor,
    b: Tensor | None,
    sectors: Sectors,
    sector: int,
    phi: Phi,
    coords: Tensor,
    plane: Tensor,
) -> Tensor:
    """(G, N) phi(h) of every neuron at the points z~_a = plane @ t (t = coords[g]) of `sector`,
    every other sector held at 0."""
    z = _sector_inputs(sectors, sector, coords, plane).to(W.dtype)
    return hidden_rates(W, b, z, phi)


def plane_fraction(W: Tensor, sectors: Sectors, sector: int, plane: Tensor) -> Tensor:
    """(N,) the share ||u~_a plane||^2 / ||u~_a||^2 of each neuron's loading on `sector` that
    lies in the drawn plane (1 for a 2-d sector); NaN for a neuron that does not load it."""
    block = sector_loadings(W, sectors)[sector]
    inside = (block @ plane.to(block.dtype)).square().sum(dim=1)
    total = block.square().sum(dim=1)
    return inside / total.where(total > 0, torch.full_like(total, math.nan))


def aligned_profile(W: Tensor, b: Tensor | None, sectors: Sectors, phi: Phi, t: Tensor) -> Tensor:
    """(M, T): per sector a, the mean over the neurons whose dominant sector is a of
    phi(n_{a,i} t + b_i), each neuron's rate along its own preferred direction in that sector
    (every other sector at 0); NaN for a sector that no neuron prefers."""
    norms = loading_norms(W, sectors)
    dominant = dominant_sector(norms)
    bias = torch.zeros(W.shape[0], dtype=W.dtype) if b is None else b
    rates = phi(norms[:, :, None] * t.to(W.dtype)[None, None, :] + bias[:, None, None])  # (N, M, T)
    profiles = [
        rates[dominant == a, a].mean(dim=0)
        if (dominant == a).any()
        else torch.full((len(t),), math.nan, dtype=W.dtype)
        for a in range(sectors.M)
    ]
    return torch.stack(profiles)


def population_map(
    W: Tensor,
    b: Tensor | None,
    sectors: Sectors,
    sector: int,
    phi: Phi,
    coords: Tensor,
    plane: Tensor,
) -> Tensor:
    """(G,) the mean rate over all neurons on the slice of `sector` (`slice_rates`)."""
    return slice_rates(W, b, sectors, sector, phi, coords, plane).mean(dim=1)


# ------------------------------------------------------------------------------ covariance
@dataclass(frozen=True)
class DataCovariance:
    """The sample covariance of the data (mean subtracted, ddof 1) in the data basis and in the
    sector basis (S^T C S), its eigenvalues (largest first), the law's per-coordinate
    variances lambda_a repeated d_a times (largest first), and the per-sector mean of the
    sector-basis diagonal (the sample's lambda_a)."""

    data: Tensor
    sector: Tensor
    eigenvalues: Tensor
    law: Tensor
    sector_lambdas: Tensor


def data_covariance(x: Tensor, sectors: Sectors, law_lambdas: Tensor) -> DataCovariance:
    """`DataCovariance` of x (P, K) with the law's lambda_a (M,)."""
    if x.ndim != 2 or x.shape[1] != sectors.K:
        raise ValueError(f"x must have shape (P, K = {sectors.K}), got {tuple(x.shape)}")
    if law_lambdas.shape != (sectors.M,):
        raise ValueError(
            f"need one law lambda per sector ({sectors.M}), got {tuple(law_lambdas.shape)}"
        )
    data = torch.cov(x.T)
    S = sectors.S.to(data.dtype)
    sector = S.T @ data @ S
    diagonal = sector.diagonal().split(sectors.dims)
    law = torch.repeat_interleave(law_lambdas.to(data.dtype), torch.tensor(sectors.dims))
    return DataCovariance(
        data=data,
        sector=sector,
        eigenvalues=torch.linalg.eigvalsh(data).flip(0),
        law=law.sort(descending=True).values,
        sector_lambdas=torch.stack([block.mean() for block in diagonal]),
    )


# ------------------------------------------------------------------------------ gram
def gram_mean_sem(Ws: Tensor, sectors: Sectors) -> tuple[Tensor, Tensor]:
    """(mean, SE) (K, K) over members of Q~ = (W S)^T (W S), from Ws (B, N, K), B >= 2."""
    if Ws.ndim != 3 or Ws.shape[0] < 2:
        raise ValueError(f"need encoders of at least 2 members (B, N, K), got {tuple(Ws.shape)}")
    return member_mean_sem(torch.stack([sector_gram(W, sectors) for W in Ws]))


# ------------------------------------------------------------------------------ the chain
@dataclass(frozen=True)
class ChainMeasures:
    """Per chain sample and member (S, B): the mixing summary, the off-block mass and the
    non-negative fraction over active neurons, and the sector weights q (S, B, M)."""

    epochs: tuple[int, ...]
    mixing: Tensor
    off_block: Tensor
    q: Tensor
    nonneg: Tensor


def _check_chain(epochs: Sequence[int], Ws: Tensor, bs: Tensor | None) -> None:
    if Ws.ndim != 4 or Ws.shape[0] != len(epochs):
        raise ValueError(
            f"need encoders (S = {len(epochs)} samples, B, N, K), got {tuple(Ws.shape)}"
        )
    if bs is not None and bs.shape != Ws.shape[:3]:
        raise ValueError(f"biases must have shape {tuple(Ws.shape[:3])}, got {tuple(bs.shape)}")


def chain_measures(
    epochs: Sequence[int], Ws: Tensor, bs: Tensor | None, x: Tensor, sectors: Sectors, phi: Phi
) -> ChainMeasures:
    """`ChainMeasures` of the samples Ws (S, B, N, K), bs (S, B, N) or None, on the data x."""
    _check_chain(epochs, Ws, bs)

    def nonneg(W: Tensor, b: Tensor | None) -> float:
        return nonneg_fraction(hidden_rates(W, b, x, phi), active_neurons(W))[1]

    def bias(s: int, m: int) -> Tensor | None:
        return None if bs is None else bs[s, m]

    S, B = Ws.shape[:2]
    pairs = [(s, m) for s in range(S) for m in range(B)]

    def table(measure: Callable[[int, int], float]) -> Tensor:
        return torch.tensor([measure(s, m) for s, m in pairs], dtype=torch.float64).reshape(S, B)

    return ChainMeasures(
        epochs=tuple(epochs),
        mixing=table(lambda s, m: mixing_summary(loading_norms(Ws[s, m], sectors))),
        off_block=table(lambda s, m: off_block_mass(Ws[s, m], sectors)),
        q=torch.stack([sector_weights(Ws[s, m], sectors) for s, m in pairs])
        .reshape(S, B, sectors.M)
        .to(torch.float64),
        nonneg=table(lambda s, m: nonneg(Ws[s, m], bias(s, m))),
    )


@dataclass(frozen=True)
class Drift:
    """Over the chain samples: the member means of the first and second half (the middle sample
    of an odd count left out), and the mean and SE over members of each member's second-half
    mean minus its first-half mean (members are independent, so the SE is honest even though
    samples of one chain are correlated)."""

    first: float
    second: float
    mean: float
    sem: float


def half_drift(values: Tensor) -> Drift:
    """`Drift` of values (S, B), S >= 2 samples and B >= 2 members."""
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError(f"need at least 2 samples (S, B), got shape {tuple(values.shape)}")
    half = values.shape[0] // 2
    first, second = values[:half].mean(dim=0), values[-half:].mean(dim=0)
    mean, sem = member_mean_sem((second - first).to(torch.float64))
    return Drift(first.mean().item(), second.mean().item(), mean.item(), sem.item())


@dataclass(frozen=True)
class ChainMIR:
    """Per chain sample and member (S, B): the raw, shuffle-corrected and chance MIR of the
    hidden layer for the sector groups (`fct.modularity.layer_mir_report`)."""

    epochs: tuple[int, ...]
    raw: Tensor
    corrected: Tensor
    chance: Tensor


def chain_mir(
    epochs: Sequence[int],
    Ws: Tensor,
    bs: Tensor | None,
    dataset: Dataset,
    phi: Phi,
    n_bins: int,
    n_shuffles: int,
    seed: int,
) -> ChainMIR:
    """`ChainMIR` of the samples on the dataset (its factors are the sector-basis latents, its
    groups the sectors), with the MIR monitor's estimator. ValueError with fewer than two
    sectors: the MIR compares a neuron's information about two factor groups or more."""
    _check_chain(epochs, Ws, bs)
    groups = dataset.groups or {}
    if len(groups) < 2:
        raise ValueError(
            f"the MIR needs at least two factor groups (sectors); this dataset has {len(groups)}"
        )
    S, B = Ws.shape[:2]

    def report(s: int, m: int):
        rates = hidden_rates(Ws[s, m], None if bs is None else bs[s, m], dataset.x, phi)
        return layer_mir_report(rates, dataset.factors, groups, n_bins, n_shuffles, seed)

    reports = [[report(s, m) for m in range(B)] for s in range(S)]

    def table(key: str) -> Tensor:
        return torch.tensor(
            [[getattr(r, key) for r in row] for row in reports], dtype=torch.float64
        )

    return ChainMIR(tuple(epochs), table("mir"), table("mir_corrected"), table("mir_chance"))


def chain_seed_measures(
    Ws: Tensor, sectors: Sectors, n_rotations: int = 50, seed: int = 0
) -> tuple[Tensor, Tensor]:
    """Per chain sample, the rotation null of the members (`rotation_null_similarity`):
    (between - null, averaged over the ordered pairs of distinct members, (S, M); each member's
    self-rotation similarity, the null's diagonal, (S, B, M)). Needs B >= 2."""
    if Ws.ndim != 4 or Ws.shape[1] < 2:
        raise ValueError(f"need samples of at least 2 members (S, B, N, K), got {tuple(Ws.shape)}")
    off = ~torch.eye(Ws.shape[1], dtype=torch.bool)
    nulls = [rotation_null_similarity(W, sectors, n_rotations, seed) for W in Ws]
    excess = torch.stack([(n.between - n.null)[off].mean(dim=0) for n in nulls])
    self_rotation = torch.stack([torch.diagonal(n.null, dim1=0, dim2=1).T for n in nulls])
    return excess, self_rotation


# ------------------------------------------------------------------------------ history
def history_array(history: Mapping[str, list], key: str) -> np.ndarray:
    """(T, B) float64 of a logged loss part: an ensemble's entries are lists over members, a
    single network's numbers (B = 1). KeyError naming the key if it was not logged."""
    if key not in history:
        raise KeyError(f"the history has no {key!r}; it logged {sorted(history)}")
    values = np.asarray(history[key], dtype=np.float64)
    return values[:, None] if values.ndim == 1 else values


def temperature_windows(
    epochs: Tensor | np.ndarray,
    param_msd: Tensor | np.ndarray,
    step: float,
    beta: float,
    n_windows: int,
) -> tuple[Tensor, Tensor]:
    """(edges (n_windows + 1,), ratio (n_windows, B)): beta * mean(param_msd) / (2 h) per member
    over the logged steps in each window (edges[k], edges[k + 1]], the windows splitting
    [0, last logged epoch] evenly; NaN for a window with no log. param_msd / (2 h) is an SGLD
    step's effective temperature (`fct.sgld.SGLD.last_msd`), so the ratio is 1 at the nominal
    temperature 1 / beta; drift and minibatch gradient noise raise it."""
    epochs = torch.as_tensor(epochs, dtype=torch.float64)
    msd = torch.as_tensor(param_msd, dtype=torch.float64)
    if msd.ndim != 2 or msd.shape[0] != len(epochs):
        raise ValueError(f"param_msd must be (T = {len(epochs)}, B), got {tuple(msd.shape)}")
    if step <= 0 or beta <= 0 or n_windows < 1:
        raise ValueError(f"need step, beta > 0 and n_windows >= 1, got {step}, {beta}, {n_windows}")
    edges = torch.linspace(0.0, epochs.max().item(), n_windows + 1, dtype=torch.float64)

    def window(lo: float, hi: float) -> Tensor:
        inside = (epochs > lo) & (epochs <= hi)
        if not inside.any():
            return torch.full((msd.shape[1],), math.nan, dtype=torch.float64)
        return beta * msd[inside].mean(dim=0) / (2 * step)

    return edges, torch.stack([window(lo, hi) for lo, hi in itertools.pairwise(edges.tolist())])


# ------------------------------------------------------------------------------ the output
@dataclass(frozen=True)
class OutputAgreement:
    """Per member (B,): the fit mean (f - y)^2 / mean y^2 on the data, and the least-squares
    affine fit f ~ A z + c of the member's end-to-end map: ||A - M||_F / ||M||_F and ||c||;
    the fitted maps A (B, D, K)."""

    fit: Tensor
    map_error: Tensor
    offset: Tensor
    maps: Tensor


def output_agreement(x: Tensor, y: Tensor, Z: Tensor, M: Tensor) -> OutputAgreement:
    """`OutputAgreement` of the outputs Z (B, P, D) of the members on inputs x (P, K) with
    targets y (P, D) = x M^T. For phi = id the fitted A is the net's exact linear map."""
    if Z.ndim != 3 or Z.shape[1:] != y.shape or x.shape[0] != y.shape[0]:
        raise ValueError(f"need Z (B, P, D) matching y {tuple(y.shape)}, got {tuple(Z.shape)}")
    design = torch.cat([x, torch.ones(x.shape[0], 1, dtype=x.dtype)], dim=1).to(torch.float64)
    Z64, y64, M64 = Z.to(torch.float64), y.to(torch.float64), M.to(torch.float64)
    coef = torch.linalg.lstsq(design, Z64.transpose(0, 1).reshape(x.shape[0], -1)).solution
    coef = coef.reshape(x.shape[1] + 1, Z.shape[0], Z.shape[2]).transpose(0, 1)  # (B, K + 1, D)
    A = coef[:, :-1].transpose(1, 2)  # (B, D, K)
    return OutputAgreement(
        fit=(Z64 - y64).square().mean(dim=(1, 2)) / y64.square().mean(),
        map_error=torch.linalg.matrix_norm(A - M64) / torch.linalg.matrix_norm(M64),
        offset=coef[:, -1].norm(dim=1),
        maps=A,
    )


# ------------------------------------------------------------------------------ overview
# The overview's columns: key -> what it is. Each is a per-member value; the table shows the
# mean and SE over members.
OVERVIEW_COLUMNS = {
    "fit": "eval mse / mean y^2",
    "q_ratio": "q^_last / q^_first (predicted in brackets)",
    "off_block": "off-block mass",
    "anisotropy": "largest block anisotropy",
    "mixing": "mixing summary",
    "nonneg": "non-negative fraction",
    "negative": "mean negative part / mean |rate|",
    "bias_ratio": "median b / b*",
}


def _median_ratio(ratio: Tensor | None) -> float:
    return math.nan if ratio is None else ratio.nanmedian().item()


def overview_values(
    measures: Sequence[ToyMeasures], agreement: OutputAgreement
) -> dict[str, tuple[float, float]]:
    """(mean, SE over members) of each `OVERVIEW_COLUMNS` entry, plus "q_pred", the predicted
    q_last / q_first (SE 0). Needs B >= 2 members."""
    per_member = {
        "fit": agreement.fit.tolist(),
        "q_ratio": [(m.sector_weights[-1] / m.sector_weights[0]).item() for m in measures],
        "off_block": [m.off_block_mass for m in measures],
        "anisotropy": [m.block_anisotropy.max().item() for m in measures],
        "mixing": [m.mixing_summary for m in measures],
        "nonneg": [m.nonneg_overall for m in measures],
        "negative": [m.relative_negative for m in measures],
        "bias_ratio": [_median_ratio(m.bias_ratio_predicted) for m in measures],
    }

    def mean_sem(values: list[float]) -> tuple[float, float]:
        mean, sem = member_mean_sem(torch.tensor(values, dtype=torch.float64))
        return mean.item(), sem.item()

    q = measures[0].predicted_weights
    return {key: mean_sem(v) for key, v in per_member.items()} | {
        "q_pred": ((q[-1] / q[0]).item(), 0.0)
    }
