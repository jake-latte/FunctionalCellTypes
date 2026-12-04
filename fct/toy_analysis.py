"""The toy model's predicted quantities (latex/article/appendix/toy.tex, "Introducing
Symmetry") measured on a trained one-hidden-layer net of task 'toy'.

Pure functions on torch tensors (no file I/O, no `Config`), except the two readers at the end
(`toy_encoders`, `load_toy_run`). Conventions, with the toy task's data (`fct.tasks.toy`):

  encoder        W (N, K) with h = W z + b: the effective first layer U / sqrt(D_in) of the
                 net (`toy_encoders`), so that h is exactly the pre-activation the net computes.
  sector basis   z = S z~ with S (K, K) orthogonal, its columns grouped by sector (d_1, ..,
                 d_M). Then h = W S z~ + b, so the sector-basis loadings are U~ = W S, and
                 u~_{a,i} (length d_a) is row i of U~'s column block a. (toy.tex writes
                 U = S^T U~ and U~_a = P_a U, which do not type-check for an (N, K) U; U~ = U S
                 is what its h = U z requires.)
  Q~             S^T W^T W S = U~^T U~, the gram matrix Q = W^T W in the sector basis.

The measures, each a per-network estimator:

  off-block mass   ||Q~_off||_F / ||Q~||_F, Q~_off = Q~ with its diagonal (d_a x d_a) blocks
                   zeroed. Basis-independent within sectors. Predicted 0.
  mixing           per neuron, with n_{a,i} = ||u~_{a,i}||:
                       m_i = sum_{a != b} n_a n_b / ((M - 1) sum_a n_a^2)
                           = ((sum_a n_a)^2 - sum_a n_a^2) / ((M - 1) sum_a n_a^2),
                   in [0, 1] by Cauchy-Schwarz: 0 iff the neuron loads one sector, 1 iff it
                   loads all M equally. toy.tex's energy weights the pairs by a_a a_b; the
                   measure leaves them out, so it reads the geometry alone. Summary: the
                   energy-weighted mean sum_i num_i / sum_i den_i, which a silent neuron does
                   not move. Predicted 0.
  sector weights   q^_a = tr(Q~_aa) / d_a = ||U~_a||_F^2 / d_a. toy.tex's optimum
                       Q* = (sum_b d_b sqrt(lambda_b + a_b^2) / v) sum_a q_a P_a,
                       q_a = 1 / sqrt(lambda_a + a_a^2)
                   has Q~*_aa = const * q_a I_{d_a}, so q^_a = const * q_a, with lambda_a and
                   a_a read from the data (`sector_data_stats`). The constant (it holds v, the
                   readout norm) is fitted by least squares (`weight_ratios`); the ratios
                   q^_a / (scale q_a) are predicted 1. The block anisotropy
                   ||Q~_aa - q^_a I|| / ||Q~_aa|| is predicted 0 too.
  rates            the fraction of samples with phi(h_i) >= 0, per neuron and over all.
                   toy.tex's bias b_i* = s_S(-u_i) = sum_a a_a ||u~_{a,i}|| makes it 1.
  seeds            Q~_aa is predicted isotropic, so its principal frame is not what breaks
                   the symmetry. Two measures compare members (seeds) of one dataset (one S):
                   the largest principal angle between the top-r eigenvector subspaces of
                   Q~_aa (meaningful when the frame gap (mu_r - mu_{r+1}) / mu_1 is clearly
                   above 0), and the loading similarity, which needs no anisotropy. With
                   unit directions e_i = u~_{a,i} / n_{a,i} and weights w_i = n_{a,i}^2, and
                   the kernel k(e, e') = exp(kappa (e . e' - 1)) on the sphere,
                       sim(A, B) = K_AB / sqrt(K_AA K_BB),  K_AB = sum_ij w_i w_j k(e_i, e_j),
                   the cosine of the two weighted direction distributions in the kernel's
                   feature space: 1 when the seeds load the same directions with the same
                   weights (whatever the order of neurons), lower the more they differ at the
                   angular scale ~ 1 / sqrt(kappa). (A best-match cosine would saturate near 1
                   as soon as N neurons cover the sphere densely, whatever their arrangement.)
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from fct.activations import get_phi
from fct.config import Config, load_config, resolve_device, resolve_dtype
from fct.data import Dataset, get_dataset
from fct.model import effective_weights
from fct.spectrum import member_mean_sem
from fct.train import load_trained

# A neuron (or a neuron's block) whose squared loading is below ACTIVE_TOL times the largest
# is treated as silent: its direction, and so its mixing, is undefined.
ACTIVE_TOL = 1e-6

# The concentration of the loading-similarity kernel: two clusters of directions an angle
# Delta apart overlap by exp(-kappa Delta^2 / 2), so kappa = 10 resolves about 25 degrees.
KAPPA = 10.0

# The scalar and per-sector fields of `ToyMeasures` that `summarise_members` averages.
SUMMARY_FIELDS = (
    "off_block_mass",
    "mixing_summary",
    "weight_scale",
    "weight_ratios",
    "block_anisotropy",
    "nonneg_overall",
)


@dataclass(frozen=True)
class Sectors:
    """The sector basis of a toy dataset: S (K, K) orthogonal with z = S z~, and the sector
    dimensions, S's columns being grouped by sector in this order."""

    S: Tensor
    dims: tuple[int, ...]

    def __post_init__(self):
        if self.S.ndim != 2 or self.S.shape[0] != self.S.shape[1]:
            raise ValueError(f"S must be a square matrix, got shape {tuple(self.S.shape)}")
        if any(d < 1 for d in self.dims):
            raise ValueError(f"sector dimensions must be positive, got {self.dims}")
        if sum(self.dims) != self.K:
            raise ValueError(
                f"the sector dimensions {self.dims} sum to {sum(self.dims)}, not K = {self.K}"
            )
        # Round-off of an orthonormalised float32 S stays far below this.
        tol = 1e3 * torch.finfo(self.S.dtype).eps * self.K
        eye = torch.eye(self.K, dtype=self.S.dtype, device=self.S.device)
        if (self.S.T @ self.S - eye).abs().max() > tol:
            raise ValueError("S must be orthogonal (S^T S = I)")

    @property
    def K(self) -> int:
        return self.S.shape[0]

    @property
    def M(self) -> int:
        return len(self.dims)


# ------------------------------------------------------------------------------ sector basis
def _check_encoder(W: Tensor, sectors: Sectors) -> None:
    if W.ndim != 2 or W.shape[1] != sectors.K:
        raise ValueError(f"the encoder must have shape (N, K = {sectors.K}), got {tuple(W.shape)}")


def sector_loadings(W: Tensor, sectors: Sectors) -> list[Tensor]:
    """U~_a (N, d_a) for each sector a: the column blocks of U~ = W S."""
    _check_encoder(W, sectors)
    return list((W @ sectors.S).split(sectors.dims, dim=1))


def sector_gram(W: Tensor, sectors: Sectors) -> Tensor:
    """Q~ = S^T W^T W S (K, K), the gram matrix in the sector basis."""
    u = torch.cat(sector_loadings(W, sectors), dim=1)
    return u.T @ u


def _block_mask(dims: Sequence[int], device: torch.device) -> Tensor:
    """(K, K) bool, True inside the diagonal blocks."""
    labels = torch.repeat_interleave(
        torch.arange(len(dims), device=device), torch.tensor(dims, device=device)
    )
    return labels[:, None] == labels[None, :]


def off_block_mass(W: Tensor, sectors: Sectors) -> float:
    """||Q~_off||_F / ||Q~||_F; 0 for a single sector. ValueError for a zero encoder."""
    gram = sector_gram(W, sectors)
    total = torch.linalg.norm(gram)
    if total == 0:
        raise ValueError("the encoder is zero: its off-block mass is undefined")
    off = gram.masked_fill(_block_mask(sectors.dims, gram.device), 0.0)
    return (torch.linalg.norm(off) / total).item()


def loading_norms(W: Tensor, sectors: Sectors) -> Tensor:
    """n (N, M): n[i, a] = ||u~_{a,i}||, neuron i's loading on sector a."""
    return torch.stack([block.norm(dim=1) for block in sector_loadings(W, sectors)], dim=1)


def _mixing_parts(norms: Tensor) -> tuple[Tensor, Tensor]:
    """Per neuron, the cross-sector sum (sum n)^2 - sum n^2 and its maximum (M - 1) sum n^2."""
    if norms.ndim != 2:
        raise ValueError(f"norms must have shape (N, M), got {tuple(norms.shape)}")
    square = norms.square().sum(dim=1)
    return norms.sum(dim=1).square() - square, (norms.shape[1] - 1) * square


def cross_sector_mixing(norms: Tensor, active_tol: float = ACTIVE_TOL) -> Tensor:
    """m_i (N,) in [0, 1] (module docstring); NaN for a silent neuron (its squared loading
    below active_tol times the largest), whose direction is undefined. With one sector there
    is no pair to mix, and every active neuron has m_i = 0."""
    cross, most = _mixing_parts(norms)
    energy = norms.square().sum(dim=1)
    active = energy > active_tol * energy.max()
    if norms.shape[1] == 1:
        mixing = torch.zeros_like(energy)
    else:
        mixing = cross / most.where(active, torch.ones_like(most))
    return mixing.where(active, torch.full_like(mixing, math.nan))


def mixing_summary(norms: Tensor) -> float:
    """The energy-weighted mean mixing sum_i cross_i / sum_i (M - 1) sum_a n_{a,i}^2; 0 for
    one sector. ValueError when every neuron is silent."""
    cross, most = _mixing_parts(norms)
    if norms.square().sum() == 0:
        raise ValueError("every neuron is silent: the mixing is undefined")
    if norms.shape[1] == 1:
        return 0.0
    return (cross.sum() / most.sum()).item()


# ------------------------------------------------------------------------------ sector weights
def sector_weights(W: Tensor, sectors: Sectors) -> Tensor:
    """q^ (M,): q^_a = tr(Q~_aa) / d_a = ||U~_a||_F^2 / d_a."""
    return torch.stack([b.square().sum() / b.shape[1] for b in sector_loadings(W, sectors)])


def sector_block_anisotropy(W: Tensor, sectors: Sectors) -> Tensor:
    """(M,): ||Q~_aa - q^_a I||_F / ||Q~_aa||_F, 0 when the block is isotropic (always for
    d_a = 1); NaN for a sector no neuron loads, whose q^_a = 0 already reports it."""

    def anisotropy(block: Tensor) -> Tensor:
        gram = block.T @ block
        iso = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        return torch.linalg.norm(gram - gram.trace() / gram.shape[0] * iso) / torch.linalg.norm(
            gram
        )

    return torch.stack([anisotropy(b) for b in sector_loadings(W, sectors)])


def _sector_latents(x: Tensor, sectors: Sectors) -> list[Tensor]:
    if x.ndim != 2 or x.shape[1] != sectors.K:
        raise ValueError(f"x must have shape (P, K = {sectors.K}), got {tuple(x.shape)}")
    return list((x @ sectors.S).split(sectors.dims, dim=1))


def sector_data_stats(x: Tensor, sectors: Sectors) -> tuple[Tensor, Tensor]:
    """The empirical (lambda_a, a_a) (M,) each of the data x (P, K): the per-coordinate
    variance mean_p ||z~_a||^2 / d_a (the latents are zero-mean by construction, so the mean
    is not subtracted) and the support radius max_p ||z~_a||."""
    blocks = _sector_latents(x, sectors)
    lambdas = torch.stack([b.square().sum(dim=1).mean() / b.shape[1] for b in blocks])
    radii = torch.stack([b.norm(dim=1).max() for b in blocks])
    return lambdas, radii


def predicted_sector_weights(lambdas: Tensor, radii: Tensor) -> Tensor:
    """toy.tex's q_a = 1 / sqrt(lambda_a + a_a^2) (M,), up to Q*'s overall constant."""
    if lambdas.shape != radii.shape or lambdas.ndim != 1:
        raise ValueError(
            f"lambdas and radii must be (M,) each, got {tuple(lambdas.shape)} and "
            f"{tuple(radii.shape)}"
        )
    return 1.0 / (lambdas + radii.square()).sqrt()


def weight_ratios(q_hat: Tensor, q_pred: Tensor) -> tuple[float, Tensor]:
    """(scale, ratios): the least-squares scale = q^ . q / q . q of q^ ~ scale * q, and the
    ratios q^_a / (scale q_a) (M,), each 1 if the weights follow the prediction."""
    if q_hat.shape != q_pred.shape or q_hat.ndim != 1:
        raise ValueError(
            f"q_hat and q_pred must be (M,) each, got {tuple(q_hat.shape)} and "
            f"{tuple(q_pred.shape)}"
        )
    scale = (q_hat @ q_pred) / (q_pred @ q_pred)
    if scale <= 0:
        raise ValueError(f"the fitted scale is {scale.item()}: no sector is loaded")
    return scale.item(), q_hat / (scale * q_pred)


# ------------------------------------------------------------------------------------ rates
def hidden_rates(W: Tensor, b: Tensor | None, x: Tensor, phi: Callable[[Tensor], Tensor]) -> Tensor:
    """phi(h) (P, N), h = x W^T + b."""
    if W.ndim != 2:
        raise ValueError(f"the encoder must have shape (N, K), got {tuple(W.shape)}")
    if x.ndim != 2 or x.shape[1] != W.shape[1]:
        raise ValueError(f"x must have shape (P, K = {W.shape[1]}), got {tuple(x.shape)}")
    h = x @ W.T
    if b is not None:
        if b.shape != (W.shape[0],):
            raise ValueError(f"the bias must have shape (N = {W.shape[0]},), got {tuple(b.shape)}")
        h = h + b
    return phi(h)


def nonneg_fraction(rates: Tensor) -> tuple[Tensor, float]:
    """(per neuron (N,), overall): the fraction of samples with phi(h) >= 0."""
    if rates.ndim != 2:
        raise ValueError(f"rates must have shape (P, N), got {tuple(rates.shape)}")
    per = (rates >= 0).to(rates.dtype).mean(dim=0)
    return per, per.mean().item()


def predicted_bias(norms: Tensor, radii: Tensor) -> Tensor:
    """toy.tex's b_i* = s_S(-u_i) = sum_a a_a ||u~_{a,i}|| (N,): the smallest bias that keeps
    neuron i non-negative on the support prod_a B_{d_a}(a_a)."""
    if norms.ndim != 2 or radii.shape != (norms.shape[1],):
        raise ValueError(
            f"norms (N, M) and radii (M,) do not fit: {tuple(norms.shape)}, {tuple(radii.shape)}"
        )
    return norms @ radii


# --------------------------------------------------------------------------- one network
@dataclass(frozen=True)
class ToyMeasures:
    """Every measure of one network (module docstring); (N,) per neuron, (M,) per sector."""

    off_block_mass: float
    mixing: Tensor
    mixing_summary: float
    sector_weights: Tensor
    block_anisotropy: Tensor
    lambdas: Tensor
    radii: Tensor
    predicted_weights: Tensor
    weight_scale: float
    weight_ratios: Tensor
    nonneg_per_neuron: Tensor
    nonneg_overall: float
    predicted_bias: Tensor


def toy_measures(
    W: Tensor,
    b: Tensor | None,
    x: Tensor,
    sectors: Sectors,
    phi: Callable[[Tensor], Tensor],
    active_tol: float = ACTIVE_TOL,
) -> ToyMeasures:
    """The measures of one network (encoder W (N, K), hidden bias b (N,) or None) on the data
    x (P, K), with lambda_a and a_a read from x."""
    norms = loading_norms(W, sectors)
    lambdas, radii = sector_data_stats(x, sectors)
    q_hat = sector_weights(W, sectors)
    q_pred = predicted_sector_weights(lambdas, radii)
    scale, ratios = weight_ratios(q_hat, q_pred)
    per, overall = nonneg_fraction(hidden_rates(W, b, x, phi))
    return ToyMeasures(
        off_block_mass=off_block_mass(W, sectors),
        mixing=cross_sector_mixing(norms, active_tol),
        mixing_summary=mixing_summary(norms),
        sector_weights=q_hat,
        block_anisotropy=sector_block_anisotropy(W, sectors),
        lambdas=lambdas,
        radii=radii,
        predicted_weights=q_pred,
        weight_scale=scale,
        weight_ratios=ratios,
        nonneg_per_neuron=per,
        nonneg_overall=overall,
        predicted_bias=predicted_bias(norms, radii),
    )


@dataclass(frozen=True)
class MemberSummary:
    """Mean and standard error across B independent members of each `SUMMARY_FIELDS` entry,
    a 0-d tensor for a scalar, (M,) for a per-sector field."""

    B: int
    mean: dict[str, Tensor]
    sem: dict[str, Tensor]


def summarise_members(members: Sequence[ToyMeasures]) -> MemberSummary:
    """Mean and SE (std ddof 1 / sqrt B, `fct.spectrum.member_mean_sem`) over members; needs
    B >= 2. A NaN in one member (an unloaded sector's anisotropy) makes that entry NaN."""

    def stacked(name: str) -> Tensor:
        return torch.stack(
            [torch.as_tensor(getattr(m, name), dtype=torch.float64) for m in members]
        )

    pairs = {name: member_mean_sem(stacked(name)) for name in SUMMARY_FIELDS}
    return MemberSummary(
        B=len(members),
        mean={name: mean for name, (mean, _) in pairs.items()},
        sem={name: sem for name, (_, sem) in pairs.items()},
    )


# ------------------------------------------------------------------------- across seeds
def sector_frame(W: Tensor, sectors: Sectors, sector: int) -> tuple[Tensor, Tensor]:
    """(mu (d,), vectors (d, d)): the eigenvalues of Q~_aa in descending order and the
    eigenvectors as columns, in the sector's own basis."""
    block = sector_loadings(W, sectors)[sector]
    mu, vectors = torch.linalg.eigh(block.T @ block)
    return mu.flip(0), vectors.flip(1)


def _largest_principal_angle(a: Tensor, b: Tensor) -> Tensor:
    """The largest principal angle between the column spans of orthonormal a, b (d, r):
    atan2(||(I - a a^T) b||_2, sigma_min(a^T b)), accurate near 0 and near pi / 2 alike."""
    sin = torch.linalg.matrix_norm(b - a @ (a.T @ b), ord=2)
    cos = torch.linalg.svdvals(a.T @ b).min()
    return torch.atan2(sin, cos)


def frame_angles(W_a: Tensor, W_b: Tensor, sectors: Sectors, r: int = 1) -> Tensor:
    """(M,): per sector, the largest principal angle (in [0, pi / 2]) between the top-r
    eigenvector subspaces of Q~_aa of two networks; 0 for a sector with d_a <= r, whose
    subspace is the whole sector. For d_a = 2, r = 1 it is the rotation angle between the two
    frames, folded mod pi into [0, pi / 2]."""

    def angle(sector: int, d: int) -> Tensor:
        if d <= r:
            return torch.zeros((), dtype=W_a.dtype, device=W_a.device)
        top_a = sector_frame(W_a, sectors, sector)[1][:, :r]
        top_b = sector_frame(W_b, sectors, sector)[1][:, :r]
        return _largest_principal_angle(top_a, top_b)

    return torch.stack([angle(a, d) for a, d in enumerate(sectors.dims)])


def frame_gaps(W: Tensor, sectors: Sectors, r: int = 1) -> Tensor:
    """(M,): (mu_r - mu_{r+1}) / mu_1 of each Q~_aa, how well its top-r subspace is defined;
    NaN when d_a <= r (no gap to measure)."""

    def gap(sector: int, d: int) -> Tensor:
        mu = sector_frame(W, sectors, sector)[0]
        if d <= r:
            return torch.full((), math.nan, dtype=mu.dtype, device=mu.device)
        return (mu[r - 1] - mu[r]) / mu[0]

    return torch.stack([gap(a, d) for a, d in enumerate(sectors.dims)])


def _active_directions(block: Tensor, active_tol: float) -> tuple[Tensor, Tensor]:
    """(unit directions (n, d), weights n_i^2 (n,)) of the active rows of a sector block."""
    weights = block.square().sum(dim=1)
    active = weights > active_tol * weights.max()
    return torch.nn.functional.normalize(block[active], dim=1), weights[active]


def _kernel_mean(a: tuple[Tensor, Tensor], b: tuple[Tensor, Tensor], kappa: float) -> Tensor:
    """K_AB = sum_ij w_i w_j exp(kappa (e_i . e_j - 1))."""
    (ea, wa), (eb, wb) = a, b
    return wa @ torch.exp(kappa * (ea @ eb.T - 1)) @ wb


def loading_similarity(
    W_a: Tensor,
    W_b: Tensor,
    sectors: Sectors,
    kappa: float = KAPPA,
    active_tol: float = ACTIVE_TOL,
) -> Tensor:
    """(M,): per sector, the kernel similarity sim(A, B) in (0, 1] of two networks' weighted
    loading directions (module docstring); NaN for a sector one of them does not load."""
    if not kappa > 0:
        raise ValueError(f"kappa must be positive, got {kappa}")

    def similarity(a: Tensor, b: Tensor) -> Tensor:
        if a.square().sum() == 0 or b.square().sum() == 0:
            return torch.full((), math.nan, dtype=a.dtype, device=a.device)
        da, db = _active_directions(a, active_tol), _active_directions(b, active_tol)
        cross = _kernel_mean(da, db, kappa)
        return cross / (_kernel_mean(da, da, kappa) * _kernel_mean(db, db, kappa)).sqrt()

    blocks_a, blocks_b = sector_loadings(W_a, sectors), sector_loadings(W_b, sectors)
    return torch.stack([similarity(a, b) for a, b in zip(blocks_a, blocks_b, strict=True)])


@dataclass(frozen=True)
class SeedComparison:
    """Pairwise over B members: angles and similarities (B, B, M) (`frame_angles`,
    `loading_similarity`), and each member's frame gaps (B, M)."""

    angles: Tensor
    similarities: Tensor
    frame_gaps: Tensor


def seed_comparison(
    Ws: Tensor, sectors: Sectors, r: int = 1, kappa: float = KAPPA
) -> SeedComparison:
    """Compare the members' encoders Ws (B, N, K), which must share one dataset (one S): the
    sector basis within a degenerate sector is only defined relative to S."""
    if Ws.ndim != 3 or Ws.shape[0] < 2:
        raise ValueError(f"need encoders of at least 2 members (B, N, K), got {tuple(Ws.shape)}")
    members = range(Ws.shape[0])

    def pairwise(measure: Callable[[Tensor, Tensor], Tensor]) -> Tensor:
        return torch.stack([torch.stack([measure(Ws[i], Ws[j]) for j in members]) for i in members])

    return SeedComparison(
        angles=pairwise(lambda a, b: frame_angles(a, b, sectors, r)),
        similarities=pairwise(lambda a, b: loading_similarity(a, b, sectors, kappa)),
        frame_gaps=torch.stack([frame_gaps(Ws[i], sectors, r) for i in members]),
    )


# -------------------------------------------------------------------------------- readers
def toy_sectors(dataset: Dataset) -> Sectors:
    """The sector basis of a dataset of task 'toy' (its extras S and sector_dims).
    ValueError for any other dataset."""
    extras = dataset.extras or {}
    if "S" not in extras or "sector_dims" not in extras:
        raise ValueError("the dataset is not of task 'toy' (its extras hold no S and sector_dims)")
    return Sectors(S=extras["S"], dims=tuple(int(d) for d in extras["sector_dims"].tolist()))


def toy_encoders(net) -> tuple[Tensor, Tensor | None]:
    """(W (B, N, K), b (B, N) or None) of a trained one-hidden-layer `MLP` (B = 1) or
    `EnsembleMLP`: W = U / sqrt(D_in), the effective first layer, so h = W z + b is the
    net's pre-activation. Detached. ValueError for L != 1."""
    if net.L != 1:
        raise ValueError(f"the toy analysis needs a one-hidden-layer net (L = 1), got L = {net.L}")
    U = effective_weights(net)["U"].detach() / math.sqrt(net.D_in)
    b = None if net.b is None else net.b.detach()[..., 0, :]
    if U.ndim == 2:
        return U.unsqueeze(0), None if b is None else b.unsqueeze(0)
    return U, b


@dataclass(frozen=True)
class ToyRun:
    """A trained toy run read for the analysis: the members' encoders and biases
    (`toy_encoders`), the training data, its sectors, phi and the config."""

    W: Tensor
    b: Tensor | None
    dataset: Dataset
    sectors: Sectors
    phi: Callable[[Tensor], Tensor]
    cfg: Config


def load_toy_run(cache_dir: Path | str) -> ToyRun:
    """Read the trained run in CACHE_DIR (config.json, data/dataset.pt, train/final.pt).
    ValueError, before reading any weights, for a run that is not of task 'toy' or not
    L = 1."""
    cache_dir = Path(cache_dir)
    cfg = load_config(cache_dir / "config.json")
    if cfg.data.task != "toy":
        raise ValueError(f"the run in {cache_dir} is of task {cfg.data.task!r}, not 'toy'")
    if cfg.net.L != 1:
        raise ValueError(
            f"the toy analysis needs a one-hidden-layer net (L = 1), got L = {cfg.net.L}"
        )
    dataset = get_dataset(cache_dir, cfg)
    net, _ = load_trained(cache_dir, cfg, resolve_device(cfg), resolve_dtype(cfg.dtype))
    W, b = toy_encoders(net)
    return ToyRun(W, b, dataset, toy_sectors(dataset), get_phi(cfg.net.phi), cfg)
