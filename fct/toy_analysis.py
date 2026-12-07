"""The toy model's predicted quantities (latex/article/appendix/toy.tex, "Introducing
Symmetry") measured on a trained one-hidden-layer net of task 'toy'.

Pure functions on torch tensors (no file I/O), except the two readers at the end
(`toy_encoders`, `load_toy_run`); `prior_shift` reads numbers from a `Config`.
Conventions, with the toy task's data (`fct.tasks.toy`):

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
                   has Q~*_aa = const * q_a I_{d_a}, so q^_a = const * q_a, with lambda_a read
                   from the data (`sector_data_stats`) and a_a the effective support
                   (`effective_support`): on finite data a neuron's directional support is
                   below the radius max_p ||z~_a||, which is kept as a reported alternative.
                   The constant (it holds v, the readout norm) is fitted by least squares
                   (`weight_ratios`); the ratios q^_a / (scale q_a) are predicted 1. The weight
                   prior shifts C to C + shift I (`prior_shift`), optional. The block
                   anisotropy ||Q~_aa - q^_a I|| / ||Q~_aa|| is predicted 0 too.
  rates            the fraction of samples with phi(h_i) >= 0, per neuron, and overall over
                   the active (not silent) neurons, with the lowest rate and the mean negative
                   part. toy.tex's bias b_i* = s_S(-u_i) = sum_a a_a ||u~_{a,i}|| (radius a_a)
                   makes it 1, and so does the data's own b_i^emp = max_p (-W z_p)_i; the
                   trained b is reported against both.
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

import numpy as np
import torch
from torch import Tensor

from fct.activations import get_phi
from fct.config import Config, load_config, resolve_device, resolve_dtype
from fct.data import Dataset, get_dataset
from fct.model import Net, effective_weights
from fct.spectrum import member_mean_sem
from fct.train import load_trained

# A neuron (or a neuron's block) whose squared loading is below ACTIVE_TOL times the largest
# is treated as silent: its direction, and so its mixing, is undefined.
ACTIVE_TOL = 1e-6

# The concentration of the loading-similarity kernel: two clusters of directions an angle
# Delta apart overlap by exp(-kappa Delta^2 / 2), so kappa = 10 resolves about 25 degrees.
KAPPA = 10.0

# Directions over which `effective_support` averages the data's directional support.
SUPPORT_DIRECTIONS = 1024

# The scalar and per-sector fields of `ToyMeasures` that `summarise_members` averages.
SUMMARY_FIELDS = (
    "off_block_mass",
    "mixing_summary",
    "weight_scale",
    "weight_ratios",
    "weight_ratios_max",
    "weight_ratios_sample",
    "block_anisotropy",
    "nonneg_overall",
    "mean_negative",
    "n_silent",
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
    d_a = 1) and at most sqrt(1 - 1/d_a), reached by a rank-one block; NaN for a sector no
    neuron loads, whose q^_a = 0 already reports it."""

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


def _unit_directions(d: int, n: int, seed: int, like: Tensor) -> Tensor:
    """(n, d) directions uniform on the sphere, from numpy's PCG64 seeded with `seed`. Not from
    torch: a torch generator seeded like the data (`fct.tasks.toy` draws the ball's Gaussian
    directions from torch with data.seed) would replay the samples' own directions, and every
    replayed direction would find a sample at the full radius."""
    gaussian = np.random.default_rng(seed).standard_normal((n, d))
    directions = torch.as_tensor(gaussian, dtype=like.dtype, device=like.device)
    return torch.nn.functional.normalize(directions, dim=1)


def effective_support(
    x: Tensor, sectors: Sectors, n_directions: int = SUPPORT_DIRECTIONS, seed: int = 0
) -> Tensor:
    """(M,): a_a^eff = sqrt(mean_e s_a(e)^2), with s_a(e) = max_p e . z~_{a,p} the data's
    directional support in sector a, over a fixed set of n_directions random unit e.

    toy.tex's a_a enters through each neuron's support s(-u), which on P samples is below the
    radius max_p ||z~_a||, more so as d_a grows (P = 1000 in the unit ball: 0.987, 0.968, 0.889
    at d = 2, 3, 6). The energy charges a neuron with direction e the term s_a(e)^2 n^2, so its
    average over directions is the mean square, and a_a^eff is its root. The directions are
    fixed and random rather than the neurons' own, so the prediction is a property of the
    data alone, the same for every network compared with it."""
    if n_directions < 1:
        raise ValueError(f"n_directions must be >= 1, got {n_directions}")

    def support(block: Tensor) -> Tensor:
        e = _unit_directions(block.shape[1], n_directions, seed, block)
        return (block @ e.T).max(dim=0).values.square().mean().sqrt()

    return torch.stack([support(b) for b in _sector_latents(x, sectors)])


def network_support(W: Tensor, x: Tensor, sectors: Sectors) -> Tensor:
    """(M,): the support a network's own loading directions see,
    sqrt(sum_i n_{a,i}^2 s_a(-e_{a,i})^2 / sum_i n_{a,i}^2), with e_{a,i} = u~_{a,i} / n_{a,i}
    and s_a the data's directional support, over the neurons that load sector a (above
    ACTIVE_TOL of the sector's largest); NaN for a sector no neuron loads.

    On one finite sample s_a varies with the direction, so a network can lower its energy by
    pointing its neurons where s_a(-e) is small. This is the support the network sees; the
    data-only `effective_support` averages over all directions and stays the prediction's."""
    latents = _sector_latents(x, sectors)

    def support(block: Tensor, z: Tensor) -> Tensor:
        if not _loads(block, W):
            return torch.full((), math.nan, dtype=block.dtype, device=block.device)
        e, weights = _active_directions(block, ACTIVE_TOL)
        s = (-(z @ e.T)).max(dim=0).values
        return ((weights * s.square()).sum() / weights.sum()).sqrt()

    blocks = sector_loadings(W, sectors)
    return torch.stack([support(b, z) for b, z in zip(blocks, latents, strict=True)])


def predicted_sector_weights(lambdas: Tensor, radii: Tensor, shift: float = 0.0) -> Tensor:
    """toy.tex's q_a = 1 / sqrt(lambda_a + a_a^2) (M,), up to Q*'s overall constant; with
    `shift` (`prior_shift`), 1 / sqrt(lambda_a + a_a^2 + shift), the optimum for
    C + shift I."""
    if lambdas.shape != radii.shape or lambdas.ndim != 1:
        raise ValueError(
            f"lambdas and radii must be (M,) each, got {tuple(lambdas.shape)} and "
            f"{tuple(radii.shape)}"
        )
    if shift < 0:
        raise ValueError(f"the shift must be non-negative, got {shift}")
    return 1.0 / (lambdas + radii.square() + shift).sqrt()


def prior_shift(cfg: Config) -> float:
    """The isotropic shift weight_lambda D_in / (rate_lambda P) that the weight prior adds to
    toy.tex's C, in the units of the rate penalty.

    `fct.train.compute_loss` has prior (weight_lambda / 2 beta) ||U||^2 and rate
    (rate_lambda / 2 beta) sum_p ||phi(h_p)||^2. With U = sqrt(D_in) W and, for phi = id, the
    rate sum_p ||h_p||^2 = P (tr(W Sigma W^T) + ||b||^2), the two together are
    (rate_lambda P / 2 beta) (energy + shift tr Q): C becomes C + shift I. beta cancels. Exact
    for phi = id only; the prior on V is the readout constraint and is not part of it.
    An online run (`train.batch_size`) averages the rate over the samples instead of summing
    it (`fct.train.LossCoefficients.per_sample`), so P is 1 there: shift = weight_lambda D_in /
    rate_lambda, with the energy an expectation under the task's law.
    ValueError for rate_lambda = 0 (no rate term to compare with)."""
    tc = cfg.train
    if tc.rate_lambda <= 0:
        raise ValueError("train.rate_lambda is 0: the prior has no rate penalty to shift")
    samples = 1 if tc.online else cfg.data.P
    return tc.weight_lambda * cfg.data.D_in / (tc.rate_lambda * samples)


def population_law(cfg: Config, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """(lambda_a, a_a) (M,) each of the toy task's law, from the config: the sector radii
    a_a = toy_sector_radii[a] and the per-coordinate variance of the uniform d_a-ball,
    lambda_a = a_a^2 / (d_a + 2) (E|z|^2 = a^2 d / (d + 2), as `fct.tasks.toy` records it).
    The prediction of an online run, which trains on the law itself rather than on one
    sample, so its support is the radius. ValueError for another task."""
    if cfg.data.task != "toy":
        raise ValueError(f"the population law is the toy task's; the task is {cfg.data.task!r}")
    dims = torch.tensor(cfg.data.toy_sector_dims, dtype=dtype, device=device)
    radii = torch.tensor(cfg.data.toy_sector_radii, dtype=dtype, device=device)
    return radii.square() / (dims + 2), radii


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
def active_neurons(W: Tensor, active_tol: float = ACTIVE_TOL) -> Tensor:
    """(N,) bool: neurons whose squared loading ||w_i||^2 is above active_tol times the
    largest. A silent neuron's rate is its constant bias, whose sign carries no information."""
    if W.ndim != 2:
        raise ValueError(f"the encoder must have shape (N, K), got {tuple(W.shape)}")
    energy = W.square().sum(dim=1)
    return energy > active_tol * energy.max()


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


def _check_rates(rates: Tensor, active: Tensor | None) -> Tensor:
    """The active mask (all True when None), checked against rates (P, N)."""
    if rates.ndim != 2:
        raise ValueError(f"rates must have shape (P, N), got {tuple(rates.shape)}")
    if active is None:
        return torch.ones(rates.shape[1], dtype=torch.bool, device=rates.device)
    if active.shape != (rates.shape[1],) or active.dtype != torch.bool:
        raise ValueError(f"active must be a bool (N = {rates.shape[1]},) mask")
    if not active.any():
        raise ValueError("no neuron is active: the rate measures are undefined")
    return active


def nonneg_fraction(rates: Tensor, active: Tensor | None = None) -> tuple[Tensor, float]:
    """(per neuron (N,), overall): the fraction of samples with phi(h) >= 0, per neuron for
    every neuron, overall the mean over the `active` neurons (all when None)."""
    active = _check_rates(rates, active)
    per = (rates >= 0).to(rates.dtype).mean(dim=0)
    return per, per[active].mean().item()


def negativity(rates: Tensor, active: Tensor | None = None) -> tuple[float, float, float]:
    """(lowest rate, mean negative part, relative) over samples and the `active` neurons: the
    minimum of phi(h), the mean of max(-phi(h), 0), and that mean over the mean |phi(h)|."""
    active = _check_rates(rates, active)
    kept = rates[:, active]
    mean_negative = (-kept).clamp(min=0.0).mean()
    return kept.min().item(), mean_negative.item(), (mean_negative / kept.abs().mean()).item()


def predicted_bias(norms: Tensor, radii: Tensor) -> Tensor:
    """toy.tex's b_i* = s_S(-u_i) = sum_a a_a ||u~_{a,i}|| (N,): the smallest bias that keeps
    neuron i non-negative on the support prod_a B_{d_a}(a_a)."""
    if norms.ndim != 2 or radii.shape != (norms.shape[1],):
        raise ValueError(
            f"norms (N, M) and radii (M,) do not fit: {tuple(norms.shape)}, {tuple(radii.shape)}"
        )
    return norms @ radii


def required_bias(W: Tensor, x: Tensor) -> Tensor:
    """b_i^emp = max_p (-x W^T)_{p,i} (N,): the smallest bias that keeps neuron i's
    pre-activation non-negative on the data themselves."""
    return -hidden_rates(W, None, x, lambda h: h).min(dim=0).values


def _bias_ratio(b: Tensor, reference: Tensor, active: Tensor) -> Tensor:
    """b_i / reference_i for active neurons, NaN for silent ones."""
    ratio = b / reference.where(active, torch.ones_like(reference))
    return ratio.where(active, torch.full_like(ratio, math.nan))


# --------------------------------------------------------------------------- one network
@dataclass(frozen=True)
class ToyMeasures:
    """Every measure of one network (module docstring); (N,) per neuron, (M,) per sector.

    The prediction (`prediction` "sample") is q_a from the data's lambda_a and effective support
    (`effective_support`), shifted by `shift`; the `_max` fields are the same with the sample's
    support radius. Given the task's law (`prediction` "law", `law_lambdas` and `law_radii`,
    `population_law`; None otherwise), the prediction, the predicted bias and the shift fraction
    use the law's lambda_a and radius a_a instead, and the sample's prediction stays reported as
    `predicted_weights_sample` and `weight_ratios_sample` (which equal the prediction without a
    law). `lambdas`, `radii` and `radii_eff` are always the data's. `radii_eff_net` is
    the support the network's own directions see (`network_support`), reported only.
    `shift_fraction` is shift / min_a (lambda_a + a_a^eff^2), the size of the prior's
    correction. The bias ratios are b_i / b_i* and b_i / b_i^emp (None without a bias; NaN
    for silent neurons)."""

    off_block_mass: float
    mixing: Tensor
    mixing_summary: float
    sector_weights: Tensor
    block_anisotropy: Tensor
    lambdas: Tensor
    radii: Tensor
    radii_eff: Tensor
    radii_eff_net: Tensor
    shift: float
    shift_fraction: float
    predicted_weights: Tensor
    weight_scale: float
    weight_ratios: Tensor
    predicted_weights_max: Tensor
    weight_ratios_max: Tensor
    prediction: str
    law_lambdas: Tensor | None
    law_radii: Tensor | None
    predicted_weights_sample: Tensor
    weight_ratios_sample: Tensor
    n_silent: int
    nonneg_per_neuron: Tensor
    nonneg_overall: float
    min_rate: float
    mean_negative: float
    relative_negative: float
    predicted_bias: Tensor
    required_bias: Tensor
    bias_ratio_predicted: Tensor | None
    bias_ratio_required: Tensor | None


def toy_measures(
    W: Tensor,
    b: Tensor | None,
    x: Tensor,
    sectors: Sectors,
    phi: Callable[[Tensor], Tensor],
    shift: float | None = 0.0,
    active_tol: float = ACTIVE_TOL,
    law: tuple[Tensor, Tensor] | None = None,
) -> ToyMeasures:
    """The measures of one network (encoder W (N, K), hidden bias b (N,) or None) on the data
    x (P, K), with the prediction shifted by `shift` (`prior_shift` of the run's config, 0 for
    toy.tex's own C). Without `law` the prediction reads lambda_a and the effective support
    from x; with the task's law (lambda_a, a_a) (M,) each (`population_law`, what an online
    run trains on), it reads them from the law, and x's prediction is reported beside it."""
    if shift is None:
        raise ValueError(
            "shift is None: the run has no rate penalty (train.rate_lambda = 0), so the "
            "prior shift is undefined; pass shift=0.0 for toy.tex's own C"
        )
    norms = loading_norms(W, sectors)
    active = active_neurons(W, active_tol)
    lambdas, radii = sector_data_stats(x, sectors)
    radii_eff = effective_support(x, sectors)
    q_hat = sector_weights(W, sectors)
    q_sample = predicted_sector_weights(lambdas, radii_eff, shift)
    q_pred_max = predicted_sector_weights(lambdas, radii, shift)
    # The law's (lambda, a) when given, else the sample's (lambda, effective support): the
    # pair the prediction, the predicted bias b* = sum_a a_a n_a and the shift fraction use.
    law_lambdas, law_radii = (lambdas, radii_eff) if law is None else law
    q_pred = q_sample if law is None else predicted_sector_weights(law_lambdas, law_radii, shift)
    scale, ratios = weight_ratios(q_hat, q_pred)
    rates = hidden_rates(W, b, x, phi)
    per, overall = nonneg_fraction(rates, active)
    lowest, mean_negative, relative = negativity(rates, active)
    b_star = predicted_bias(norms, radii if law is None else law_radii)
    b_emp = required_bias(W, x)
    return ToyMeasures(
        off_block_mass=off_block_mass(W, sectors),
        mixing=cross_sector_mixing(norms, active_tol),
        mixing_summary=mixing_summary(norms),
        sector_weights=q_hat,
        block_anisotropy=sector_block_anisotropy(W, sectors),
        lambdas=lambdas,
        radii=radii,
        radii_eff=radii_eff,
        radii_eff_net=network_support(W, x, sectors),
        shift=shift,
        shift_fraction=shift / (law_lambdas + law_radii.square()).min().item(),
        predicted_weights=q_pred,
        weight_scale=scale,
        weight_ratios=ratios,
        predicted_weights_max=q_pred_max,
        weight_ratios_max=weight_ratios(q_hat, q_pred_max)[1],
        prediction="sample" if law is None else "law",
        law_lambdas=None if law is None else law_lambdas,
        law_radii=None if law is None else law_radii,
        predicted_weights_sample=q_sample,
        weight_ratios_sample=weight_ratios(q_hat, q_sample)[1],
        n_silent=int((~active).sum()),
        nonneg_per_neuron=per,
        nonneg_overall=overall,
        min_rate=lowest,
        mean_negative=mean_negative,
        relative_negative=relative,
        predicted_bias=b_star,
        required_bias=b_emp,
        bias_ratio_predicted=None if b is None else _bias_ratio(b, b_star, active),
        bias_ratio_required=None if b is None else _bias_ratio(b, b_emp, active),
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


def _loads(block: Tensor, W: Tensor, active_tol: float = ACTIVE_TOL) -> bool:
    """Whether a sector block of W carries more than active_tol of W's squared loading: an
    unloaded block is zero only up to the round-off of the rotation by S."""
    return bool(block.square().sum() > active_tol * W.square().sum())


def _largest_principal_angle(a: Tensor, b: Tensor) -> Tensor:
    """The largest principal angle between the column spans of orthonormal a, b (d, r):
    atan2(||(I - a a^T) b||_2, sigma_min(a^T b)), accurate near 0 and near pi / 2 alike."""
    sin = torch.linalg.matrix_norm(b - a @ (a.T @ b), ord=2)
    cos = torch.linalg.svdvals(a.T @ b).min()
    return torch.atan2(sin, cos)


def frame_angles(W_a: Tensor, W_b: Tensor, sectors: Sectors, r: int = 1) -> Tensor:
    """(M,): per sector, the largest principal angle (in [0, pi / 2]) between the top-r
    eigenvector subspaces of Q~_aa of two networks; 0 for a sector with d_a <= r, whose
    subspace is the whole sector; NaN for a sector one of them does not load. For d_a = 2,
    r = 1 it is the rotation angle between the two frames, folded mod pi into [0, pi / 2]."""

    blocks_a, blocks_b = sector_loadings(W_a, sectors), sector_loadings(W_b, sectors)

    def angle(sector: int, d: int) -> Tensor:
        if not (_loads(blocks_a[sector], W_a) and _loads(blocks_b[sector], W_b)):
            return torch.full((), math.nan, dtype=W_a.dtype, device=W_a.device)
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
        if not (_loads(a, W_a, active_tol) and _loads(b, W_b, active_tol)):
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


def haar_orthogonal(d: int, seed: int | np.random.Generator) -> Tensor:
    """A Haar-random d x d orthogonal matrix (float64): the Q of a Gaussian matrix with the
    signs of R's diagonal moved into it, which makes the law exactly Haar. numpy PCG64, so the
    draws are independent of torch's streams."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return torch.from_numpy(q * np.sign(np.diag(r)))


def rotate_within_sectors(W: Tensor, sectors: Sectors, rotations: Sequence[Tensor]) -> Tensor:
    """W (N, K) with each sector's loadings rotated: U~_a -> U~_a R_a in the sector basis
    (U~ = W S), returned in data coordinates. rotations[a] is d_a x d_a orthogonal."""
    if len(rotations) != sectors.M:
        raise ValueError(f"need one rotation per sector ({sectors.M}), got {len(rotations)}")
    blocks = sector_loadings(W, sectors)
    rotated = [b @ r.to(b.device, b.dtype) for b, r in zip(blocks, rotations, strict=True)]
    return torch.cat(rotated, dim=1) @ sectors.S.T


@dataclass(frozen=True)
class RotationNull:
    """The seed similarity and its rotation null, (B, B, M) each. `between[a, b]` is
    sim(W_a, W_b) (`loading_similarity`), 1 on the diagonal. `null[a, b]` is the mean over
    `n_rotations` Haar rotations R (independent per sector) of sim(W_a, R W_b); on the diagonal
    it is the similarity of a member with itself rotated, below 1 as far as the member's
    arrangement is anisotropic. `null_sd` is the spread over the rotations."""

    between: Tensor
    null: Tensor
    null_sd: Tensor
    n_rotations: int


def rotation_null_similarity(
    Ws: Tensor, sectors: Sectors, n_rotations: int = 50, seed: int = 0, kappa: float = KAPPA
) -> RotationNull:
    """The null for `loading_similarity` across seeds (`RotationNull`), at full N against full N.

    If the members' law is invariant under rotations within each sector, then R W_b has the law
    of W_b and is independent of W_a. So E sim(W_a, W_b) = E sim(W_a, R W_b): between = null in
    expectation, for any N, kappa or arrangement law. That is the hypothesis of seeds that
    orient their arrangements independently (or have none).
    - between above the null: the seeds share an orientation (pinned, e.g. by S or the sample).
    - between below the null: the seeds avoid each other's orientation.
    The rotations come from numpy PCG64 seeded by `seed` (`haar_orthogonal`), one draw per
    rotation, shared by every pair. Ws (B, N, K) share one dataset (one S). NaN where a member
    does not load a sector."""
    if Ws.ndim != 3:
        raise ValueError(f"need encoders (B, N, K), got shape {tuple(Ws.shape)}")
    if n_rotations < 1:
        raise ValueError(f"n_rotations must be at least 1, got {n_rotations}")
    if not kappa > 0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    rng = np.random.default_rng(seed)
    # One draw per rotation and sector, in this order, shared by every pair.
    rotations = [[haar_orthogonal(d, rng) for d in sectors.dims] for _ in range(n_rotations)]
    # blocks[a] (B, N, d_a): every member's loadings on sector a
    blocks = [torch.stack(b) for b in zip(*(sector_loadings(W, sectors) for W in Ws), strict=True)]
    between, null, spread = [], [], []
    for a, block in enumerate(blocks):
        e, w = _weighted_directions(block)
        self_k = _batch_kernel(e, w, e, w, kappa).diagonal()
        norm = (self_k[:, None] * self_k[None, :]).sqrt()
        loaded = torch.tensor([_loads(b, W) for b, W in zip(block, Ws, strict=True)])
        pair_loaded = (loaded[:, None] & loaded[None, :]).to(norm.device)
        nan = torch.full_like(norm, math.nan)

        def similarity(
            e_b: Tensor, norm=norm, e=e, w=w, pair_loaded=pair_loaded, nan=nan
        ) -> Tensor:
            return (_batch_kernel(e, w, e_b, w, kappa) / norm).where(pair_loaded, nan)

        samples = torch.stack(
            [similarity(e @ r[a].to(e.device, e.dtype)) for r in rotations]
        )  # rotating the directions rotates the loadings: n_i is unchanged
        between.append(similarity(e))
        null.append(samples.mean(dim=0))
        spread.append(samples.std(dim=0) if n_rotations > 1 else torch.zeros_like(samples[0]))
    return RotationNull(
        between=torch.stack(between, dim=-1),
        null=torch.stack(null, dim=-1),
        null_sd=torch.stack(spread, dim=-1),
        n_rotations=n_rotations,
    )


def gauged(W: Tensor, seed: int | np.random.Generator) -> Tensor:
    """Q W with Q a Haar-random O(N) rotation of the neurons (`haar_orthogonal`): the same Gram
    Q~ and the same per-sector loading norms in total, with the arrangement of the neurons
    replaced by a gauge-random one. For phi = id the law is invariant under it."""
    Q = haar_orthogonal(W.shape[0], seed).to(W.device, W.dtype)
    return Q @ W


@dataclass(frozen=True)
class GaugeReference:
    """Per sector (M,): the mean and spread over gauge draws of the self-rotation similarity
    of Q W (`gauge_reference`)."""

    mean: Tensor
    sd: Tensor
    n_gauge: int


def gauge_reference(
    W: Tensor,
    sectors: Sectors,
    n_gauge: int = 20,
    n_rotations: int = 50,
    seed: int = 0,
    kappa: float = KAPPA,
) -> GaugeReference:
    """The self-rotation similarity (`RotationNull.null` on the diagonal) that one member's own
    Gram gives at this N and kappa when its neurons carry no arrangement: the mean over n_gauge
    Haar O(N) draws Q of the self-rotation of Q W.

    Self-rotation below 1 alone does not show anisotropy: a finite set of N directions is never
    rotation-invariant. A member whose self-rotation sits clearly below this reference has an
    arrangement beyond finite-N sampling; one at or above it shows none at the kernel's scale.
    The rotation null cannot see this: seeds that each orient their arrangement independently
    give between = null whatever the arrangement."""
    if n_gauge < 2:
        raise ValueError(f"n_gauge must be at least 2 (for a spread), got {n_gauge}")
    rng = np.random.default_rng(seed)
    draws = torch.stack(
        [
            torch.diagonal(
                rotation_null_similarity(
                    gauged(W, rng)[None], sectors, n_rotations, int(rng.integers(2**32)), kappa
                ).null,
                dim1=0,
                dim2=1,
            )[:, 0]
            for _ in range(n_gauge)
        ]
    )
    return GaugeReference(mean=draws.mean(dim=0), sd=draws.std(dim=0), n_gauge=n_gauge)


def _weighted_directions(block: Tensor, active_tol: float = ACTIVE_TOL) -> tuple[Tensor, Tensor]:
    """(unit directions (B, N, d), weights n_i^2 (B, N)) of one sector's loadings of every
    member, with the weight of each member's inactive rows (`_active_directions`) set to 0, so
    the kernel sums equal `loading_similarity`'s over the active rows."""
    weights = block.square().sum(dim=2)
    active = weights > active_tol * weights.max(dim=1, keepdim=True).values
    directions = torch.nn.functional.normalize(block, dim=2)
    return directions, weights * active


def _batch_kernel(e_a: Tensor, w_a: Tensor, e_b: Tensor, w_b: Tensor, kappa: float) -> Tensor:
    """(B, B): K_ab = sum_ij w_ai w_bj exp(kappa (e_ai . e_bj - 1)) for every pair of members."""
    dots = torch.einsum("aid,bjd->abij", e_a, e_b)
    return torch.einsum("ai,abij,bj->ab", w_a, torch.exp(kappa * (dots - 1)), w_b)


# -------------------------------------------------------------------------------- readers
def toy_sectors(dataset: Dataset) -> Sectors:
    """The sector basis of a dataset of task 'toy' (its extras S and sector_dims).
    ValueError for any other dataset."""
    extras = dataset.extras or {}
    if "S" not in extras or "sector_dims" not in extras:
        raise ValueError("the dataset is not of task 'toy' (its extras hold no S and sector_dims)")
    return Sectors(S=extras["S"], dims=tuple(int(d) for d in extras["sector_dims"].tolist()))


def toy_encoders(net: Net) -> tuple[Tensor, Tensor | None]:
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
    (`toy_encoders`), the dataset (the training data, or an online run's evaluation set), its
    sectors, phi, the config, the prior shift and, for an online run, the task's law
    (`population_law`), which its predictions use (`run_measures`)."""

    W: Tensor
    b: Tensor | None
    dataset: Dataset
    sectors: Sectors
    phi: Callable[[Tensor], Tensor]
    cfg: Config
    shift: float | None  # `prior_shift`, None without a rate penalty
    law: tuple[Tensor, Tensor] | None = None  # `population_law` of an online run, else None


def check_toy_config(cfg: Config, where: str) -> None:
    """ValueError, naming `where`, for a config the toy analysis cannot read: not of task 'toy',
    not L = 1, or with a spatial weight prior (the analysis and its shift assume the plain
    weight L2 norm)."""
    if cfg.data.task != "toy":
        raise ValueError(f"the run in {where} is of task {cfg.data.task!r}, not 'toy'")
    if cfg.net.L != 1:
        raise ValueError(
            f"the toy analysis needs a one-hidden-layer net (L = 1), got L = {cfg.net.L}"
        )
    if cfg.spatial is not None:
        raise ValueError(
            f"the run in {where} has a spatial weight prior; the toy analysis (and its "
            "prior shift) assumes the plain weight L2 norm"
        )


def toy_run(cfg: Config, dataset: Dataset, net: Net) -> ToyRun:
    """The `ToyRun` of a trained (or checkpointed) `net` of the toy config `cfg` on its dataset
    (the training data, or an online run's evaluation set). `check_toy_config` first."""
    W, b = toy_encoders(net)
    shift = prior_shift(cfg) if cfg.train.rate_lambda > 0 else None
    law = population_law(cfg, W.device, W.dtype) if cfg.train.online else None
    return ToyRun(W, b, dataset, toy_sectors(dataset), get_phi(cfg.net.phi), cfg, shift, law)


def load_toy_run(cache_dir: Path | str) -> ToyRun:
    """Read the trained run in CACHE_DIR (config.json, data/dataset.pt, train/final.pt).
    ValueError, before reading any weights, for a run that is not of task 'toy', not L = 1,
    or has a spatial weight prior (`check_toy_config`). An online run (`train.batch_size`)
    trained on the task's law, not on the dataset (its evaluation set), so its `law` is set and
    its predictions use it."""
    cache_dir = Path(cache_dir)
    cfg = load_config(cache_dir / "config.json")
    check_toy_config(cfg, str(cache_dir))
    dataset = get_dataset(cache_dir, cfg)
    net, _ = load_trained(cache_dir, cfg, resolve_device(cfg), resolve_dtype(cfg.dtype))
    return toy_run(cfg, dataset, net)


def run_measures(run: ToyRun) -> list[ToyMeasures]:
    """`toy_measures` of every member of `run` on its dataset, with its shift and, for an
    online run, its law."""
    b = [None] * run.W.shape[0] if run.b is None else list(run.b)
    return [
        toy_measures(W, bias, run.dataset.x, run.sectors, run.phi, run.shift, law=run.law)
        for W, bias in zip(run.W, b, strict=True)
    ]
