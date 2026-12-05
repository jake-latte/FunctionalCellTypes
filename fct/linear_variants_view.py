"""The computation behind the linear-variants notebook: an experiment ROOT of the
`linear_variants_finite` or `linear_variants_extensive` kind (a linear teacher with K latents,
one hidden layer, phi = id, SGLD ensembles of B chains, three tasks on a linked axis) turned into
the numbers and arrays of the notebook's six analyses per task. Nothing here plots
(`fct.linear_variants_plots` draws).

The tasks (`task_label`): (i) orthonormal W_X, W_Y, isotropic centred latents; (ii) Gaussian
W_X, W_Y, isotropic centred latents; (iii) orthonormal maps, anisotropic centred latents. A ROOT
is one regime (`regime_of`): "extensive" when its exp.json has a `large_data` block (P and D
proportional to N), else "finite". N, the teacher, the centring and the widths are read from
each setting's config (`fct.exp.setting_config`), never from an axis key: the presets' axes
are linked ("net.N+train.lr", the five-field task axis).

**The data frame.** Every input of a linear teacher lies in the row space of X = Z W_Xᵀ, of
dimension r = rank X (= K here), and a phi = id network with no biases is linear in its input.
With the thin SVD X = U S Vᵀ (r singular values above the rank tolerance), a network's hidden
features and outputs on any teacher input x are x V F and x V G, where F (r, N) and G (r, D_out)
are the network evaluated on the r inputs Vᵀ (`net_on_frame`). So each sample is stored as its
(F, G) in the frame: the kernel on the training points is Φ = U Φ_r Uᵀ with
Φ_r = S F Fᵀ S / N exactly (Φ = F_X F_Xᵀ / N lies in range X), the training outputs are U S G,
and the outputs on held-out points are x_test V G. Nothing P x P or N x D is kept per sample,
which is what makes the extensive preset (P = 2048, N = D = 1024, 808 samples) cheap. Whether
the network is linear on the training inputs is checked on the first sample (`check_linear`).

Layers:

- settings: `variant_settings` (sizes, task, regime, status), `done_by_task`;
- reading (I/O, cached): `setting_reduction` reads every sample once and caches the frame
  quantities in SETTING/analysis/linear_variants.pt (the only file this module writes);
  `setting_data` the training set and a held-out set; loss curves come from
  `fct.large_data_view`;
- analysis (pure): the frame, the errors and the "solved" verdict (section 1), tuning and
  modularity (2), kernels, spectra and eigenvectors (3), the commutator (4, `fct.large_data`),
  the mean-field comparison (5) and the ansatz comparison (6).

For the centred isotropic tasks the top K eigenvalues of every kernel are nearly degenerate
(relative gaps of a few percent), so eigenvector labels inside such a span are not comparable
between chains or with the mean field. Everything compared across chains is therefore either
basis-free (Frobenius distances, traces) or pooled over a near-degenerate span (`span_groups`,
`span_alignment`, the group traces of `kernel_agreement`); labelled per-mode numbers are shown
next to the gap that decides whether they mean anything. `fct.linear_ring.latent_angles`
assumes a mean direction as mode 1 and is not used: centred latents have none. The tuning of a
linear unit is instead described by its latent direction (`latent_directions`), the K-vector r
with rate = z · r, and its alignment with the latent axes (`axis_alignment`).

Everything is float64 on the CPU unless a device is given.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from fct import ansatz_meanfield as am
from fct import large_data as ld
from fct import large_data_view as lv
from fct import modularity as md
from fct.activations import identity
from fct.cache import cache_paths, read_field
from fct.config import Config, resolve_dtype
from fct.data import make_dataset
from fct.exp import load_exp
from fct.meanfield import config_linear_problem
from fct.model import EnsembleMLP, Net
from fct.samples import sample_epochs
from fct.tasks import Dataset
from fct.train import train_hash
from fct.tuning import tuning_curves

F64 = torch.float64
TASKS = ("(i)", "(ii)", "(iii)")
REGIMES = ("finite", "extensive")
CACHE_FILE = "linear_variants.pt"
# Bump when the set or meaning of the cached arrays changes, so older caches are refused.
VIEW_DEFINITION = 1
# The held-out set: errors and tuning are measured on it. 2048 points keep the plug-in MI's
# upward bias, about (bins - 1)^2 / (2 n) nats, near 0.02 at 10 bins.
N_HELD_OUT = 2048
# net(x) must equal x V G to this, relative, on the training inputs (`check_linear`), on top of
# 100 times the part of X outside its frame (`Frame.residual`).
LINEAR_RTOL = 1e-9
# Fewest chains: the debiased estimators subtract a between-chain variance and are jackknifed
# over chains, which leaves B - 1 chains per replicate, and needs at least two.
MIN_CHAINS = 3
# The interval of a distance is sqrt of d² ± INTERVAL_SE SE(d²), clamped at 0: it excludes 0
# exactly when z = d² / SE(d²) > INTERVAL_SE.
INTERVAL_SE = 2.0
# P(z > 2) under the null d = 0 with B = 8 chains of Gaussian noise, measured by `null_tail`
# with 20000 replicates (MC SE 0.0006) and pinned by the tests: a 3 x 3 symmetric kernel (the
# frame's Φ_r) and a 64-entry output. Both are well below the normal 2.3%, because the
# jackknife overestimates SE(d²) where the noise dominates; 6 and 6144 entries give 0.6% and 0.8%.
NULL_TAIL_Z2 = {"kernel 3x3": 0.0068, "outputs 64": 0.0083}


# =========================================================================== settings


def task_label(cfg: Config) -> str:
    """(i), (ii) or (iii) from the data config. ValueError for a config that is none of the
    three tasks (not a centred linear teacher, a Gaussian teacher with anisotropic latents,
    unequal bounds about 0), rather than a guess."""
    d = cfg.data
    if d.task != "linear_teacher" or not d.center:
        raise ValueError(f"not a linear-variants task: task {d.task!r}, center {d.center}")
    lo, hi = _bounds(d.latent_min, d.n_latents), _bounds(d.latent_max, d.n_latents)
    if not np.allclose(lo, -hi):
        raise ValueError(f"the latents are not symmetric about 0: [{lo}, {hi}]")
    isotropic = bool(np.allclose(hi, hi[0]))
    if d.teacher == "gaussian" and isotropic:
        return "(ii)"
    if d.teacher == "orthonormal" and d.orthonormal_scale == "variance_matched":
        return "(i)" if isotropic else "(iii)"
    raise ValueError(
        f"not a linear-variants task: teacher {d.teacher!r}, scale {d.orthonormal_scale!r}, "
        f"half-widths {hi.tolist()}"
    )


def _bounds(bound, k: int) -> np.ndarray:
    return np.full(k, float(bound)) if not isinstance(bound, list) else np.asarray(bound, float)


def regime_of(root) -> str:
    """The regime of the experiment at `root`: "extensive" when it derives P and D from N (a
    `large_data` block), else "finite"."""
    return "extensive" if load_exp(Path(root)).large_data is not None else "finite"


@dataclass(frozen=True)
class VariantSetting:
    """One setting: the generic record of `fct.large_data_view` (`base`: index, N, P, D, the
    directory, the training status and the config), its task and its regime."""

    base: lv.LargeDataSetting
    task: str
    regime: str

    @property
    def index(self) -> int:
        return self.base.index

    @property
    def cfg(self) -> Config:
        return self.base.cfg

    @property
    def N(self) -> int:
        return self.base.N

    @property
    def P(self) -> int:
        return self.base.P

    @property
    def D_in(self) -> int:
        return self.cfg.data.D_in

    @property
    def done(self) -> bool:
        return self.base.done

    @property
    def half_widths(self) -> list[float]:
        return _bounds(self.cfg.data.latent_max, self.cfg.data.n_latents).tolist()


def _check_model(cfg: Config) -> None:
    """ValueError unless the network is the one the frame describes: one hidden layer, phi =
    id, an ensemble of at least MIN_CHAINS chains."""
    net = cfg.net
    if net.L != 1 or net.phi != "id":
        raise ValueError(
            f"the view reads linear one-hidden-layer nets, got L = {net.L}, phi {net.phi}"
        )
    if net.B < MIN_CHAINS:
        raise ValueError(f"the view needs at least {MIN_CHAINS} chains, got B = {net.B}")


def variant_settings(root) -> list[VariantSetting]:
    """Every setting of the experiment at `root`, in index order, with its task and regime.
    ValueError for a setting that is not one of the three tasks or not a linear net."""
    regime = regime_of(root)
    settings = []
    for base in lv.experiment_settings(root):
        _check_model(base.cfg)
        settings.append(VariantSetting(base, task_label(base.cfg), regime))
    return settings


def done_by_task(root) -> dict[str, list[VariantSetting]]:
    """The settings whose training is done, grouped by task (in TASKS order, each by index).
    UnfinishedSettingError, listing every status, if none is done."""
    settings = variant_settings(root)
    done = [s for s in settings if s.done]
    if not done:
        statuses = {s.index: s.base.status for s in settings}
        raise lv.UnfinishedSettingError(f"no setting is done at {root}; statuses: {statuses}")
    return {t: [s for s in done if s.task == t] for t in TASKS if any(s.task == t for s in done)}


def _require_done(setting: VariantSetting) -> None:
    if not setting.done:
        raise lv.UnfinishedSettingError(
            f"setting {setting.index} (N = {setting.N}) at {setting.base.directory} is not "
            f"done: its training status is {setting.base.status!r}"
        )


# =========================================================================== data


def loss_curves(setting: VariantSetting) -> lv.LossCurves:
    """Each chain's loss over training (final.pt's history) and the sample epochs."""
    _require_done(setting)
    final = cache_paths(setting.base.directory).train / "final.pt"
    return lv.curves_of(read_field(final, "history"), sample_epochs(setting.cfg.train))


def setting_data(setting: VariantSetting, n_held_out: int = N_HELD_OUT) -> lv.SettingData:
    """The training set and `n_held_out` held-out points of the same teacher (fresh latents,
    centred with the training mean), float64 on the CPU (`fct.large_data_view.data_of`)."""
    return lv.data_of(setting.base, n_held_out, torch.device("cpu"))


def latents(ds: Dataset) -> Tensor:
    """(P, K) the latents of a linear-teacher dataset, in factor order z0, z1, ..."""
    return torch.stack([ds.factors[f"z{i}"] for i in range(len(ds.factors))], dim=1)


# =========================================================================== the frame


@dataclass(frozen=True)
class Frame:
    """X = U diag(S) Vᵀ to the rank tolerance: U (P, r), S (r,), V (D_in, r), and `residual`
    = ||X - U S Vᵀ||_F / ||X||_F, the part of X the frame leaves out (round-off of the data's
    dtype for a rank-r teacher)."""

    U: Tensor
    S: Tensor
    V: Tensor
    residual: float

    @property
    def rank(self) -> int:
        return self.S.shape[0]


def data_frame(x: Tensor, eps: float) -> Frame:
    """`Frame` of the inputs x (P, D_in), keeping the singular values above
    max(P, D_in) eps s_max: `eps` is the machine epsilon of the dtype the data were generated
    in, so their round-off is not counted as rank (as `fct.large_data.data_spectra`)."""
    x = x.to(F64)
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    keep = S > max(x.shape) * eps * S[0]
    U, S, V = U[:, keep], S[keep], Vh[keep].mT
    residual = torch.linalg.matrix_norm(x - (U * S) @ V.mT) / torch.linalg.matrix_norm(x)
    return Frame(U, S, V, float(residual))


def net_on_frame(net: Net, frame: Frame) -> tuple[Tensor, Tensor]:
    """(F (B, r, N), G (B, r, D_out)): the hidden features and outputs of the ensemble on the
    frame's r input directions (the rows of Vᵀ), float64. A single MLP gets B = 1. ValueError
    unless the net is linear (phi = id, one hidden layer)."""
    if net.phi is not identity or net.L != 1:
        raise ValueError(f"the frame describes linear one-hidden-layer nets, got L = {net.L}")
    inputs = frame.V.mT.to(net.dtype)
    with torch.no_grad():
        H, G = net(inputs)
    F = H[..., 0, :]
    if not isinstance(net, EnsembleMLP):
        F, G = F[None], G[None]
    return F.to(F64), G.to(F64)


def check_linear(net: Net, x: Tensor, frame: Frame, G: Tensor) -> None:
    """ValueError unless net(x) = x V G on the inputs x (the training set) to LINEAR_RTOL plus
    100 times the frame's residual, relative to |net(x)|: a bias or a nonlinearity breaks it."""
    with torch.no_grad():
        out = net(x.to(net.dtype))[1].to(F64)
    out = out if isinstance(net, EnsembleMLP) else out[None]
    error = float(torch.linalg.norm(out - predict(frame, G, x)) / torch.linalg.norm(out))
    if error > LINEAR_RTOL + 100 * frame.residual:
        raise ValueError(
            f"the net is not linear on the training inputs: |net(x) - x V G| / |net(x)| = "
            f"{error:.3g} (frame residual {frame.residual:.3g})"
        )


def frame_kernel(F: Tensor, frame: Frame) -> Tensor:
    """Φ_r = S F Fᵀ S / N (..., r, r), the kernel on the training points in the frame:
    Φ = U Φ_r Uᵀ."""
    SF = frame.S[:, None] * F
    return SF @ SF.mT / F.shape[-1]


def lift(frame: Frame, phi_r: Tensor) -> Tensor:
    """U Φ_r Uᵀ (..., P, P)."""
    return frame.U @ phi_r @ frame.U.mT


def to_frame(frame: Frame, Phi: Tensor) -> tuple[Tensor, float]:
    """(Uᵀ Φ U, the relative part of Φ (P, P) outside the frame, ||Φ - U Uᵀ Φ U Uᵀ|| / ||Φ||)."""
    Phi = Phi.to(F64)
    phi_r = frame.U.mT @ Phi @ frame.U
    outside = torch.linalg.matrix_norm(Phi - lift(frame, phi_r)) / torch.linalg.matrix_norm(Phi)
    return phi_r, float(outside)


def predict(frame: Frame, G: Tensor, x: Tensor) -> Tensor:
    """The outputs x V G (..., n, D_out) on teacher inputs x (n, D_in)."""
    return (x.to(F64) @ frame.V) @ G


def rates_on(frame: Frame, F: Tensor, x: Tensor) -> Tensor:
    """The hidden rates x V F (..., n, N) on teacher inputs x (n, D_in) (phi = id)."""
    return (x.to(F64) @ frame.V) @ F


# =========================================================================== reading


@dataclass(frozen=True)
class Reduction:
    """Every sample of a setting in the frame: `epochs` (S,); `phi` (B, S, r, r) the kernel Φ_r;
    `G` (B, S, r, D_out) the outputs; `F_last` (B, r, N) the hidden features at the last sample
    and `F_init`, `G_init` those of each chain's initial state (a draw from the prior), for the
    tuning measures and their prior reference."""

    frame: Frame
    epochs: np.ndarray
    phi: Tensor
    G: Tensor
    F_last: Tensor
    F_init: Tensor
    G_init: Tensor

    @property
    def B(self) -> int:
        return self.phi.shape[0]


def _frame_eps(cfg: Config) -> float:
    return torch.finfo(resolve_dtype(cfg.dtype)).eps


def _compute_reduction(setting: VariantSetting, device: torch.device) -> lv.Arrays:
    base = setting.base
    data = lv.data_of(base, 1, device)
    frame = data_frame(data.train.x, _frame_eps(setting.cfg))
    F_init, G_init = net_on_frame(lv.initial_net(base, data), frame)
    phis, Gs, F = [], [], None
    for k, net in enumerate(lv.sample_nets(base, device)):
        F, G = net_on_frame(net, frame)
        if k == 0:
            check_linear(net, data.train.x, frame, G)
        phis.append(frame_kernel(F, frame))
        Gs.append(G)
    if F is None:
        raise ValueError(f"setting {setting.index} has no samples")
    arrays = {
        "meta": {
            "epochs": np.asarray(sample_epochs(setting.cfg.train)),
            "U": frame.U,
            "S": frame.S,
            "V": frame.V,
            "residual": torch.tensor(frame.residual),
        },
        "samples": {"phi": torch.stack(phis, 1), "G": torch.stack(Gs, 1)},
        "states": {"F_last": F, "F_init": F_init, "G_init": G_init},
    }
    return {p: {k: np.asarray(v.cpu() if isinstance(v, Tensor) else v) for k, v in a.items()}
            for p, a in arrays.items()}  # fmt: skip


def reduction_key(setting: VariantSetting) -> dict:
    """What the cached reduction depends on: the train hash (weights, data, net, loss), the
    sample schedule, VIEW_DEFINITION and the computation's dtype. The frame is stored with the
    arrays, so a reload never pairs them with a recomputed (possibly sign-flipped) SVD."""
    return {
        "kind": "linear_variants_reduction",
        "train_hash": train_hash(setting.cfg),
        "sample_epochs": sample_epochs(setting.cfg.train),
        "definition": VIEW_DEFINITION,
        "dtype": str(F64),
    }


def setting_reduction(setting: VariantSetting, device: str = "cpu") -> Reduction:
    """`Reduction` of setting `setting`, computed on `device` (float64) and cached in
    SETTING/analysis/linear_variants.pt. UnfinishedSettingError unless the setting is done;
    StaleCacheError for a cache of another key (`reduction_key`)."""
    _require_done(setting)
    path = cache_paths(setting.base.directory).analysis / CACHE_FILE
    arrays = lv.cached(
        path, reduction_key(setting), partial(_compute_reduction, setting, torch.device(device))
    )
    t = {p: {k: torch.from_numpy(np.asarray(v)) for k, v in a.items()} for p, a in arrays.items()}
    meta = t["meta"]
    frame = Frame(meta["U"], meta["S"], meta["V"], float(meta["residual"]))
    s = t["states"]
    return Reduction(
        frame,
        arrays["meta"]["epochs"],
        t["samples"]["phi"],
        t["samples"]["G"],
        s["F_last"],
        s["F_init"],
        s["G_init"],
    )


# =========================================================================== 1. solved?


def debiased_square_distance(chains: Tensor, target: Tensor) -> tuple[float, float]:
    """(estimate, SE) of ||E[m] - target||² from B chain values `chains` (B, ...), each an
    unbiased estimate of E[m] (a chain mean of samples). The squared distance of their mean
    is biased up by the variance of that mean; the between-chain estimate of it,
    sum_b ||m_b - m̄||² / (B (B - 1)), is subtracted. The SE is the leave-one-chain-out
    jackknife (sampler noise only, conditional on the data); it is accurate where the distance
    dominates the noise and conservative (too large, by about 30% at B = 8 in the tests) where
    the noise dominates. The estimate can be negative when the true distance is within noise of
    0."""
    B = chains.shape[0]
    if B < MIN_CHAINS:
        raise ValueError(f"need at least {MIN_CHAINS} chains, got {B}")
    est = _debiased(chains, target)
    loo = torch.stack(
        [_debiased(torch.cat([chains[:b], chains[b + 1 :]]), target) for b in range(B)]
    )
    se = math.sqrt((B - 1) / B * float(((loo - loo.mean()) ** 2).sum()))
    return float(est), se


def _debiased(chains: Tensor, target: Tensor) -> Tensor:
    B = chains.shape[0]
    mean = chains.mean(0)
    spread = ((chains - mean) ** 2).sum() / (B * (B - 1))
    return ((mean - target) ** 2).sum() - spread


@dataclass(frozen=True)
class RelativeDistance:
    """How far the posterior mean of B chains is from a target, relative to the target's norm:

    - `raw` = ||m̄ - T|| / ||T|| of the mean of the chain means;
    - `noise` = sqrt(tr Cov m̄) / ||T||, the part of the raw distance the finite chains explain;
    - `sq`, `sq_se`: the debiased squared distance d² / ||T||² (`debiased_square_distance`,
      negative when the true distance is within noise of 0) and its jackknife SE.

    The test is made on the d² scale, `z` = sq / sq_se: d / SE(d) by the delta method would be
    2 d² / SE(d²), twice the evidence, and undefined at d = 0. Under the null (d = 0) at B = 8
    the tail P(z > 2) is below the normal 2.3% (`NULL_TAIL_Z2`, tested). The distance itself is
    `estimate` = sqrt(max(sq, 0)) with the `interval` from sqrt of the clamped bounds
    sq ± INTERVAL_SE sq_se, never a ± on d."""

    raw: float
    noise: float
    sq: float
    sq_se: float

    @property
    def estimate(self) -> float:
        return math.sqrt(max(self.sq, 0.0))

    @property
    def z(self) -> float:
        return self.sq / self.sq_se

    @property
    def interval(self) -> tuple[float, float]:
        lo, hi = self.sq - INTERVAL_SE * self.sq_se, self.sq + INTERVAL_SE * self.sq_se
        return math.sqrt(max(lo, 0.0)), math.sqrt(max(hi, 0.0))

    @property
    def resolved(self) -> bool:
        """Whether the interval excludes 0, i.e. z > INTERVAL_SE."""
        return self.interval[0] > 0


def relative_distance(
    chains: Tensor, target: Tensor, norm: float | None = None
) -> RelativeDistance:
    """`RelativeDistance` of chain values `chains` (B, ...) from `target`, relative to `norm`
    (default ||target||)."""
    norm = float(torch.linalg.norm(target.reshape(-1))) if norm is None else norm
    sq, sq_se = debiased_square_distance(chains, target)
    mean = chains.mean(0)
    B = chains.shape[0]
    spread = float(((chains - mean) ** 2).sum() / (B * (B - 1)))
    return RelativeDistance(
        raw=float(torch.linalg.norm((mean - target).reshape(-1))) / norm,
        noise=math.sqrt(spread) / norm,
        sq=sq / norm**2,
        sq_se=sq_se / norm**2,
    )


def null_tail(
    B: int,
    shape: tuple[int, ...],
    n_reps: int,
    symmetric: bool = False,
    threshold: float = INTERVAL_SE,
    seed: int = 0,
) -> float:
    """P(z > threshold) of `RelativeDistance.z` under the null: B chains of standard normal
    noise of `shape` about the target (symmetrised, (n + nᵀ) / 2, for a kernel), n_reps Monte
    Carlo replicates. The calibration of the test (`NULL_TAIL_Z2`)."""
    gen = torch.Generator().manual_seed(seed)
    target = torch.zeros(shape, dtype=F64)
    chains = torch.randn((n_reps, B, *shape), generator=gen, dtype=F64)
    if symmetric:
        chains = 0.5 * (chains + chains.mT)
    zs = np.array([relative_distance(c, target, 1.0).z for c in chains])
    return float((zs > threshold).mean())


def sample_mse(frame: Frame, G: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """mean((x V G - y)²) over points and outputs for every G (..., r, D_out), from the r x r
    Gram of x V: no (n, D_out) output is formed per sample."""
    A = x.to(F64) @ frame.V
    AtA, AtY = A.mT @ A, A.mT @ y.to(F64)
    quad = torch.einsum("...rd,rq,...qd->...", G, AtA, G)
    cross = torch.einsum("...rd,rd->...", G, AtY)
    return (quad - 2 * cross + (y.to(F64) ** 2).sum()) / y.numel()


@dataclass(frozen=True)
class ErrorSummary:
    """Section 1's numbers for one setting. `single_*` (B, S): the mse of every sample;
    `post_*`, `post_*_se`: the debiased mse of the posterior mean (chain means averaged) with
    its jackknife SE; `baseline` the predictors that ignore the input. The task is `solved`
    when the posterior mean's held-out mse is below the training-mean baseline's;
    `margin_se` = (baseline - posterior mean) / SE, positive when solved."""

    single_train: np.ndarray
    single_test: np.ndarray
    post_train: float
    post_train_se: float
    post_test: float
    post_test_se: float
    baseline: lv.Baseline

    @property
    def solved(self) -> bool:
        return self.post_test < self.baseline.mean_test

    @property
    def margin_se(self) -> float:
        return (self.baseline.mean_test - self.post_test) / self.post_test_se


def posterior_mean_mse(frame: Frame, G: Tensor, x: Tensor, y: Tensor) -> tuple[float, float]:
    """(mse, SE) of the posterior-mean predictor on (x, y) from the samples G (B, S, r, D_out):
    `debiased_square_distance` of the chain-mean outputs, divided by the number of entries."""
    chains = predict(frame, G.mean(1), x)
    est, se = debiased_square_distance(chains, y.to(F64))
    return est / y.numel(), se / y.numel()


def error_summary(red: Reduction, data: lv.SettingData) -> ErrorSummary:
    """`ErrorSummary` of the reduction on the setting's training and held-out sets."""
    tr, te = data.train, data.test
    return ErrorSummary(
        sample_mse(red.frame, red.G, tr.x, tr.y).numpy(),
        sample_mse(red.frame, red.G, te.x, te.y).numpy(),
        *posterior_mean_mse(red.frame, red.G, tr.x, tr.y),
        *posterior_mean_mse(red.frame, red.G, te.x, te.y),
        lv.baseline_of(tr.y, te.y),
    )


def example_predictions(red: Reduction, data: lv.SettingData, sample: int = -1) -> lv.Predictions:
    """Every chain's outputs at one sample (a negative index counts from the last) on the
    training and held-out inputs, as `fct.large_data_view.Predictions`."""
    G = red.G[:, sample]
    tr, te = data.train, data.test
    return lv.Predictions(
        epoch=int(red.epochs[sample]),
        f_train=predict(red.frame, G, tr.x).numpy(),
        y_train=tr.y.numpy(),
        f_test=predict(red.frame, G, te.x).numpy(),
        y_test=te.y.numpy(),
    )


def posterior_mean_predictions(red: Reduction, data: lv.SettingData) -> lv.Predictions:
    """The posterior mean's outputs (every chain's mean over its samples) as `Predictions`,
    epoch -1."""
    G = red.G.mean(1)
    tr, te = data.train, data.test
    return lv.Predictions(
        epoch=-1,
        f_train=predict(red.frame, G, tr.x).numpy(),
        y_train=tr.y.numpy(),
        f_test=predict(red.frame, G, te.x).numpy(),
        y_test=te.y.numpy(),
    )


# =========================================================================== 2. tuning


def latent_directions(rates: Tensor, Z: Tensor) -> Tensor:
    """(N, K) the least-squares r_i with rate_i ≈ Z r_i, for rates (P, N) and latents Z (P, K):
    exact for a linear unit of a linear teacher (rate = z · r), where r_i is its tuning."""
    return torch.linalg.lstsq(Z.to(F64), rates.to(F64)).solution.mT


def axis_alignment(directions: Tensor) -> Tensor:
    """(N,) max_k |r_ik| / |r_i|: 1 for a unit tuned to one latent, 1/sqrt(K) for one tuned
    equally to all."""
    return directions.abs().amax(-1) / torch.linalg.vector_norm(directions, dim=-1)


def isotropic_alignment(K: int, n: int = 1_000_000, seed: int = 0) -> tuple[float, float]:
    """(mean, MC SE) of `axis_alignment` for directions isotropic in R^K, by Monte Carlo over
    `n` Gaussian directions: the reference of a population whose tuning ignores the latent
    axes (0.831 at K = 3)."""
    gen = torch.Generator().manual_seed(seed)
    a = axis_alignment(torch.randn((n, K), generator=gen, dtype=F64))
    return float(a.mean()), float(a.std() / math.sqrt(n))


def block_contrast(overlap: Tensor, labels: Tensor) -> float:
    """mean |C_ij| over pairs i ≠ j with the same label / mean |C_ij| over pairs with different
    labels: above 1 when units that prefer the same latent overlap more than others (a block
    structure, cell types); about 1 without one. ValueError if either set is empty."""
    same = labels[:, None] == labels[None, :]
    off = ~torch.eye(len(labels), dtype=torch.bool)
    within, across = overlap.abs()[same & off], overlap.abs()[~same]
    if within.numel() == 0 or across.numel() == 0:
        raise ValueError("block_contrast needs pairs with equal and with different labels")
    return float(within.mean() / across.mean())


@dataclass(frozen=True)
class ChainTuning:
    """Section 2's measures of one chain: the MIR report (raw, shuffle-corrected, chance,
    `fct.modularity.layer_mir_report`), the raw member MI (N, K) in nats, each unit's preferred
    latent (argmax MI) and preference max/sum, its latent direction (N, K) and axis alignment,
    and the block contrast of the rate overlap and of the MI overlap by preferred latent."""

    report: md.LayerMIRReport
    member_mi: np.ndarray
    preferred: np.ndarray
    preference: np.ndarray
    directions: np.ndarray
    alignment: np.ndarray
    rate_contrast: float
    mi_contrast: float


def chain_tuning(
    rates: Tensor, Z: Tensor, n_bins: int = 10, n_shuffles: int = 5, seed: int = 0
) -> ChainTuning:
    """`ChainTuning` of one chain's rates (P, N) against its latents Z (P, K)."""
    factors = {f"z{k}": Z[:, k].contiguous() for k in range(Z.shape[1])}
    report = md.layer_mir_report(rates, factors, None, n_bins, n_shuffles, seed)
    info = md.neuron_factor_information(rates, factors, None, n_bins)
    r, _ = md.preference(info.group_mi)
    preferred = info.member_mi.argmax(1).cpu()
    curves = tuning_curves(rates, Z, n_bins)
    directions = latent_directions(rates, Z)
    return ChainTuning(
        report=report,
        member_mi=info.member_mi.cpu().numpy(),
        preferred=preferred.numpy(),
        preference=r.cpu().numpy(),
        directions=directions.numpy(),
        alignment=axis_alignment(directions).numpy(),
        rate_contrast=block_contrast(md.rate_overlap(curves.mean), preferred),
        mi_contrast=block_contrast(md.information_overlap(info.member_mi), preferred),
    )


def overlaps(rates: Tensor, Z: Tensor, n_bins: int = 10) -> tuple[Tensor, Tensor, Tensor]:
    """(rate overlap (N, N), MI overlap (N, N), order): the two overlaps of one chain, and the
    unit order that sorts by preferred latent, then by MI with it (descending), for display."""
    factors = {f"z{k}": Z[:, k].contiguous() for k in range(Z.shape[1])}
    mi = md.neuron_factor_information(rates, factors, None, n_bins).member_mi
    preferred = mi.argmax(1)
    order = np.lexsort((-mi.max(1).values.numpy(), preferred.numpy()))
    rate = md.rate_overlap(tuning_curves(rates, Z, n_bins).mean)
    return rate, md.information_overlap(mi), torch.from_numpy(order)


def setting_tuning(
    red: Reduction, held_out: Dataset, state: str = "last", **kwargs
) -> list[ChainTuning]:
    """`chain_tuning` of every chain on the held-out points, at its last sample ("last") or its
    initial state, a prior draw ("init"), the reference for what the data did."""
    F = {"last": red.F_last, "init": red.F_init}[state]
    rates, Z = rates_on(red.frame, F, held_out.x), latents(held_out)
    return [chain_tuning(rates[b], Z, **kwargs) for b in range(rates.shape[0])]


@dataclass(frozen=True)
class TuningSummary:
    """Mean and SE over chains of each scalar of `ChainTuning`."""

    mean: dict[str, float]
    se: dict[str, float]


def tuning_summary(chains: Sequence[ChainTuning]) -> TuningSummary:
    """`TuningSummary` of the MIR (raw, corrected, chance), the mean axis alignment and
    preference, and the two block contrasts."""
    values = {
        "mir": [c.report.mir for c in chains],
        "mir_corrected": [c.report.mir_corrected for c in chains],
        "mir_chance": [c.report.mir_chance for c in chains],
        "alignment": [float(c.alignment.mean()) for c in chains],
        "preference": [float(c.preference.mean()) for c in chains],
        "rate_contrast": [c.rate_contrast for c in chains],
        "mi_contrast": [c.mi_contrast for c in chains],
    }
    return TuningSummary(
        {k: float(np.mean(v)) for k, v in values.items()},
        {k: float(np.std(v, ddof=1) / math.sqrt(len(v))) for k, v in values.items()},
    )


# =========================================================================== 3. kernels


def top_eigh(A: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """(eigenvalues (k,) descending, eigenvectors (n, k)) of the symmetric A."""
    w, U = torch.linalg.eigh(0.5 * (A + A.mT))
    return w.flip(0)[:k], U.flip(1)[:, :k]


def span_groups(w: Sequence[float], rtol: float) -> list[list[int]]:
    """Runs of consecutive eigenvalues (descending) whose relative gap (w_k - w_{k+1}) / w_k is
    below `rtol`: inside a run the eigenvectors are not separately resolved, so only the run's
    span is compared."""
    w = np.asarray(w, dtype=float)
    groups = [[0]]
    for k in range(1, len(w)):
        if (w[k - 1] - w[k]) / abs(w[k - 1]) < rtol:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


def relative_gaps(w: Sequence[float]) -> np.ndarray:
    """(k - 1,) (w_j - w_{j+1}) / w_j of descending eigenvalues."""
    w = np.asarray(w, dtype=float)
    return (w[:-1] - w[1:]) / np.abs(w[:-1])


def span_alignment(U_a: Tensor, U_b: Tensor, groups: Sequence[Sequence[int]]) -> np.ndarray:
    """Per group, ||U_a,gᵀ U_b,g||_F² / |g|: the mean squared cosine of the principal angles
    between the two spans, 1 for the same span whatever the basis inside it."""
    return np.array(
        [float((U_a[:, g].mT @ U_b[:, g]).square().sum()) / len(g) for g in map(list, groups)]
    )


def mode_alignment(U_a: Tensor, U_b: Tensor) -> np.ndarray:
    """|u_a,k · u_b,k| per labelled mode k."""
    return (U_a * U_b).sum(0).abs().numpy()


def latent_loadings(U: Tensor, Z: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(loadings (k, K), in_span (k,)): the cosines of each vector u_j (columns of U, (P, k))
    with each normalised latent column z_k, and the fraction |P_Z u_j|² of u_j in span Z (1 for
    an eigenvector of a kernel of a linear teacher)."""
    Z = Z.to(F64)
    Zn = Z / torch.linalg.vector_norm(Z, dim=0)
    Q, _ = torch.linalg.qr(Z)
    return (U.mT @ Zn).numpy(), (Q.mT @ U).square().sum(0).numpy()


@dataclass(frozen=True)
class Kernels:
    """The four P x P kernels of section 3 (float64): XXᵀ, YYᵀ, the posterior-mean Φ (every
    chain's mean over its samples, averaged) and the general mean-field Φ (None if not given)."""

    XX: Tensor
    YY: Tensor
    Phi: Tensor
    Phi_mf: Tensor | None


def setting_kernels(red: Reduction, data: lv.SettingData, Phi_mf: Tensor | None = None) -> Kernels:
    """`Kernels` of a setting's training set and samples."""
    x, y = data.train.x.to(F64), data.train.y.to(F64)
    return Kernels(x @ x.T, y @ y.T, lift(red.frame, red.phi.mean((0, 1))), Phi_mf)


@dataclass(frozen=True)
class ChainModes:
    """How each chain's top eigenvectors align with a reference basis U_ref (P, k): `labelled`
    (B, k) |cos| per labelled mode, `pooled` (B, n_groups) `span_alignment` over `groups`, the
    runs of near-degenerate reference eigenvalues, and `gaps` the reference's relative gaps."""

    labelled: np.ndarray
    pooled: np.ndarray
    groups: list[list[int]]
    gaps: np.ndarray


def chain_modes(red: Reduction, Phi_ref: Tensor, rtol: float) -> ChainModes:
    """`ChainModes` of every chain's mean Φ against the top-r eigenvectors of the reference
    kernel Phi_ref (P, P), r the frame's rank."""
    w_ref, U_ref = top_eigh(Phi_ref.to(F64), red.frame.rank)
    groups = span_groups(w_ref.tolist(), rtol)
    labelled, pooled = [], []
    for Phi_b in lift(red.frame, red.phi.mean(1)):
        _, U_b = top_eigh(Phi_b, red.frame.rank)
        labelled.append(mode_alignment(U_ref, U_b))
        pooled.append(span_alignment(U_ref, U_b, groups))
    return ChainModes(np.array(labelled), np.array(pooled), groups, relative_gaps(w_ref.tolist()))


# =========================================================================== 5, 6. mean field


def commutator_size(x: Tensor, y: Tensor) -> float:
    """||[XXᵀ, YYᵀ]||_F / (||XXᵀ||_F ||YYᵀ||_F)."""
    XX, YY = x.to(F64) @ x.to(F64).T, y.to(F64) @ y.to(F64).T
    C = XX @ YY - YY @ XX
    return float(
        torch.linalg.matrix_norm(C) / (torch.linalg.matrix_norm(XX) * torch.linalg.matrix_norm(YY))
    )


@dataclass(frozen=True)
class MeanField:
    """The exact mean-field saddle point of a setting (`fct.meanfield.config_linear_problem`,
    all P points, readout gain and determinant term) and the ansatz-restricted ones
    (`fct.ansatz_meanfield.compare_bases`, bases "xx" and "yy"): the last layer's kernels
    (P, P) of the general solve, of the saddle point without data (`prior`) and of each
    ansatz; the general sweeps and each ansatz's; the distances; γ, α and the commutator of
    the solved points."""

    general: Tensor
    prior: Tensor
    ansatz: dict[str, Tensor]
    general_sweeps: int
    ansatz_sweeps: dict[str, int]
    distance: dict[str, am.AnsatzDistance]
    predictor: Tensor
    gamma: float
    alpha: float
    commutator: float


def solve_meanfield(cfg: Config, train: Dataset) -> MeanField:
    """`MeanField` of a config on its training set (in the dtype it trained in; the solve is
    float64). Every solve must converge: LinearIterationError (from the general or an ansatz
    solve) propagates, and a failed Y = 0 reference solve is a RuntimeError, so a non-converged
    point is never reported as a saddle point."""
    prob, settings = config_linear_problem(cfg, train)
    c = am.compare_bases(prob, settings)
    if c.prior is None:
        raise RuntimeError(
            f"N = {cfg.net.N}: the Y = 0 reference solve did not converge ({c.reference_failure})"
        )
    return MeanField(
        general=c.general[-1],
        prior=c.prior[-1],
        ansatz={k: v.Phi[-1] for k, v in c.ansatz.items()},
        general_sweeps=c.general_sweeps,
        ansatz_sweeps={k: v.n_sweeps for k, v in c.ansatz.items()},
        distance=c.distance,
        predictor=am.predictor(prob, c.general[-1]),
        gamma=prob.gamma,
        alpha=prob.alpha,
        commutator=commutator_size(train.x, train.y),
    )


def setting_meanfield(setting: VariantSetting) -> MeanField:
    """`solve_meanfield` of a setting on every one of its P training points, generated in the
    run's dtype exactly as training saw it. `meanfield.n_points` is cleared whatever the
    experiment's exp.json records: the samples are compared on all P points (the networks' α),
    and a recorded n_points would make a subset problem."""
    cfg = setting.cfg
    cfg = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"n_points": None})})
    return solve_meanfield(
        cfg, make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
    )


@dataclass(frozen=True)
class KernelAgreement:
    """The posterior-mean kernel of the samples against a target kernel T (the mean field),
    all on the training points:

    - `distance`: the `RelativeDistance` of the chain-mean Φ from T (Frobenius; raw, noise,
      debiased d² / ||T||² with its SE, z and interval);
    - `of_learned` = distance ||T|| / ||T - prior||: the debiased distance on the scale of what
      the data moved;
    - `trace` (mean, SE over chains) of tr Φ / P, `trace_target`, `trace_prior`, and
      `trace_z` = (mean - target) / SE;
    - `groups` of near-degenerate eigenvalues of T and, per group g, the pooled trace
      tr(P_g Φ) / P (mean, SE) against tr(P_g T) / P: invariant to the basis inside the span;
    - `target_outside`: the relative part of T outside the data frame (0 for a linear
      teacher's mean field up to round-off; the comparison is made inside the frame)."""

    distance: RelativeDistance
    of_learned: float
    trace: tuple[float, float]
    trace_target: float
    trace_prior: float
    groups: list[list[int]]
    group_trace: np.ndarray  # (n_groups, 2) mean, SE
    group_trace_target: np.ndarray  # (n_groups,)
    target_outside: float

    @property
    def trace_z(self) -> float:
        return (self.trace[0] - self.trace_target) / self.trace[1]


def kernel_agreement(red: Reduction, target: Tensor, prior: Tensor, rtol: float) -> KernelAgreement:
    """`KernelAgreement` of the reduction's chains against `target` (P, P), with `prior` (the
    saddle point without data) for the learned scale and `rtol` the gap of `span_groups`."""
    frame, P = red.frame, red.frame.U.shape[0]
    if target.shape != (P, P) or prior.shape != (P, P):
        raise ValueError(
            f"the kernels must be on the P = {P} training points, got {tuple(target.shape)} "
            f"and {tuple(prior.shape)} (a subset solve?)"
        )
    T, outside = to_frame(frame, target)
    T_prior, _ = to_frame(frame, prior)
    chains = red.phi.mean(1)  # (B, r, r): Frobenius norms are those of the P x P lifts
    norm = float(torch.linalg.matrix_norm(T))
    distance = relative_distance(chains, T, norm)
    w, U_T = top_eigh(T, T.shape[0])
    groups = span_groups(w.tolist(), rtol)
    projectors = torch.stack([U_T[:, g] @ U_T[:, g].mT for g in groups])
    group_tr = torch.einsum("gij,bji->bg", projectors, chains) / P
    traces = torch.diagonal(chains, dim1=-2, dim2=-1).sum(-1) / P
    return KernelAgreement(
        distance=distance,
        of_learned=distance.estimate * norm / float(torch.linalg.matrix_norm(T - T_prior)),
        trace=_mean_se(traces),
        trace_target=float(torch.trace(T)) / P,
        trace_prior=float(torch.trace(T_prior)) / P,
        groups=groups,
        group_trace=np.array([_mean_se(group_tr[:, j]) for j in range(len(groups))]),
        group_trace_target=(torch.einsum("gij,ji->g", projectors, T) / P).numpy(),
        target_outside=outside,
    )


def _mean_se(values: Tensor) -> tuple[float, float]:
    v = values.to(F64)
    return float(v.mean()), float(v.std() / math.sqrt(len(v)))


def predictor_agreement(red: Reduction, target: Tensor) -> RelativeDistance:
    """`RelativeDistance` ||f̄ - f_T|| / ||f_T|| of the posterior-mean outputs on the training
    points from the kernel predictor f_T (P, D_out) of the mean field."""
    U, S = red.frame.U, red.frame.S
    chains = (U * S) @ red.G.mean(1)  # (B, P, D_out)
    return relative_distance(chains, target.to(F64))


# =========================================================================== composed


@dataclass(frozen=True)
class FrameMeanField:
    """A `MeanField` with its kernels in the data frame (r x r: the general, the saddle point
    without data, and each ansatz's) and the relative part of each outside the frame, so that
    a notebook can hold every setting's at once (the P x P kernels are 32 MB each at
    P = 2048)."""

    general: Tensor
    prior: Tensor
    ansatz: dict[str, Tensor]
    outside: dict[str, float]
    general_sweeps: int
    ansatz_sweeps: dict[str, int]
    distance: dict[str, am.AnsatzDistance]
    gamma: float
    alpha: float
    commutator: float


def meanfield_in_frame(mf: MeanField, frame: Frame) -> FrameMeanField:
    """`FrameMeanField` of `mf` in `frame`."""
    general, out_g = to_frame(frame, mf.general)
    prior, out_p = to_frame(frame, mf.prior)
    ansatz = {k: to_frame(frame, v) for k, v in mf.ansatz.items()}
    return FrameMeanField(
        general=general,
        prior=prior,
        ansatz={k: v[0] for k, v in ansatz.items()},
        outside={"general": out_g, "prior": out_p, **{k: v[1] for k, v in ansatz.items()}},
        general_sweeps=mf.general_sweeps,
        ansatz_sweeps=mf.ansatz_sweeps,
        distance=mf.distance,
        gamma=mf.gamma,
        alpha=mf.alpha,
        commutator=mf.commutator,
    )


@dataclass(frozen=True)
class Analysis:
    """Everything the notebook shows of one setting, small enough to hold for all of them:
    the reduction, section 1's errors, section 2's tuning per chain (last sample and prior),
    the data spectra (section 4), the mean field in the frame, the agreement of the samples'
    kernel and outputs with it (section 5) and with each ansatz (section 6), and the chains'
    eigenvectors against the mean field's (sections 3 and 5)."""

    setting: VariantSetting
    reduction: Reduction
    errors: ErrorSummary
    tuning: list[ChainTuning]
    tuning_prior: list[ChainTuning]
    spectra: ld.DataSpectra
    meanfield: FrameMeanField
    agreement: KernelAgreement
    predictor: RelativeDistance
    modes: ChainModes
    agreement_ansatz: dict[str, KernelAgreement]


def analyse(
    setting: VariantSetting,
    rtol: float = 0.1,
    n_bins: int = 10,
    n_shuffles: int = 5,
    n_held_out: int = N_HELD_OUT,
    device: str = "cpu",
) -> Analysis:
    """`Analysis` of a done setting: `rtol` the relative gap below which eigenvalues form one
    span (`span_groups`), `n_bins` and `n_shuffles` those of the MI, `n_held_out` the held-out
    points of the errors and the tuning, `device` where the samples are reduced."""
    red = setting_reduction(setting, device)
    data = setting_data(setting, n_held_out)
    mf = setting_meanfield(setting)
    kw = {"n_bins": n_bins, "n_shuffles": n_shuffles}
    return Analysis(
        setting=setting,
        reduction=red,
        errors=error_summary(red, data),
        tuning=setting_tuning(red, data.test, "last", **kw),
        tuning_prior=setting_tuning(red, data.test, "init", **kw),
        spectra=ld.data_spectra(data.train.x, data.train.y, eps=_frame_eps(setting.cfg)),
        meanfield=meanfield_in_frame(mf, red.frame),
        agreement=kernel_agreement(red, mf.general, mf.prior, rtol),
        predictor=predictor_agreement(red, mf.predictor),
        modes=chain_modes(red, mf.general, rtol),
        agreement_ansatz={
            k: kernel_agreement(red, phi, mf.prior, rtol) for k, phi in mf.ansatz.items()
        },
    )


def summary_row(a: Analysis) -> dict[str, float | int | str | bool | None]:
    """The headline numbers of one setting, flat (the notebook's summary table and, through the
    executed notebook, the results CSV): sizes, section 1's errors and verdict, section 2's
    corrected MIR, axis alignment and MI-overlap contrast (samples and prior), section 4's
    commutator, section 5's agreement (each distance as raw, noise, debiased d² ± SE, z and its
    interval) and section 6's ansatz distances and sweeps."""
    e, mf = a.errors, a.meanfield
    post, prior = tuning_summary(a.tuning), tuning_summary(a.tuning_prior)
    s = a.setting
    xx, yy = mf.distance["xx"], mf.distance["yy"]
    return {
        "regime": s.regime,
        "task": s.task,
        "index": s.index,
        "N": s.N,
        "P": s.P,
        "D": s.D_in,
        "gamma": mf.gamma,
        "alpha": mf.alpha,
        "single_test_mse": float(e.single_test.mean()),
        "post_test_mse": e.post_test,
        "post_test_mse_se": e.post_test_se,
        "train_mean_predictor_test_mse": e.baseline.mean_test,
        "zero_predictor_test_mse": e.baseline.zero_test,
        "margin_se": e.margin_se,
        "solved": e.solved,
        "mir_corrected": post.mean["mir_corrected"],
        "mir_corrected_se": post.se["mir_corrected"],
        "mir_corrected_prior": prior.mean["mir_corrected"],
        "mir_corrected_prior_se": prior.se["mir_corrected"],
        "alignment": post.mean["alignment"],
        "alignment_prior": prior.mean["alignment"],
        "mi_contrast": post.mean["mi_contrast"],
        "mi_contrast_prior": prior.mean["mi_contrast"],
        "commutator": mf.commutator,
        "mf_sweeps": mf.general_sweeps,
        "ansatz_xx_sweeps": mf.ansatz_sweeps["xx"],
        "ansatz_yy_sweeps": mf.ansatz_sweeps["yy"],
        **_distance_columns("phi", a.agreement.distance),
        "phi_of_learned": a.agreement.of_learned,
        "trace": a.agreement.trace[0],
        "trace_se": a.agreement.trace[1],
        "trace_mf": a.agreement.trace_target,
        "trace_prior": a.agreement.trace_prior,
        "trace_z": a.agreement.trace_z,
        **_distance_columns("outputs", a.predictor),
        "ansatz_xx": float(xx.kernel.max()),
        "ansatz_yy": float(yy.kernel.max()),
        "ansatz_xx_of_learned": float(np.nanmax(xx.of_learned)),
        "ansatz_xx_predictor": xx.predictor,
        **_distance_columns("samples_vs_ansatz_xx", a.agreement_ansatz["xx"].distance),
    }


def _distance_columns(name: str, d: RelativeDistance) -> dict[str, float]:
    lo, hi = d.interval
    return {
        f"{name}_raw": d.raw,
        f"{name}_noise": d.noise,
        f"{name}_sq": d.sq,
        f"{name}_sq_se": d.sq_se,
        f"{name}_z": d.z,
        f"{name}": d.estimate,
        f"{name}_lo": lo,
        f"{name}_hi": hi,
    }


# The MIME type of the summary rows in the executed notebook's summary cell.
SUMMARY_MIME = "application/json"


def summary_json(rows: Sequence[dict]) -> dict:
    """The summary rows as JSON, {"rows": [...]}, a non-finite float as None (JSON has no NaN).
    The notebook displays it, so the results CSV is read from the very numbers it shows."""

    def clean(v):
        return None if isinstance(v, float) and not math.isfinite(v) else v

    return {"rows": [{k: clean(v) for k, v in r.items()} for r in rows]}


def summary_rows_of_notebook(nb) -> list[dict]:
    """The summary rows of an executed linear-variants notebook (an nbformat node): the
    SUMMARY_MIME output of its one cell that has one. ValueError unless exactly one does."""
    found = [
        out["data"][SUMMARY_MIME]["rows"]
        for cell in nb.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if SUMMARY_MIME in out.get("data", {})
    ]
    if not found:
        raise ValueError(
            "the notebook has no summary output: tracked notebooks are output-free, so read an "
            "executed copy (build one with notebooks/build_linear_variants.py ROOT --out PATH; "
            "the PI's runs are kept in tmp/notebooks_executed/linear_variants_<regime>.*.ipynb)"
        )
    if len(found) != 1:
        raise ValueError(f"expected one summary output ({SUMMARY_MIME}), found {len(found)}")
    return [dict(r) for r in found[0]]
