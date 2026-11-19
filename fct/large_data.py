"""Analysis functions for large-data SGLD runs of single-hidden-layer nets: invariant observables
of a sample, the order parameter Phi and its scaling with the width N, and the spectra of the
teacher's data.

Raw weights are not identifiable (hidden-unit permutations and sign flips leave the posterior
unchanged), so mixing is judged on invariant observables (`observables`), whose values over
chains and samples go to the diagnostics of `fct.mixing`. The network functions work in torch,
batched over an `EnsembleMLP`'s member axis; the summaries and spectra in float64 numpy.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats
from torch import Tensor

from fct.activations import Activation
from fct.mixing import as_float64
from fct.model import MLP, EnsembleMLP, Net
from fct.train import LossCoefficients, compute_loss

# --- order parameter and observables --------------------------------------------------------


def _check_net(net: Net) -> None:
    if not isinstance(net, MLP | EnsembleMLP):
        raise TypeError(f"net must be an MLP or EnsembleMLP, got {type(net).__name__}")
    if net.L != 1:
        raise ValueError(
            f"the order parameter is defined here for single-hidden-layer nets (L = 1), got "
            f"L = {net.L}"
        )


def _check_inputs(X: Tensor, D_in: int, name: str) -> None:
    if not isinstance(X, Tensor) or X.ndim != 2 or X.shape[1] != D_in:
        shape = tuple(X.shape) if hasattr(X, "shape") else type(X).__name__
        raise ValueError(f"{name} must be a tensor of shape (P, D_in={D_in}), got {shape}")


# fct.large_data_view caches what this computes: bump OBSERVABLE_DEFINITION there when a change
# to it alters a value (tests/test_large_data_view.py pins a hash of its source and fails first).
def hidden_features(net_or_weights: Net | Mapping[str, Tensor], X: Tensor, phi=None) -> Tensor:
    """phi(h) (..., P, N), the hidden layer's post-activations on inputs X (P, D_in), with
    h_i^mu = sum_d U_id x_d^mu / sqrt(D_in) (`order_parameter` for the arguments)."""
    if isinstance(net_or_weights, Mapping):
        if phi is None:
            raise ValueError("phi (the activation) is required when weights are given, not a net")
        extra = sorted(set(net_or_weights) - {"U", "V"})
        if extra:
            raise ValueError(f"weights must be those of an L = 1 net (U, V); got also {extra}")
        if "U" not in net_or_weights:
            raise ValueError("weights must contain 'U' (..., N, D_in)")
        U = net_or_weights["U"]
        _check_inputs(X, U.shape[-1], "X")
        return phi(torch.einsum("...id, pd -> ...pi", U, X) / math.sqrt(U.shape[-1]))
    if phi is not None:
        raise ValueError("phi must be None for a net, which carries its own activation")
    _check_net(net_or_weights)
    _check_inputs(X, net_or_weights.D_in, "X")
    H, _ = net_or_weights(X)
    return net_or_weights.phi(H[..., 0, :])


# fct.large_data_view caches what this computes: bump OBSERVABLE_DEFINITION there when a change
# to it alters a value (tests/test_large_data_view.py pins a hash of its source and fails first).
def order_parameter(
    net_or_weights: Net | Mapping[str, Tensor], X: Tensor, phi: Activation | None = None
) -> Tensor:
    """Phi (..., P, P) of a single-hidden-layer net on inputs X (P, D_in):

        Phi^{mu nu} = (1/N) sum_{i=1}^N phi_i^mu phi_i^nu,   phi_i^mu = phi(h_i^mu),

    h the hidden pre-activations. `net_or_weights` is an `MLP` (L = 1), an `EnsembleMLP` (one
    Phi per member, leading axis B) or a mapping holding the effective weight "U" (..., N, D_in),
    with `phi` the activation (only for a mapping). It forms the P x P matrix: for large P use
    `observables`, which reads the summaries off the (P, N) features instead."""
    F = hidden_features(net_or_weights, X, phi)
    return F @ F.transpose(-1, -2) / F.shape[-1]


@dataclass(frozen=True)
class ObservableInputs:
    """The data every sample's observables are measured on, fixed across samples: the train
    set x (P, D_in), y (P, D_out); held-out inputs x_test (P_test, D_in); u (P, k) orthonormal
    directions in sample space (the top left singular vectors of x); the number of top
    eigenvalues of Phi to keep; and the loss's coefficients (`fct.train.loss_coefficients`)
    with its weight penalty (None: the net's own `weight_l2`)."""

    x: Tensor
    y: Tensor
    x_test: Tensor
    u: Tensor
    n_eigs: int
    coefficients: LossCoefficients
    weight_penalty: Callable[[Net], Tensor] | None = None

    def __post_init__(self):
        for name in ("x", "y", "x_test", "u"):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.ndim != 2:
                raise ValueError(f"{name} must be a 2-d tensor, got {value!r:.80}")
        P, D_in = self.x.shape
        if self.y.shape[0] != P:
            raise ValueError(f"y must have P = {P} rows like x, got shape {tuple(self.y.shape)}")
        if self.x_test.shape[1] != D_in:
            raise ValueError(
                f"x_test must have D_in = {D_in} columns like x, got {tuple(self.x_test.shape)}"
            )
        if self.u.shape[0] != P:
            raise ValueError(f"u must have P = {P} rows like x, got {tuple(self.u.shape)}")
        if self.n_eigs < 1:
            raise ValueError(f"n_eigs must be >= 1, got {self.n_eigs}")
        if not isinstance(self.coefficients, LossCoefficients):
            raise TypeError(f"coefficients must be LossCoefficients, got {self.coefficients!r}")


def observable_inputs(
    x: Tensor,
    y: Tensor,
    x_test: Tensor,
    coefficients: LossCoefficients,
    n_dirs: int = 3,
    n_eigs: int = 3,
    weight_penalty: Callable[[Net], Tensor] | None = None,
) -> ObservableInputs:
    """`ObservableInputs` with u the top `n_dirs` left singular vectors of x (thin SVD), the
    sample-space directions along which `observables` projects Phi."""
    if not isinstance(x, Tensor) or x.ndim != 2:
        raise ValueError(f"x must be a 2-d tensor (P, D_in), got {x!r:.80}")
    if not 1 <= n_dirs <= min(x.shape):
        raise ValueError(f"n_dirs must be in 1..min(P, D_in) = {min(x.shape)}, got {n_dirs}")
    u = torch.linalg.svd(x, full_matrices=False)[0][:, :n_dirs]
    return ObservableInputs(x, y, x_test, u, n_eigs, coefficients, weight_penalty)


def as_net(sample: Net | Mapping[str, Tensor], template: Net | None = None) -> Net:
    """`sample` as a net: a net is returned as it is; a state dict is loaded (strictly) into a
    deep copy of `template`, which supplies the sizes, activation and whitening and is left
    untouched."""
    if isinstance(sample, MLP | EnsembleMLP):
        return sample
    if not isinstance(sample, Mapping):
        raise TypeError(f"sample must be a net or its state dict, got {type(sample).__name__}")
    if template is None:
        raise ValueError("a state-dict sample needs a template net to load it into")
    net = copy.deepcopy(template)
    net.load_state_dict(sample, strict=True)
    return net


# fct.large_data_view caches what this computes: bump OBSERVABLE_DEFINITION there when a change
# to it alters a value (tests/test_large_data_view.py pins a hash of its source and fails first).
def observables(
    sample: Net | Mapping[str, Tensor], inputs: ObservableInputs, template: Net | None = None
) -> dict[str, Tensor]:
    """The permutation- and sign-invariant observables of one sample (a net or its state dict,
    loaded into `template`), each with a leading member axis for an `EnsembleMLP`:

    - "loss", "mse": the train loss and MSE (`fct.train.compute_loss` on inputs.x, inputs.y);
    - "f_test" (P_test D_out,): the outputs on inputs.x_test, flattened;
    - "phi_trace": tr(Phi) / P;
    - "phi_top_eigs" (n_eigs,): the largest eigenvalues of Phi, descending;
    - "phi_proj" (k,): u_k^T Phi u_k for the directions u_k = inputs.u[:, k].

    Phi = F F^T / N for the features F = phi(h) (P, N) on inputs.x, but it is never formed:
    tr(Phi) = |F|_F^2 / N, the nonzero eigenvalues of Phi are the squared singular values of
    F / sqrt(N), and u^T Phi u = |F^T u|^2 / N, so the cost is O(P N min(P, N)) and the memory
    O(P N), not O(P^2) per member."""
    net = as_net(sample, template)
    _check_net(net)
    if inputs.x.shape[1] != net.D_in:
        raise ValueError(f"inputs: x has D_in = {inputs.x.shape[1]} but the net takes {net.D_in}")
    P, N = inputs.x.shape[0], net.N
    if inputs.n_eigs > min(P, N):
        raise ValueError(f"inputs: n_eigs = {inputs.n_eigs} exceeds min(P, N) = {min(P, N)}")
    with torch.no_grad():
        _, parts = compute_loss(net, inputs.x, inputs.y, inputs.coefficients, inputs.weight_penalty)
        F = hidden_features(net, inputs.x)
        f_test = net(inputs.x_test)[1].flatten(start_dim=net.member_axes)
        eigs = torch.linalg.svdvals(F)[..., : inputs.n_eigs].square() / N
        proj = (inputs.u.T @ F).square().sum(-1) / N
    return {
        "loss": parts["loss"],
        "mse": parts["mse"],
        "f_test": f_test,
        "phi_trace": F.square().sum((-2, -1)) / (N * P),
        "phi_top_eigs": eigs,
        "phi_proj": proj,
    }


# --- Phi across settings --------------------------------------------------------------------


# Statistics of `phi_summary` that are positive by construction, so a log-log slope against N
# is meaningful; the others change sign and are compared with 0 on a linear scale.
POSITIVE_STATISTICS = ("diag_mean", "diag_std", "offdiag_std", "fro_over_P", "lambda_max_over_P")
SIGNED_STATISTICS = ("offdiag_mean",)


# fct.large_data_view caches what this computes: bump OBSERVABLE_DEFINITION there when a change
# to it alters a value (tests/test_large_data_view.py pins a hash of its source and fails first).
def phi_summary(phi) -> dict[str, np.ndarray]:
    """Summary statistics of each order parameter Phi (..., P, P), each of shape (...):

    - diag_mean, diag_std: mean and standard deviation (ddof 0) of the P diagonal entries;
      diag_mean = tr(Phi) / P;
    - offdiag_mean, offdiag_std: the same over the P (P - 1) off-diagonal entries;
    - fro_over_P = ||Phi||_F / P (the root-mean-square entry);
    - lambda_max_over_P = lambda_max(Phi) / P.

    O(1) entries give O(1) values of all of them except lambda_max / P, which is O(1) only when
    Phi has an O(1) mean (rank-one) part. offdiag_mean can have either sign
    (`SIGNED_STATISTICS`); the rest are positive for a nonzero Phi (`POSITIVE_STATISTICS`)."""
    arr = as_float64(phi, "phi", tuple(range(2, 8)))
    P = arr.shape[-1]
    if arr.shape[-2] != P:
        raise ValueError(f"phi must be square in its last two axes, got shape {arr.shape}")
    if not np.allclose(arr, np.swapaxes(arr, -1, -2)):
        raise ValueError("phi must be symmetric")
    diag = np.diagonal(arr, axis1=-2, axis2=-1)
    off = arr[..., ~np.eye(P, dtype=bool)]
    return {
        "diag_mean": diag.mean(-1),
        "diag_std": diag.std(-1),
        "offdiag_mean": off.mean(-1),
        "offdiag_std": off.std(-1),
        "fro_over_P": np.linalg.norm(arr, axis=(-2, -1)) / P,
        "lambda_max_over_P": np.linalg.eigvalsh(arr)[..., -1] / P,
    }


# fct.large_data_view caches what this computes: bump OBSERVABLE_DEFINITION there when a change
# to it alters a value (tests/test_large_data_view.py pins a hash of its source and fails first).
def phi_summary_from_features(F) -> dict[str, np.ndarray]:
    """`phi_summary` of Phi = F F^T / N from the features F (..., P, N), each of shape (...),
    without forming the P x P matrix. With d_i = |F_i|^2 / N the diagonal, S1 = |F^T 1|^2 / N
    the sum of all entries and ||Phi||_F^2 = ||F^T F||_F^2 / N^2 (equal for F F^T):

        diag_mean, diag_std     from d;
        offdiag_mean            (S1 - sum d) / (P (P - 1));
        offdiag_std             sqrt((||Phi||_F^2 - sum d^2) / (P (P - 1)) - offdiag_mean^2);
        fro_over_P              ||Phi||_F / P;
        lambda_max_over_P       lambda_max(F^T F) / (N P), the top eigenvalue of the smaller of
                                the two Gram matrices F F^T (P x P) and F^T F (N x N).

    Only that smaller Gram matrix is formed, so the memory is O(min(P, N)^2) per member and the
    work O(P N min(P, N)). The off-diagonal variance is a difference of sums of squares, so its relative
    error is about eps (mean^2 + var) / var, mean and var those of the off-diagonal entries
    (about sqrt(eps) times the rms entry for the standard deviation when var is 0, 1e-8 in
    float64); the other statistics are exact to round-off.
    P >= 2 needed."""
    arr = as_float64(F, "F", tuple(range(2, 8)))
    P, N = arr.shape[-2:]
    if P < 2:
        raise ValueError(f"F must have P >= 2 rows for off-diagonal entries, got shape {arr.shape}")
    diag = np.einsum("...pn,...pn->...p", arr, arr) / N
    total = np.square(arr.sum(axis=-2)).sum(axis=-1) / N  # |F^T 1|^2 / N
    gram = arr @ np.swapaxes(arr, -1, -2) if P <= N else np.swapaxes(arr, -1, -2) @ arr
    fro_sq = np.square(gram).sum(axis=(-2, -1)) / N**2
    n_off = P * (P - 1)
    off_mean = (total - diag.sum(-1)) / n_off
    off_sq = np.maximum(fro_sq - np.square(diag).sum(-1), 0.0) / n_off
    return {
        "diag_mean": diag.mean(-1),
        "diag_std": diag.std(-1),
        "offdiag_mean": off_mean,
        "offdiag_std": np.sqrt(np.maximum(off_sq - off_mean**2, 0.0)),
        "fro_over_P": np.sqrt(fro_sq) / P,
        "lambda_max_over_P": np.linalg.eigvalsh(gram)[..., -1] / (N * P),
    }


def loglog_slope(x, y, y_se=None, scale_by_misfit: bool = False) -> tuple[float, float]:
    """The slope b of the straight-line fit log y = a + b log x, and its standard error.

    Unweighted (y_se None), ordinary least squares with

        se(b) = sqrt( sum_i r_i^2 / (n - 2) / sum_i (log x_i - mean log x)^2 ),

    r_i the residuals: the scatter about the line, with n - 2 degrees of freedom (few, for a
    handful of widths), measures the error; any sampling error of the y_i enters only through
    that scatter. Weighted (y_se the standard errors of the y_i), weights
    w_i = (y_i / y_se_i)^2, the inverse variances of log y_i to first order, and

        se(b) = 1 / sqrt( sum_i w_i (log x_i - xbar_w)^2 ),   xbar_w the weighted mean,

    which takes the given SEs as the whole error: misfit of the power law (finite-size
    corrections) is not in it. With `scale_by_misfit` that SE is multiplied by
    sqrt(max(1, chi2 / (n - 2))), chi2 = sum_i w_i (log y_i - a - b log x_i)^2 the weighted
    misfit: scatter about the line beyond what the SEs allow (variation between the y_i that
    is not their sampling error, such as one dataset per width) widens the SE, and none leaves
    it as it was. b about 0 within its SE says y is O(1) in x. Needs n >= 3 positive points."""
    xs, ys = as_float64(x, "x", (1,)), as_float64(y, "y", (1,))
    if xs.shape != ys.shape:
        raise ValueError(f"x and y must have the same length, got {xs.size} and {ys.size}")
    if xs.size < 3:
        raise ValueError(f"the slope's standard error needs >= 3 points, got {xs.size}")
    for name, v in (("x", xs), ("y", ys)):
        if np.any(v <= 0):
            raise ValueError(f"{name} must be positive for a log-log fit, got {v.tolist()}")
    lx, ly = np.log(xs), np.log(ys)
    if y_se is None:
        dx = lx - lx.mean()
        slope = float(dx @ (ly - ly.mean()) / (dx @ dx))
        resid = ly - ly.mean() - slope * dx
        return slope, float(math.sqrt(resid @ resid / (xs.size - 2) / (dx @ dx)))
    se = as_float64(y_se, "y_se", (1,))
    if se.shape != ys.shape or np.any(se <= 0):
        raise ValueError(f"y_se must be {ys.size} positive standard errors, got {se.tolist()}")
    w = (ys / se) ** 2
    dx = lx - np.average(lx, weights=w)
    slope = float(np.sum(w * dx * ly) / np.sum(w * dx**2))
    se_slope = 1 / math.sqrt(np.sum(w * dx**2))
    if scale_by_misfit:
        resid = ly - np.average(ly, weights=w) - slope * dx
        se_slope *= math.sqrt(max(1.0, float(np.sum(w * resid**2)) / (xs.size - 2)))
    return slope, float(se_slope)


@dataclass(frozen=True)
class PhiScaling:
    N: np.ndarray  # (n_settings,) widths
    values: dict[str, np.ndarray]  # `phi_summary` name -> (n_settings,), mean over samples
    # name -> (n_settings,) SE of that mean over chains; NaN for one chain
    ses: dict[str, np.ndarray]
    slopes: dict[str, tuple[float, float]]  # positive statistic -> (slope, se) against log N
    t_quantile: float  # Student t, 0.975, n - 2 degrees of freedom (3.18 for 5 widths)
    slope_intervals: dict[str, tuple[float, float]]  # positive statistic -> 95% interval


def _scaling(
    widths: np.ndarray, summaries: Sequence[Mapping[str, np.ndarray]], weighted: bool, what: str
) -> PhiScaling:
    if len(summaries) != widths.size:
        raise ValueError(
            f"{what} must hold one summary per width: {len(summaries)} for {widths.size} widths"
        )
    names = list(summaries[0])
    values = {name: np.array([s[name].mean() for s in summaries]) for name in names}
    ses = {name: np.array([_se_of_mean(s[name]) for s in summaries]) for name in names}
    if weighted and any(np.isnan(ses[name]).any() for name in POSITIVE_STATISTICS):
        raise ValueError(f"{what}: a weighted fit needs >= 2 chains at every width")
    slopes = {
        name: loglog_slope(widths, values[name], ses[name] if weighted else None, weighted)
        for name in POSITIVE_STATISTICS
    }
    # n - 2 degrees of freedom: the unweighted SE is the scatter about the line with that many;
    # the weighted one is scaled by the misfit (`loglog_slope`), which is also that scatter.
    t = float(stats.t.ppf(0.975, widths.size - 2))
    intervals = {name: (b - t * se, b + t * se) for name, (b, se) in slopes.items()}
    return PhiScaling(widths, values, ses, slopes, t, intervals)


def phi_across_settings(N: Sequence[float], phis: Sequence, weighted: bool = False) -> PhiScaling:
    """The `phi_summary` statistics of Phi at several widths N (with nu = P/N and alpha = P/D
    fixed, so P differs between settings), and how they scale with N.

    Each setting's Phi (..., P, P) may carry leading axes, the first of them over independent
    chains (ensemble members), any others over samples in time. Each statistic is averaged over
    all of them, with the standard error of that mean taken over the chains: std (ddof 1) of
    the chain means / sqrt(B). Samples within a chain are autocorrelated, so they are not
    pooled as independent draws. NaN for a single chain, which a bare (P, P) Phi is.

    Only the `POSITIVE_STATISTICS` get a log-log slope (`loglog_slope`); a slope of about 0
    within its SE means O(1). `slope_intervals` are 95% intervals, slope +- t se with t the
    Student quantile for n - 2 degrees of freedom (`t_quantile`: 3.18 for 5 widths; the normal
    1.96 would cover 0.89 or less). The `SIGNED_STATISTICS` (offdiag_mean) can cross zero,
    where a log-log slope fits noise: judge them on a linear scale, by values against ses.

    Unweighted (the default), the slope SE is the scatter about the line, n - 2 degrees of
    freedom, and ignores the per-width SEs. `weighted` fits with them (ValueError if a width
    has a single chain), and scales the slope SE by sqrt(max(1, reduced chi2)): the chain SEs
    have only B - 1 degrees of freedom and cover only the variation between chains, not that
    between widths (each width has its own dataset), so alone they give intervals that cover
    far too rarely (0.66 at 1% dataset variation, 0.31 at 3%, for B = 8 and 5 widths); the
    misfit supplies what they leave out."""
    widths = as_float64(N, "N", (1,))
    if len(phis) != widths.size:
        raise ValueError(f"phis must hold one Phi per width: {len(phis)} for {widths.size} widths")
    return _scaling(widths, [phi_summary(phi) for phi in phis], weighted, "phis")


def phi_scaling_from_summaries(
    N: Sequence[float], summaries: Sequence[Mapping[str, np.ndarray]], weighted: bool = False
) -> PhiScaling:
    """`phi_across_settings` from the `phi_summary` of each width's Phi instead of Phi itself,
    for Phi too large to keep for every sample: each width's summary maps every statistic to
    an array (B, ...) over that width's chains and their samples, averaged and slope-fitted as
    there (the SE is over the B chains: `_se_of_mean`)."""
    return _scaling(as_float64(N, "N", (1,)), summaries, weighted, "summaries")


def _se_of_mean(samples: np.ndarray) -> float:
    """The standard error of the mean over the independent chains of `samples` (B, ...): the
    std (ddof 1) of the B chain means over sqrt(B), NaN for one chain (a leading axis of 1, or
    a 0-d value: no spread to estimate, a documented NaN, not an error). Entries within a chain (samples in time) may be
    autocorrelated, which the chain means absorb: pooling all B S entries as independent would
    understate the SE by about sqrt(tau_int) (0.23 times the true one at tau_int = 19)."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[0] < 2:  # a bare number is one chain
        return math.nan
    means = arr.reshape(arr.shape[0], -1).mean(axis=1)
    return float(means.std(ddof=1) / math.sqrt(arr.shape[0]))


# --- data spectra ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataSpectra:
    sv_x: np.ndarray  # (min(P, D_x),) singular values of X, descending
    sv_y: np.ndarray  # (min(P, D_y),) singular values of Y, descending
    commutator_eigs: np.ndarray  # (m,) |eigenvalues| of C on its support, zeros included
    commutator_size: float  # ||C||_F / (||XX^T||_F ||YY^T||_F)


def _column_space(
    A: np.ndarray, eps: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(U_r, s_r, s): the left singular vectors and values of A above the rank tolerance
    max(shape) eps s_max (eps the float64 machine epsilon by default), and all thin singular
    values s."""
    eps = np.finfo(np.float64).eps if eps is None else eps
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    keep = s > max(A.shape) * eps * s[0]
    return U[:, keep], s[keep], s


def data_spectra(X, Y, eps: float | None = None) -> DataSpectra:
    """The singular values of the data X (P, D_x) and targets Y (P, D_y), and the commutator

        C = [XX^T, YY^T] = XX^T YY^T - YY^T XX^T   (P x P),

    which vanishes exactly when the two sample-space Gram matrices share an eigenbasis. C is
    real antisymmetric, so its eigenvalues are +-i omega; `commutator_eigs` are the m
    magnitudes omega of the eigenvalues on C's support span(U_x, U_y), descending, zeros
    included (they come in pairs, and an odd m has at least one zero); the other P - m
    eigenvalues are structurally zero and left out. Its normalised size is ||C||_F / (||XX^T||_F ||YY^T||_F).

    No P x P matrix is formed. With thin SVDs X = U_x S_x V_x^T, Y = U_y S_y V_y^T (only the
    singular values above the rank tolerance, rank K for a K-latent teacher), Q (P, m),
    m <= rank X + rank Y, an orthonormal basis of span(U_x, U_y) and M_x = Q^T U_x S_x,
    M_y = Q^T U_y S_y:

        XX^T = Q a Q^T,  a = M_x M_x^T;   YY^T = Q b Q^T,  b = M_y M_y^T;   C = Q (ab - ba) Q^T,

    so C's nonzero eigenvalues are those of the m x m matrix c = ab - ba, ||C||_F = ||c||_F,
    and ||XX^T||_F = sqrt(sum s_x^4). c is normal, so its eigenvalue magnitudes are its
    singular values. The cost is that of the thin SVDs, O(P D^2).

    `eps` is the machine epsilon in the rank tolerance (default float64's): pass that of the
    dtype the data were generated in when they were cast up afterwards, since their round-off
    is then about that eps, not float64's, and would otherwise count as rank."""
    Xa = as_float64(X, "X", (2,))
    Ya = as_float64(Y, "Y", (2,))
    if Ya.shape[0] != Xa.shape[0]:
        raise ValueError(f"Y must have P = {Xa.shape[0]} rows like X, got shape {Ya.shape}")
    for name, A in (("X", Xa), ("Y", Ya)):
        if not np.any(A):
            raise ValueError(f"{name} is zero, so the commutator's normalised size is undefined")
    U_x, s_x, sv_x = _column_space(Xa, eps)
    U_y, s_y, sv_y = _column_space(Ya, eps)
    Q, _, _ = _column_space(np.concatenate([U_x, U_y], axis=1))
    M_x, M_y = Q.T @ (U_x * s_x), Q.T @ (U_y * s_y)
    a, b = M_x @ M_x.T, M_y @ M_y.T
    c = a @ b - b @ a
    size = np.linalg.norm(c) / (math.sqrt(np.sum(s_x**4)) * math.sqrt(np.sum(s_y**4)))
    return DataSpectra(
        sv_x=sv_x,
        sv_y=sv_y,
        commutator_eigs=np.linalg.svd(c, compute_uv=False),
        commutator_size=float(size),
    )
