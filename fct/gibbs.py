"""An exact Gibbs sampler of the posterior exp(-beta L) of the one-hidden-layer linear network.

The network and its law are those SGLD samples (`fct.model.MLP` with L = 1, phi = id, and
`fct.train.compute_loss`; the latex note linear_meanfield_iteration.tex, sec:spatial):

    H = X W^T / sqrt(m)              (P, N) hidden pre-activations, W (N, m) input -> hidden
    Z = (c / N) H V                  (P, n) outputs, V (N, n) hidden -> output, c the readout gain
    beta L = (a / 2) |Y - Z|_F^2 + (lambda / 2) (|xi_W|^2 + |xi_V|^2),   a = beta N / (P n)

with lambda = weight_lambda. The first term is beta times 0.5 N mse, mse the mean over the P n
entries. The prior is written in the coordinates xi in which it is white,

    W = A_h xi_W A_in,   V = A_h xi_V A_out,   xi iid N(0, 1 / lambda),

so Cov(vec W) = (A_h^2 (x) A_in^2) / lambda, the layer's K^post (x) K^pre / weight_lambda. The
square roots A are the hidden, input and output populations' `S` under the whitened
parametrisation (whose net trains xi) and `S_floored` under the penalty (whose prior
N(0, M^{-1}) has the floored kernel M^{-1} = S_floored^2; its net trains W itself, and W and V
are the same random variables either way). A singular S (round-off eigenvalues of a smooth
kernel) is no problem: xi stays white and full rank, and the null directions of A simply do
not reach W.

Both conditionals are Gaussian, because beta L is quadratic in either layer with the other fixed.
Write Xt = X A_in / sqrt(m) (P, m) and K_h = A_h A_h (N, N).

xi_W given xi_V. Z = Xt xi_W^T G with G = (c / N) K_h xi_V A_out (N, n), so

    precision  lambda I + a (G G^T) (x) (Xt^T Xt)       (xi -> lambda xi + a G G^T xi Xt^T Xt)
    linear     b_W = a G Y^T Xt                         (N, m); mean = precision^{-1} b_W

xi_V given xi_W. Z = F xi_V A_out with F = (c / N) H A_h = Xt J^T, J = (c / N) K_h xi_W (N, m),
so F^T F = J (Xt^T Xt) J^T and

    precision  lambda I + a (F^T F) (x) A_out^2
    linear     b_V = a F^T Y A_out = a J (Xt^T Y) A_out  (N, n)

Each precision is lambda I + a (Q_a diag(f_a) Q_a^T) (x) (Q_b diag(f_b) Q_b^T), where the right
factor (m x m or n x n) is fixed and diagonalised once, and the left one (N x N) has rank at most
n (W given V) or m (V given W): Q_a (N, r) comes from a thin QR of G or J and an r x r
eigendecomposition. On the span of Q_a (x) Q_b the precision is diagonal, lambda + a f_a f_b;
off it, it is lambda and the linear term vanishes (b lies in the span of G or J), so the draw is

    xi = E / sqrt(lambda)
         + Q_a [ (Q_a^T b Q_b) / prec + (Q_a^T E Q_b) (prec^{-1/2} - lambda^{-1/2}) ] Q_b^T

with one standard normal E of xi's shape: exact, with no N x N factorisation. A sweep draws W then
V; C chains run as one batch (leading axis), independently.

The tuning-map spectra are those of `fct.spectrum.mode_spectra` (which the spectrum monitor
records, `fct.monitor.spectrum_record`), formed without the (C, P, N) activity: the maps are
t = (U^T Xt) (A_h xi_W)^T, and the null row is the residual's power through the m x m Gram
matrix of (I - U U^T) Xt, by Parseval over the P - K null directions.

Monte Carlo error. Chains are the independent units: a statistic's SE is the bootstrap over chains
of the per-chain time averages (`chain_estimate`). The integrated autocorrelation time of each
statistic of the chain-mean spectrum, per sweep, is reported beside it, with the SE it implies.

Pure functions on tensors with explicit torch.Generator seeds; `problem_from_config` reads a
config and its in-memory dataset. No file I/O.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import torch
from torch import Tensor

from fct.config import Config, refuse_bias, refuse_online
from fct.model import readout_gain
from fct.spatial import build_spaces, floored_whitening_factors, whitening_factors
from fct.spectrum import bootstrap_members, latent_basis, record_sem
from fct.tasks import Dataset

F64, CPU = torch.float64, torch.device("cpu")
# Bootstrap resamples of a chain estimate: the resampling error of an SE is 1 / sqrt(2 N_BOOT) = 2%.
N_BOOT = 1000
# A prior square root must be symmetric to this, relative to its largest entry.
SYMMETRY_RTOL = 1e-10
# The fast thin QR's basis is accepted when max |Q^T Q - I| is below this; Householder QR reaches
# about 1e-15, so 1e-12 leaves the draws exact to well below any Monte Carlo error.
ORTHONORMAL_TOL = 1e-12


@dataclass(frozen=True, eq=False)
class GibbsProblem:
    """The posterior of one L = 1 linear network: data X (P, m), Y (P, n); the prior's square
    roots A_hidden (N, N), A_in (m, m), A_out (n, n) (W = A_hidden xi_W A_in, V = A_hidden xi_V
    A_out, xi ~ N(0, I / weight_lambda)); the inverse temperature beta (0: the prior alone); the
    readout gain c of Z = c V^T h / N. `whitened` records which parametrisation the square roots
    belong to (True: the net trains xi; False: the penalty's net trains W and V)."""

    X: Tensor
    Y: Tensor
    A_hidden: Tensor
    A_in: Tensor
    A_out: Tensor
    beta: float
    weight_lambda: float
    readout_gain: float = 1.0
    whitened: bool = True

    def __post_init__(self) -> None:
        P, m = _shape2("X", self.X)
        P_y, n = _shape2("Y", self.Y)
        if P_y != P:
            raise ValueError(f"X has {P} rows but Y has {P_y}")
        for name, A, size in (("A_in", self.A_in, m), ("A_out", self.A_out, n)):
            _check_square_root(name, A, size)
        _check_square_root("A_hidden", self.A_hidden, None)
        if not (self.beta >= 0 and math.isfinite(self.beta)):
            raise ValueError(
                f"beta must be finite and >= 0 (0 is the prior alone), got {self.beta}"
            )
        if not (0 < self.weight_lambda < math.inf):
            raise ValueError(f"weight_lambda must be positive and finite, got {self.weight_lambda}")
        if not (0 < self.readout_gain < math.inf):
            raise ValueError(
                f"the readout gain must be positive and finite, got {self.readout_gain}"
            )

    @property
    def N(self) -> int:
        return self.A_hidden.shape[0]

    def to(self, device: torch.device) -> GibbsProblem:
        """The same problem with every tensor float64 on `device`."""
        moved = {
            f.name: getattr(self, f.name).to(device, F64)
            for f in fields(self)
            if isinstance(getattr(self, f.name), Tensor)
        }
        return replace(self, **moved)


def _shape2(name: str, x: Tensor) -> tuple[int, int]:
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError(f"{name} must be a 2-d floating tensor, got {x.dtype} {tuple(x.shape)}")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} has non-finite entries")
    return x.shape[0], x.shape[1]


def _check_square_root(name: str, A: Tensor, size: int | None) -> None:
    rows, cols = _shape2(name, A)
    if rows != cols or (size is not None and rows != size):
        want = "square" if size is None else f"({size}, {size})"
        raise ValueError(f"{name} must be {want}, got {tuple(A.shape)}")
    # floored at the smallest normal float, so an all-zero A (symmetric) does not fail 0 > 0
    scale = max(float(A.abs().max()), sys.float_info.min)
    if float((A - A.T).abs().max()) > SYMMETRY_RTOL * scale:
        raise ValueError(f"{name} must be a symmetric square root of its kernel")


def problem_from_config(cfg: Config, dataset: Dataset) -> GibbsProblem:
    """The posterior a config's SGLD run samples: its data, its spatial prior's square roots
    (`S` whitened, `S_floored` under the penalty), beta, weight_lambda and readout gain. Raises
    for anything the sampler's derivation does not cover: L != 1, phi != id, a rate or negativity
    penalty, an optimiser other than SGLD (no temperature), no spatial prior, biases (net.bias),
    online learning (train.batch_size: the posterior is that of one fixed dataset)."""
    net, train = cfg.net, cfg.train
    refuse_bias(net, "the Gibbs sampler")
    refuse_online(train, "the Gibbs sampler")
    if net.L != 1:
        raise ValueError(f"the Gibbs sampler is for one hidden layer, got net.L = {net.L}")
    if net.phi != "id":
        raise ValueError(f"the Gibbs sampler needs a linear network (phi id), got {net.phi!r}")
    if train.rate_lambda != 0:
        raise ValueError(
            f"rate_lambda = {train.rate_lambda}: the rate penalty is not in the sampler's "
            "conditionals (they assume rate_lambda = 0)"
        )
    if train.neg_lambda != 0:
        raise ValueError(
            f"neg_lambda = {train.neg_lambda}: the negativity penalty is not in the sampler's "
            "conditionals (they assume neg_lambda = 0)"
        )
    if train.optimizer != "sgld":
        raise ValueError(f"the posterior exp(-beta L) is SGLD's; optimizer is {train.optimizer!r}")
    if cfg.spatial is None:
        raise ValueError("the Gibbs sampler reads the spatial prior; cfg.spatial is None")
    x, y = dataset.x.to(CPU, F64), dataset.y.to(CPU, F64)
    m, n = x.shape[1], y.shape[1]
    spaces = build_spaces(cfg.spatial, m=m, N=net.N, L=1, n_out=n)
    factors = (whitening_factors if cfg.is_whitened else floored_whitening_factors)(spaces)
    A_hidden, A_in = factors["U"]
    A_hidden_out, A_out = factors["V"]
    if not torch.equal(A_hidden, A_hidden_out):
        raise ValueError("the hidden population's square root differs between U and V")
    return GibbsProblem(
        X=x,
        Y=y,
        A_hidden=A_hidden.to(F64),
        A_in=A_in.to(F64),
        A_out=A_out.to(F64),
        beta=float(train.beta),
        weight_lambda=float(train.weight_lambda),
        readout_gain=readout_gain(net.readout, n),
        whitened=cfg.is_whitened,
    )


def monitor_frame(dataset: Dataset) -> Tensor:
    """(P, K) the latent frame the spectrum monitor projects onto (`fct.spectrum.latent_basis`)."""
    if dataset.factors is None:
        raise ValueError("the spectrum monitor's frame needs dataset.factors")
    return latent_basis(dataset.factors).U.to(F64)


# ------------------------------------------------------------------ the operators of a problem
class GibbsOperators(NamedTuple):
    """Everything a sweep needs, computed once per problem (`operators`)."""

    problem: GibbsProblem
    lam: float  # weight_lambda: the prior precision of xi
    a: float  # beta N / (P n): the data precision of each output entry
    scale: float  # c / N
    Xt: Tensor  # (P, m) X A_in / sqrt(m)
    K_h: Tensor  # (N, N) A_hidden^2
    XtXt: Tensor  # (m, m) Xt^T Xt
    s: Tensor  # (m,) eigenvalues of Xt^T Xt
    Q_x: Tensor  # (m, m) its eigenvectors
    YtXt: Tensor  # (n, m) Y^T Xt
    XtY: Tensor  # (m, n) Xt^T Y
    o: Tensor  # (n,) eigenvalues of A_out^2
    Q_o: Tensor  # (n, n) its eigenvectors


def operators(problem: GibbsProblem) -> GibbsOperators:
    """The fixed matrices and constants of `problem` that every sweep uses: the data precision
    a, the readout scale c / N, Xt, K_h and the eigendecompositions of Xt^T Xt and A_out^2,
    computed once so that a sweep does only the chain-dependent work."""
    p = problem
    P, m = p.X.shape
    n = p.Y.shape[1]
    Xt = p.X @ p.A_in / math.sqrt(m)
    XtXt = Xt.T @ Xt
    s, Q_x = torch.linalg.eigh(XtXt)
    o, Q_o = torch.linalg.eigh(p.A_out @ p.A_out)
    return GibbsOperators(
        problem=p,
        lam=p.weight_lambda,
        a=p.beta * p.N / (P * n),
        scale=p.readout_gain / p.N,
        Xt=Xt,
        K_h=p.A_hidden @ p.A_hidden,
        XtXt=XtXt,
        s=s.clamp(min=0),  # round-off negatives of a PSD Gram matrix
        Q_x=Q_x,
        YtXt=p.Y.T @ Xt,
        XtY=Xt.T @ p.Y,
        o=o.clamp(min=0),
        Q_o=Q_o,
    )


class GibbsState(NamedTuple):
    """C chains' white coordinates: xi_W (C, N, m), xi_V (C, N, n)."""

    xi_W: Tensor
    xi_V: Tensor


def _normal(shape: tuple[int, ...], like: Tensor, gen: torch.Generator) -> Tensor:
    return torch.randn(shape, generator=gen, device=like.device, dtype=like.dtype)


def prior_state(ops: GibbsOperators, n_chains: int, gen: torch.Generator) -> GibbsState:
    """C = n_chains independent draws of (xi_W, xi_V) from the prior N(0, I / lambda)."""
    if n_chains < 1:
        raise ValueError(f"need at least one chain, got {n_chains}")
    N, m, n = ops.K_h.shape[0], ops.Xt.shape[1], ops.XtY.shape[1]
    sd = 1.0 / math.sqrt(ops.lam)
    return GibbsState(
        sd * _normal((n_chains, N, m), ops.Xt, gen), sd * _normal((n_chains, N, n), ops.Xt, gen)
    )


def _thin_qr(G: Tensor) -> tuple[Tensor, Tensor]:
    """G (C, N, r) = Q R with Q orthonormal, by CholeskyQR2 (two passes of the Cholesky factor of
    the r x r Gram matrix): matrix products and r x r factorisations only, where a batched
    Householder QR of tall matrices is slow on a GPU (19 ms against 0.6 ms on the CPU at
    C = N = 256). It is accurate while cond(G) is below about 1 / sqrt(eps); a rank-deficient or
    worse-conditioned G (a Cholesky fails, or Q is not orthonormal to ORTHONORMAL_TOL) falls back
    to Householder QR for the whole batch."""
    R1, info1 = torch.linalg.cholesky_ex(G.mT @ G, upper=True)
    Q1 = torch.linalg.solve_triangular(R1, G, upper=True, left=False)
    R2, info2 = torch.linalg.cholesky_ex(Q1.mT @ Q1, upper=True)
    Q = torch.linalg.solve_triangular(R2, Q1, upper=True, left=False)
    eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
    error = (Q.mT @ Q - eye).abs().amax()
    # one host sync per call: the check decides between two code paths
    if bool((info1 == 0).all() & (info2 == 0).all() & (error < ORTHONORMAL_TOL)):
        return Q, R2 @ R1
    return torch.linalg.qr(G)


def _low_rank_eig(G: Tensor, inner: Tensor | None) -> tuple[Tensor, Tensor]:
    """(Q_a (C, N, r), f_a (C, r)): an orthonormal Q_a and eigenvalues f_a >= 0 with
    G inner G^T = Q_a diag(f_a) Q_a^T, for G (C, N, r) and inner (r, r) PSD (I if None), from a
    thin QR of G and an r x r eigendecomposition. A rank-deficient G gives f_a = 0 on the
    missing directions, where the precision is the prior's, as it should be."""
    Q, R = _thin_qr(G)
    middle = R @ R.mT if inner is None else R @ inner @ R.mT
    f, rotation = torch.linalg.eigh(0.5 * (middle + middle.mT))
    return Q @ rotation, f.clamp(min=0)


def _gaussian_draw(
    ops: GibbsOperators, Q_a: Tensor, f_a: Tensor, Q_b: Tensor, f_b: Tensor, b: Tensor,
    gen: torch.Generator,
) -> Tensor:  # fmt: skip
    """xi (C, N, k) ~ N(prec^{-1} b, prec^{-1}) for the precision
    lambda I + a (Q_a diag f_a Q_a^T) (x) (Q_b diag f_b Q_b^T), b (C, N, k) in the span of Q_a:
    the module docstring's one-noise formula."""
    E = _normal(tuple(b.shape), b, gen)
    prec = ops.lam + ops.a * f_a[..., :, None] * f_b[None, :]  # (C, r, k)
    project = Q_a.mT @ b @ Q_b, Q_a.mT @ E @ Q_b
    inside = project[0] / prec + project[1] * (prec.rsqrt() - 1.0 / math.sqrt(ops.lam))
    return E / math.sqrt(ops.lam) + Q_a @ inside @ Q_b.mT


def draw_W(ops: GibbsOperators, xi_V: Tensor, gen: torch.Generator) -> Tensor:
    """An exact draw of xi_W (C, N, m) from its conditional given xi_V (C, N, n)."""
    G = ops.scale * ops.K_h @ xi_V @ ops.problem.A_out  # (C, N, n)
    Q_a, f_a = _low_rank_eig(G, None)
    b = ops.a * G @ ops.YtXt
    return _gaussian_draw(ops, Q_a, f_a, ops.Q_x, ops.s, b, gen)


def draw_V(ops: GibbsOperators, xi_W: Tensor, gen: torch.Generator) -> Tensor:
    """An exact draw of xi_V (C, N, n) from its conditional given xi_W (C, N, m)."""
    J = ops.scale * ops.K_h @ xi_W  # (C, N, m)
    Q_a, f_a = _low_rank_eig(J, ops.XtXt)
    b = ops.a * J @ ops.XtY @ ops.problem.A_out
    return _gaussian_draw(ops, Q_a, f_a, ops.Q_o, ops.o, b, gen)


def sweep(ops: GibbsOperators, state: GibbsState, gen: torch.Generator) -> GibbsState:
    """One Gibbs sweep of every chain: W given V, then V given the new W."""
    xi_W = draw_W(ops, state.xi_V, gen)
    return GibbsState(xi_W, draw_V(ops, xi_W, gen))


def effective_weights(ops: GibbsOperators, state: GibbsState) -> tuple[Tensor, Tensor]:
    """(W (C, N, m), V (C, N, n)): the net's weights, W = A_h xi_W A_in and V = A_h xi_V A_out
    (`fct.model.effective_weights`' orientation: U is (N, D_in), V is (N, D_out))."""
    p = ops.problem
    return p.A_hidden @ state.xi_W @ p.A_in, p.A_hidden @ state.xi_V @ p.A_out


def hidden(ops: GibbsOperators, state: GibbsState) -> Tensor:
    """(C, P, N): the hidden pre-activations H = X W^T / sqrt(m) = Xt (A_h xi_W)^T."""
    return ops.Xt @ (ops.problem.A_hidden @ state.xi_W).mT


def member_spectra(ops: GibbsOperators, state: GibbsState, U: Tensor) -> Tensor:
    """(C, K + 1, N): `fct.spectrum.mode_spectra` of each chain's hidden activity in the frame U
    (P, K), rows 0..K-1 the latent modes and row K the null mean, without forming the activity
    (module docstring)."""
    P, K = U.shape
    if P != ops.Xt.shape[0] or K >= P:
        raise ValueError(f"the frame must be (P = {ops.Xt.shape[0]}, K < P), got {tuple(U.shape)}")
    M = (ops.problem.A_hidden @ state.xi_W).mT  # (C, m, N): H = Xt M
    UX = U.T @ ops.Xt  # (K, m)
    residual = ops.Xt - U @ UX  # (P, m): the activity's part off span(U) is residual @ M
    latent = torch.fft.fft(UX @ M, dim=-1, norm="ortho").abs().square()
    Mf = torch.fft.fft(M.to(torch.complex128), dim=-1, norm="ortho")  # (C, m, N)
    gram = (residual.T @ residual).to(Mf.dtype)
    null = torch.einsum("cmq,mk,ckq->cq", Mf.conj(), gram, Mf).real / (P - K)
    return torch.cat([latent, null.clamp(min=0).unsqueeze(-2)], dim=-2)


# ------------------------------------------------------------------ chains
class GibbsRun(NamedTuple):
    """C chains run for n_burn sweeps and then n_sweeps recorded ones, every one recorded."""

    chain_means: Tensor  # (C, K + 1, N) each chain's spectra averaged over the recorded sweeps
    series: Tensor  # (S, K + 1, N) the chain-mean spectra after each recorded sweep
    final: Tensor  # (C, K + 1, N) the last sweep's spectra
    n_burn: int
    n_sweeps: int
    seed: int


def run_chains(
    problem: GibbsProblem,
    U: Tensor,
    n_chains: int,
    n_burn: int,
    n_sweeps: int,
    seed: int,
    device: torch.device = CPU,
) -> GibbsRun:
    """`n_chains` independent chains from the prior, `n_burn` sweeps discarded, then `n_sweeps`
    recorded, on `device`, with the noise from one generator seeded with `seed` (on `device`, so
    a seed reproduces a run on the same kind of device). The outputs are on the CPU."""
    if n_chains < 2 or n_sweeps < 1 or n_burn < 0:
        raise ValueError(
            f"need n_chains >= 2 (chains give the SE), n_sweeps >= 1, n_burn >= 0; got "
            f"{n_chains}, {n_sweeps}, {n_burn}"
        )
    ops = operators(problem.to(device))
    U = U.to(device, F64)
    gen = torch.Generator(device=device).manual_seed(seed)
    state = prior_state(ops, n_chains, gen)
    for _ in range(n_burn):
        state = sweep(ops, state, gen)
    total, series = None, []
    for _ in range(n_sweeps):  # sequential: each sweep needs the last state
        state = sweep(ops, state, gen)
        spectra = member_spectra(ops, state, U)
        total = spectra if total is None else total + spectra
        series.append(spectra.mean(0))
    return GibbsRun(
        chain_means=(total / n_sweeps).cpu(),
        series=torch.stack(series).cpu(),
        final=spectra.cpu(),
        n_burn=n_burn,
        n_sweeps=n_sweeps,
        seed=seed,
    )


# ------------------------------------------------------------------ Monte Carlo error
class ChainEstimate(NamedTuple):
    """A statistic of the posterior mean spectrum with its Monte Carlo error; every field (...),
    the statistic's shape."""

    value: Tensor  # the statistic of the mean over chains and sweeps
    se: Tensor  # bootstrap SE over chains (the independent units)
    tau: Tensor  # integrated autocorrelation time, in sweeps, of the statistic's chain-mean series
    tau_reliable: Tensor  # bool, `fct.spectrum.integrated_autocorr_time`'s mask
    se_tau: Tensor  # sqrt(var tau / S) of the same series: the SE tau implies, a cross-check
    drift_z: Tensor  # (second half - first half) of the series, in units of its SE from tau


def chain_estimate(
    run: GibbsRun,
    statistic: Callable[[Tensor], Tensor],
    seed: int = 0,
    n_boot: int = N_BOOT,
) -> ChainEstimate:
    """`statistic` of the latent rows (..., K, N) of the posterior mean spectrum, with its SE from
    a bootstrap over chains (seeded with `seed`), and per statistic the autocorrelation time of
    its chain-mean series, the SE that implies, and a burn-in check: the difference of the two
    halves of the series in units of its SE (|drift_z| of several means the chains had not
    converged). Needs at least 2 x 200 recorded sweeps (`fct.spectrum.MIN_SEM_RECORDS`)."""
    latent_means, latent_series = run.chain_means[:, :-1], run.series[:, :-1]
    value, se = bootstrap_members(latent_means, statistic, n_boot, seed)
    y = statistic(latent_series)  # (S, ...)
    sem = record_sem(y, 0)
    half = y.shape[0] // 2
    first, second = record_sem(y[:half], 0), record_sem(y[half : 2 * half], 0)
    drift = (y[half : 2 * half].mean(0) - y[:half].mean(0)) / torch.sqrt(
        first.sem.square() + second.sem.square()
    )
    return ChainEstimate(value, se, sem.tau, sem.reliable, sem.sem, drift)
