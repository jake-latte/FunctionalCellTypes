"""fct.gibbs: the exact Gibbs sampler of the L = 1 linear network posterior exp(-beta L).

Ground truth, none of it from the sampler's own algebra:
- each conditional against the Gaussian read off the repo's loss (`fct.train.compute_loss` on a
  `fct.model.MLP`): the loss is quadratic in either layer, so its Hessian and gradient at 0 give
  the conditional's precision and mean exactly;
- the joint posterior of a problem small enough (N = 3, m = n = 1, P = 2) to integrate on a grid,
  with the readout integrated out analytically;
- beta = 0: the draws are the prior's, exactly, so the spectra are the prior spectrum and the
  chain has no memory (tau = 1);
- the spectra are the spectrum monitor's (`fct.monitor.make_spectrum_monitor`) of the same weights.
The large-N agreement with `predicted_spectra` is in tests/test_gibbs_scan.py.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from fct import gibbs
from fct.data import make_dataset
from fct.exp import ExpConfig, expand, preset, setting_config
from fct.linear_theory import solve_mode, theory_parameters
from fct.model import MLP, readout_gain
from fct.monitor import make_spectrum_monitor
from fct.spatial import build_spaces, whitening_factors
from fct.spectrum import mode_spectra
from fct.train import compute_loss, loss_coefficients, make_weight_penalty

F64, CPU = torch.float64, torch.device("cpu")
# A moment test passes when every standardised mean and covariance entry is within N_SE standard
# errors. The largest of d^2 ~ 10^3 standard normals exceeds 5.5 with probability 4e-5, and the
# draws are seeded, so the outcome is fixed.
N_SE = 5.5


def _config(N: int, beta: float, parametrisation: str, P: int = 32, general: bool = False):
    """linear_ring_tiny at width N (box = N, so the hidden length scale stays 2 sites), beta and
    the given parametrisation; its smaller lr, which no Gibbs draw uses but the step checks read.

    `general` departs from every identity the presets have, so that no factor of the sampler can
    hide behind a 1: spatial input and output kernels (not amplitude * I, with amplitudes 1.7
    and 0.6), the readout gain sqrt(D_out) (c = 2 at n = 4) and weight_lambda 2.5."""
    tree = preset("linear_ring_tiny").model_dump()
    spatial = dict(tree["spatial"], box=float(N))
    if general:
        spatial["input"] = dict(spatial["input"], kernel={"length_scale": 1.5, "amplitude": 1.7})
        spatial["output"] = dict(spatial["output"], kernel={"length_scale": 2.5, "amplitude": 0.6})
        # lr only feeds the penalty's run-start step check, which the stiffer kernels fail at the
        # preset's lr; no Gibbs draw reads it
        tree.update(readout="sqrt_D_over_N", weight_lambda=2.5, lr=1e-8)
    tree.update(
        N=N,
        P=P,
        beta=beta,
        spatial=spatial,
        axes={"spatial.parametrisation": [parametrisation]},
    )
    exp = ExpConfig.model_validate(tree)
    cfg = setting_config(exp, expand(exp)[0])
    return cfg, make_dataset(cfg.data, CPU, F64)


def _quadratic(f, theta0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(Hessian, gradient at 0) of a function quadratic in theta (shape of theta0), from its
    gradients at 0 and at each unit vector: exact up to round-off for a quadratic."""

    def grad(theta: torch.Tensor) -> torch.Tensor:
        theta = theta.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(f(theta), theta)
        return g.flatten()

    zero = torch.zeros_like(theta0)
    g0 = grad(zero)
    columns = []
    for i in range(theta0.numel()):
        e = torch.zeros(theta0.numel(), dtype=F64)
        e[i] = 1.0
        columns.append(grad(e.reshape(theta0.shape)) - g0)
    H = torch.stack(columns, dim=1)
    return 0.5 * (H + H.T), g0


class _BetaLoss(torch.nn.Module):
    """beta times the repo's loss, `fct.train.compute_loss` on an MLP with the config's weight
    penalty, as a module, so `functional_call` can evaluate it at substituted parameters."""

    def __init__(self, cfg, dataset):
        super().__init__()
        N, m, n = cfg.net.N, dataset.x.shape[1], dataset.y.shape[1]
        whitening = None
        if cfg.is_whitened:
            whitening = whitening_factors(build_spaces(cfg.spatial, m=m, N=N, L=1, n_out=n))
        self.net = MLP.from_weights(
            torch.zeros(N, m, dtype=F64), [], torch.zeros(N, n, dtype=F64), 1.0,
            lambda h: h, whitening=whitening, gain=readout_gain(cfg.net.readout, n),
        )  # fmt: skip
        self.penalty = make_weight_penalty(cfg, self.net)
        self.coefficients = loss_coefficients(cfg.train)
        self.beta, self.x, self.y = cfg.train.beta, dataset.x, dataset.y

    def forward(self) -> torch.Tensor:
        loss, _ = compute_loss(self.net, self.x, self.y, self.coefficients, self.penalty)
        return self.beta * loss


def _loss_conditional(cfg, dataset, name, other):
    """(mean, covariance) of the conditional of the net's parameter `name` ("U" or "V") given the
    other one, from the repo's loss, flattened row-major: beta L is quadratic in either layer, so
    its Hessian is the precision and its gradient at 0 gives the mean."""
    module = _BetaLoss(cfg, dataset)
    fixed = "V" if name == "U" else "U"

    def f(theta: torch.Tensor) -> torch.Tensor:
        params = {f"net.{name}": theta, f"net.{fixed}": other}
        return torch.func.functional_call(module, params, ())

    shape = (cfg.net.N, dataset.x.shape[1] if name == "U" else dataset.y.shape[1])
    H, g0 = _quadratic(f, torch.zeros(shape, dtype=F64))
    cov = torch.linalg.inv(H)
    return -cov @ g0, 0.5 * (cov + cov.T)


def _net_parameter(problem, state, name):
    """The draws (C, ...) of a parameter in the net's own coordinates: xi under whitening, the
    effective weight under the penalty (whose net trains W itself)."""
    if problem.whitened:
        return state.xi_W if name == "U" else state.xi_V
    W, V = gibbs.effective_weights(gibbs.operators(problem), state)
    return W if name == "U" else V


def assert_gaussian(samples: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> None:
    """Draws (n, d) are N(mean, cov): standardised by the Cholesky factor of cov, the sample mean
    is within N_SE / sqrt(n) of 0 and the second moment about the true mean within N_SE SEs of I
    (SE 1 / sqrt(n) off the diagonal, sqrt(2 / n) on it), entry by entry."""
    n, d = samples.shape
    L = torch.linalg.cholesky(cov)
    z = torch.linalg.solve_triangular(L, (samples - mean).T, upper=False).T
    mean_z = z.mean(0) * math.sqrt(n)
    assert mean_z.abs().max() < N_SE, f"mean off by {mean_z.abs().max():.2f} SE"
    second = z.T @ z / n
    se = torch.sqrt((1.0 + torch.eye(d, dtype=F64)) / n)
    worst = ((second - torch.eye(d, dtype=F64)) / se).abs().max()
    assert worst < N_SE, f"covariance off by {worst:.2f} SE"


# ------------------------------------------------------------------ the conditionals


@pytest.mark.parametrize("general", [False, True], ids=["preset", "general"])
@pytest.mark.parametrize("parametrisation", ["penalty", "whitened"])
@pytest.mark.parametrize("name", ["U", "V"])
def test_each_conditional_is_the_gaussian_of_the_repo_loss(parametrisation, name, general):
    cfg, dataset = _config(8, 10.0, parametrisation, general=general)
    problem = gibbs.problem_from_config(cfg, dataset)
    if general:  # the departures from the identities are really there
        assert problem.readout_gain == 2.0 and problem.weight_lambda == 2.5
        for A in (problem.A_in, problem.A_out):
            off = A - torch.diag(torch.diagonal(A))
            assert off.abs().max() > 0.05 * A.abs().max()
    ops = gibbs.operators(problem)
    gen = torch.Generator().manual_seed(1)
    fixed = gibbs.prior_state(ops, 1, gen)  # the other layer, held fixed
    n_draws = 20000
    state = gibbs.GibbsState(
        fixed.xi_W.expand(n_draws, -1, -1).clone(), fixed.xi_V.expand(n_draws, -1, -1).clone()
    )
    if name == "U":
        drawn = gibbs.GibbsState(gibbs.draw_W(ops, state.xi_V, gen), state.xi_V)
        other = _net_parameter(problem, fixed, "V")[0]
    else:
        drawn = gibbs.GibbsState(state.xi_W, gibbs.draw_V(ops, state.xi_W, gen))
        other = _net_parameter(problem, fixed, "U")[0]
    samples = _net_parameter(problem, drawn, name).reshape(n_draws, -1)
    mean, cov = _loss_conditional(cfg, dataset, name, other)
    assert_gaussian(samples, mean, cov)
    # power: the data moves the conditional far from the prior, so prior draws fail the same test
    prior = _net_parameter(problem, gibbs.prior_state(ops, n_draws, gen), name)
    with pytest.raises(AssertionError):
        assert_gaussian(prior.reshape(n_draws, -1), mean, cov)


def test_problem_refuses_what_is_not_the_linear_one_layer_network():
    cfg, dataset = _config(8, 10.0, "whitened")
    with pytest.raises(ValueError, match="rate_lambda"):
        gibbs.problem_from_config(cfg.model_copy(update={"train": cfg.train.model_copy(
            update={"rate_lambda": 0.5})}), dataset)  # fmt: skip
    with pytest.raises(ValueError, match="neg_lambda"):
        gibbs.problem_from_config(cfg.model_copy(update={"train": cfg.train.model_copy(
            update={"neg_lambda": 0.5})}), dataset)  # fmt: skip
    with pytest.raises(ValueError, match="one hidden layer"):
        gibbs.problem_from_config(
            cfg.model_copy(update={"net": cfg.net.model_copy(update={"L": 2})}), dataset
        )


# ------------------------------------------------------------------ the tiny posterior on a grid
# N = 3 units, one input, one output, P = 2 points: 3 weights into the hidden layer, 3 out of it.
TINY_X = [[1.0], [0.5]]
TINY_Y = [[1.0], [-0.6]]
TINY_BETA = 8.0
GRID_HALF_WIDTH = 7.0  # in prior SDs of xi_W; the prior alone leaves exp(-24.5) beyond it
GRID_POINTS = 121


def _tiny_problem() -> gibbs.GibbsProblem:
    K = torch.tensor([[1.0, 0.5, 0.2], [0.5, 1.0, 0.5], [0.2, 0.5, 1.0]], dtype=F64)
    w, E = torch.linalg.eigh(K)
    A = (E * w.sqrt()) @ E.T
    return gibbs.GibbsProblem(
        X=torch.tensor(TINY_X, dtype=F64),
        Y=torch.tensor(TINY_Y, dtype=F64),
        A_hidden=A,
        A_in=torch.ones(1, 1, dtype=F64),
        A_out=torch.ones(1, 1, dtype=F64),
        beta=TINY_BETA,
        weight_lambda=1.0,
    )


def _grid_moments(
    problem: gibbs.GibbsProblem, points: int = GRID_POINTS, half_width: float = GRID_HALF_WIDTH
) -> tuple[torch.Tensor, torch.Tensor]:
    """(E[H^T H] (N, N), E[H H^T] (P, P)) under the posterior, by quadrature over xi_W on a cubic
    grid of `points` per axis over +-`half_width` prior SDs, with V integrated out analytically:
    given xi_W, Z = F xi_V A_out with F = (c / N) H A_hidden is Gaussian, so
    y ~ N(0, A_out^2 F F^T / lambda + I / a) with a = beta N / (P n). Independent of
    fct.gibbs: written from the loss, not the sampler."""
    lam, beta = problem.weight_lambda, problem.beta
    X, Y, A = problem.X, problem.Y, problem.A_hidden
    P, N = X.shape[0], A.shape[0]
    a = beta * N / (P * Y.shape[1])
    axis = torch.linspace(-half_width, half_width, points, dtype=F64) / math.sqrt(lam)
    xi = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, N)  # (G, N)
    W = xi @ A  # (G, N): W = A xi, m = 1, A symmetric
    H = X[None, :, 0:1] * W[:, None, :]  # (G, P, N): H = X W^T / sqrt(m)
    F = H @ A / N
    Sigma = (problem.A_out[0, 0] ** 2 / lam) * F @ F.mT + torch.eye(P, dtype=F64) / a
    log_like = -0.5 * torch.logdet(Sigma) - 0.5 * (
        Y[:, 0] @ torch.linalg.solve(Sigma, Y[:, 0].expand(len(xi), -1).unsqueeze(-1))
    ).squeeze(-1)
    log_w = -0.5 * lam * xi.square().sum(-1) + log_like
    w = torch.exp(log_w - log_w.max())
    w = w / w.sum()
    HtH = torch.einsum("g,gpi,gpj->ij", w, H, H)
    HHt = torch.einsum("g,gpi,gqi->pq", w, H, H)
    return HtH, HHt


def _gibbs_moments(problem, n_chains, n_burn, n_sweeps, seed):
    """Per-chain time averages of H^T H and H H^T over the sweeps, (C, N, N) and (C, P, P)."""
    ops = gibbs.operators(problem)
    gen = torch.Generator().manual_seed(seed)
    state = gibbs.prior_state(ops, n_chains, gen)
    for _ in range(n_burn):
        state = gibbs.sweep(ops, state, gen)
    HtH, HHt = 0.0, 0.0
    for _ in range(n_sweeps):
        state = gibbs.sweep(ops, state, gen)
        H = gibbs.hidden(ops, state)
        HtH = HtH + H.mT @ H / n_sweeps
        HHt = HHt + H @ H.mT / n_sweeps
    return HtH, HHt


def test_the_sampler_recovers_the_tiny_posterior_integrated_on_a_grid():
    problem = _tiny_problem()
    exact_HtH, exact_HHt = _grid_moments(problem)
    HtH, HHt = _gibbs_moments(problem, n_chains=4096, n_burn=100, n_sweeps=400, seed=3)
    for chains, exact in ((HtH, exact_HtH), (HHt, exact_HHt)):
        mean = chains.mean(0)
        se = chains.std(0) / math.sqrt(chains.shape[0])  # chains are the independent units
        assert ((mean - exact) / se).abs().max() < 4.0, (mean - exact) / se
    # power: the data term moves the moments far from the prior's
    prior_HtH, _ = _gibbs_moments(replace(problem, beta=0.0), 4096, 0, 50, seed=4)
    se = HtH.std(0) / math.sqrt(HtH.shape[0])
    assert ((prior_HtH.mean(0) - exact_HtH) / se).abs().max() > 20.0


def test_the_grid_integral_is_converged():
    """The quadrature is the reference, so it is checked against a finer and wider grid."""
    problem = _tiny_problem()
    coarse = _grid_moments(problem)[0]
    fine = _grid_moments(problem, points=161, half_width=8.0)[0]
    torch.testing.assert_close(coarse, fine, rtol=1e-6, atol=1e-9)


# ------------------------------------------------------------------ beta = 0: the prior, exactly


@pytest.mark.parametrize("parametrisation", ["penalty", "whitened"])
def test_at_beta_zero_the_spectra_are_the_prior_spectrum(parametrisation):
    cfg, dataset = _config(16, 10.0, parametrisation)
    problem = replace(gibbs.problem_from_config(cfg, dataset), beta=0.0)
    run = gibbs.run_chains(problem, gibbs.monitor_frame(dataset), 256, 0, 200, seed=5)
    tp = theory_parameters(cfg, dataset)
    prior = torch.from_numpy(
        np.stack([solve_mode(tp.lam, sx2, 0.0, 0.0, tp.r, tp.delta).d for sx2 in tp.sx2])
    )  # (K, N): lambda_q sx2_k, the predicted spectrum without targets
    latent = run.chain_means[:, :-1]  # (C, K, N)
    se = latent.std(0) / math.sqrt(latent.shape[0])
    z = (latent.mean(0) - prior) / se
    assert z.abs().max() < 4.5, z
    # the null row: at sigma = 0 the activity lies in the latents' span
    assert run.chain_means[:, -1].abs().max() < 1e-20 * prior.max()


def test_at_beta_zero_the_chain_has_no_memory():
    """Each sweep draws both layers from the prior afresh, so successive sweeps are independent:
    tau = 1 for every statistic, and the SE from tau matches the SE across chains."""
    cfg, dataset = _config(16, 10.0, "whitened")
    problem = replace(gibbs.problem_from_config(cfg, dataset), beta=0.0)
    run = gibbs.run_chains(problem, gibbs.monitor_frame(dataset), 64, 0, 400, seed=6)
    est = gibbs.chain_estimate(run, lambda D: D[..., 0, :4], seed=0)  # q = 0..3 power, mode 1
    assert est.tau_reliable.all()
    assert (est.tau - 1).abs().max() < 0.3, est.tau
    ratio = est.se_tau / est.se
    assert ((ratio > 0.8) & (ratio < 1.25)).all(), ratio


# ------------------------------------------------------------------ the spectra are the monitor's


@pytest.mark.parametrize("parametrisation", ["penalty", "whitened"])
def test_member_spectra_are_the_spectrum_monitors(parametrisation):
    cfg, dataset = _config(16, 10.0, parametrisation)
    problem = gibbs.problem_from_config(cfg, dataset)
    ops = gibbs.operators(problem)
    gen = torch.Generator().manual_seed(2)
    state = gibbs.sweep(ops, gibbs.prior_state(ops, 3, gen), gen)
    spectra = gibbs.member_spectra(ops, state, gibbs.monitor_frame(dataset))  # (C, K + 1, N)
    monitor = make_spectrum_monitor(dataset, cfg)
    for b in range(3):
        U, V = _net_parameter(problem, state, "U")[b], _net_parameter(problem, state, "V")[b]
        whitening = None
        if cfg.is_whitened:
            whitening = whitening_factors(
                build_spaces(cfg.spatial, m=U.shape[1], N=cfg.net.N, L=1, n_out=V.shape[1])
            )
        net = MLP.from_weights(U, [], V, 1.0, lambda h: h, whitening=whitening)
        recorded = monitor(net)["spectrum"][0].to(F64)  # float32, as the monitor records
        torch.testing.assert_close(
            spectra[b, :-1], recorded[:-1], rtol=1e-6, atol=1e-6 * float(recorded.max())
        )
        # the null row is round-off in both; the exact one from the full activity
        h = gibbs.hidden(ops, state)[b]
        torch.testing.assert_close(spectra[b], mode_spectra(h, gibbs.monitor_frame(dataset)),
                                   rtol=1e-10, atol=1e-12 * float(spectra[b].max()))  # fmt: skip


def test_runs_are_reproducible_from_the_seed():
    cfg, dataset = _config(16, 10.0, "whitened")
    problem = gibbs.problem_from_config(cfg, dataset)
    U = gibbs.monitor_frame(dataset)
    first = gibbs.run_chains(problem, U, 4, 3, 5, seed=11)
    again = gibbs.run_chains(problem, U, 4, 3, 5, seed=11)
    other = gibbs.run_chains(problem, U, 4, 3, 5, seed=12)
    assert torch.equal(first.chain_means, again.chain_means)
    assert not torch.equal(first.chain_means, other.chain_means)


@pytest.mark.parametrize("rank", [3, 1])
def test_thin_qr_is_a_qr_factorisation_at_full_and_deficient_rank(rank):
    """The fast path (full rank) and the Householder fallback (rank 1 of 3) both give G = Q R
    with Q orthonormal."""
    gen = torch.Generator().manual_seed(0)
    G = torch.randn(4, 50, rank, generator=gen, dtype=F64) @ torch.randn(
        4, rank, 3, generator=gen, dtype=F64
    )
    Q, R = gibbs._thin_qr(G)
    torch.testing.assert_close(Q @ R, G, rtol=0, atol=1e-12 * float(G.abs().max()))
    eye = torch.eye(3, dtype=F64).expand(4, -1, -1)
    torch.testing.assert_close(Q.mT @ Q, eye, rtol=0, atol=1e-12)
