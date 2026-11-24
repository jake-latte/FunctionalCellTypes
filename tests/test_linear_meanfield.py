"""The exact mean-field solve of a linear network (phi = id) and the deferral of every other phi.

The oracles here never call the code under test to build their reference:
- L = 1 with an orthonormal teacher: X Xᵀ and Y Yᵀ share an eigenbasis, so the saddle point is
  diagonal in it and each eigenmode solves one scalar equation, found here by bisection;
- any L: the closed-form Gaussian action S(Φ, Φ̂) is differentiated by autograd (slogdet of
  I + T Σ, never the square root or the Woodbury form the solver uses), and its gradients must
  vanish at the returned point;
- the prior limit, written down directly.
"""

import dataclasses
import json
import math
import time
from collections import deque

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct.activations import identity
from fct.cli import main
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig, save_config
from fct.data import Dataset
from fct.meanfield import (
    NonlinearMeanFieldDeferred,
    SampledLinearSingleSiteDisabled,
    UnconvergedSolveError,
    load_meanfield,
    meanfield_hash,
    run_meanfield,
    solve,
)
from fct.model import make_net

F64 = {"device": "cpu", "dtype": torch.float64}
NONLINEAR = {"tanh": torch.tanh, "relu": torch.relu, "sigmoid": torch.sigmoid}


def seeded(seed):
    return torch.Generator(device="cpu").manual_seed(seed)


def silent(_msg):
    pass


def constants(**overrides) -> MeanFieldConfig:
    """Every constant of the action set explicitly, so `lambda_w` / `lambda_r` passed to `solve`
    are ignored and the oracles read the same numbers from here."""
    base = {"prior_scale": 1.5, "alpha": 0.4, "learning_prefactor": 0.5, "rate_tilt": 0.2}
    return MeanFieldConfig(**{**base, **overrides})


def solve_id(X, Y, L, cfg, g=1.0, *, gamma, **kwargs):
    """The exact solve of a linear network; `gamma` = 0.0 is the action without the readout
    determinant term, which the oracles of this file describe."""
    return solve(X, Y, L, 1.0, 0.0, identity, g, cfg, log=silent, gamma=gamma, **kwargs)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


# ----------------------------------------------------------------------------- the deferral
@pytest.mark.parametrize("name", sorted(NONLINEAR))
def test_solve_defers_every_nonlinear_phi_before_any_work(name, tmp_path):
    X, Y = torch.randn(4, 3, **F64), torch.randn(4, 1, **F64)
    lines = []
    with pytest.raises(NonlinearMeanFieldDeferred, match="relu-tilt-rule"):
        solve(X, Y, 1, 1.0, 0.0, NONLINEAR[name], 1.0, MeanFieldConfig(), log=lines.append,
              checkpoint_dir=tmp_path / "mf", config_hash="h", gamma=0.0)  # fmt: skip
    assert issubclass(NonlinearMeanFieldDeferred, NotImplementedError)
    assert lines == [] and not (tmp_path / "mf").exists()


def test_the_sampled_linear_single_site_is_deliberately_disabled(tmp_path):
    X, Y = torch.randn(4, 3, **F64), torch.randn(4, 1, **F64)
    cfg = MeanFieldConfig(linear_single_site="sampled")
    with pytest.raises(SampledLinearSingleSiteDisabled, match="deliberately disabled"):
        solve(X, Y, 1, 1.0, 0.0, identity, 1.0, cfg, log=silent, gamma=0.0)
    assert issubclass(SampledLinearSingleSiteDisabled, NotImplementedError)


def small_config(phi="id", **meanfield):
    return Config(
        data=DataConfig(P=12, D_in=8),
        net=NetConfig(N=16, L=2, phi=phi),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=1e-2),
        meanfield=MeanFieldConfig(n_points=10, beta=10.0, **meanfield),
        device="cpu",
    )


def small_dataset(cfg):
    x = torch.randn(cfg.data.P, cfg.data.D_in, generator=seeded(60), **F64)
    y = torch.randn(cfg.data.P, cfg.data.d, generator=seeded(61), **F64)
    return Dataset(x=x, y=y, Q=None, period=None)


@pytest.mark.parametrize("name", sorted(NONLINEAR))
def test_run_meanfield_defers_every_nonlinear_phi_before_any_work(name, tmp_path):
    with pytest.raises(NonlinearMeanFieldDeferred, match="relu-tilt-rule"):
        run_meanfield(small_config(name), None, None, tmp_path, log=silent)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_run_meanfield_refuses_the_sampled_linear_single_site(tmp_path):
    cfg = small_config(linear_single_site="sampled")
    with pytest.raises(SampledLinearSingleSiteDisabled):
        run_meanfield(cfg, None, None, tmp_path, log=silent)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


TINY_CLI = [
    "data.P=32", "data.D_in=8", "net.N=8", "net.L=2", "train.n_epochs=2", "train.save_int=1",
    "train.log_int=1", "meanfield.n_points=8", "device=cpu",
]  # fmt: skip


def _cli_init(cache, phi):
    args = ["init", str(cache)]
    for kv in [*TINY_CLI, f"net.phi={phi}"]:
        args += ["--set", kv]
    assert main(args) == 0


@pytest.mark.parametrize("name", sorted(NONLINEAR))
def test_the_cli_solve_defers_every_nonlinear_phi_in_one_line(name, tmp_path, capsys):
    _cli_init(tmp_path, name)
    capsys.readouterr()
    assert main(["solve", str(tmp_path)]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "relu-tilt-rule" in err and "\n" not in err
    assert not (tmp_path / "meanfield").exists()


@pytest.mark.parametrize("name", sorted(NONLINEAR))
def test_the_exp_solve_stage_defers_every_nonlinear_phi(name, tmp_path, capsys):
    assert main(["exp", "init", str(tmp_path), "--preset", "tiny"]) == 0
    exp_file = tmp_path / "exp.json"
    exp = json.loads(exp_file.read_text())
    exp["axes"] = {"net.phi": [name]}
    exp_file.write_text(json.dumps(exp))
    capsys.readouterr()
    assert main(["exp", "run", str(tmp_path), "--index", "0", "--stage", "solve"]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error:") and "relu-tilt-rule" in err and "\n" not in err
    assert not list(tmp_path.rglob("meanfield"))


# ----------------------------------------------------------------------------- L = 1 oracle
def scalar_mode(sigma, y, alpha, c, lam) -> float:
    """The physical root of φ = σ / (1 + (λ_r - 2c y/(α+φ)²) σ) by bisection: φ D(φ) - σ is
    increasing where D > 0 (D grows with φ), negative at the left end of that region and
    positive for large φ, so the root there is unique."""
    if sigma == 0.0:
        return 0.0

    def D(phi):
        return 1.0 + (lam - 2.0 * c * y / (alpha + phi) ** 2) * sigma

    edge = math.sqrt(2.0 * c * y * sigma / (1.0 + lam * sigma)) - alpha  # D(edge) = 0
    lo = max(0.0, edge)
    hi = max(1.0, 2.0 * lo)
    while hi * D(hi) - sigma <= 0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * D(mid) - sigma > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def orthonormal_teacher(P, D_in, x_eig, y_eig, seed):
    """X (P, D_in) and Y (P, P) with X Xᵀ / D_in = U diag(x_eig, 0...) Uᵀ and Y Yᵀ = U diag(y_eig) Uᵀ
    for one random orthonormal U: modes D_in..P-1 have σ = 0."""
    U, _ = torch.linalg.qr(torch.randn(P, P, generator=seeded(seed), **F64))
    x = torch.tensor(x_eig, **F64)
    X = U[:, :D_in] * (x * D_in).sqrt()
    Y = U * torch.tensor(y_eig, **F64).sqrt()
    return X, Y, U


X_EIG = [0.4, 0.7, 1.0, 1.3, 1.6, 2.0]
Y_EIG = [0.5, 1.0, 2.0, 0.0, 0.3, 1.5, 1.0, 0.7, 0.0, 2.0]  # last four modes: σ = 0


def test_l1_matches_the_per_eigenmode_scalar_oracle_including_sigma_zero_modes():
    P, D_in = 10, 6
    X, Y, U = orthonormal_teacher(P, D_in, X_EIG, Y_EIG, seed=3)
    cfg = constants()
    s0, alpha, c, lam = 1.5, 0.4, 0.5, 0.2
    sig = [s0 * x for x in X_EIG] + [0.0] * (P - D_in)
    phi = [scalar_mode(sg, y, alpha, c, lam) for sg, y in zip(sig, Y_EIG, strict=True)]
    phi_hat = [-2.0 * c * y / (alpha + p) ** 2 for p, y in zip(phi, Y_EIG, strict=True)]
    Phi_ref = U @ torch.diag(torch.tensor(phi, **F64)) @ U.T
    Phi_hat_ref = U @ torch.diag(torch.tensor(phi_hat, **F64)) @ U.T

    result = solve_id(X, Y, 1, cfg, gamma=0.0)

    assert result.samplers == []
    assert rel(result.Phi[0], Phi_ref) < 1e-8
    assert rel(result.Phi_hat[0], Phi_hat_ref) < 1e-8
    modes = torch.diagonal(U.T @ result.Phi[0] @ U)
    for k, p in enumerate(phi):
        if p == 0.0:
            assert abs(modes[k].item()) < 1e-12 * max(phi)
        else:
            assert modes[k].item() == pytest.approx(p, rel=1e-8)


# ----------------------------------------------------------------------------- autograd oracle
def gaussian_action(Phi, Phi_hat, Phi0, Y, s0, g, alpha, c, lam, gamma=0.0):
    """S = -½ Σ_l Tr Φ_l Φ̂_l + c Tr[Yᵀ(αI + Φ_L)⁻¹Y] + (γ/2) ln det(αI + Φ_L)
    + ½ Σ_l ln det(I + T_l Σ_l), with Σ_1 = s0 Φ0, Σ_l = s0 g² Φ_{l-1}, T_l = Φ̂_l + λ_r I:
    -ln Z_l of a Gaussian single site; γ = D_out / N weighs the readout determinant."""
    P = Phi0.shape[0]
    eye = torch.eye(P, **F64)
    S = c * torch.trace(Y.T @ torch.linalg.solve(alpha * eye + Phi[-1], Y))
    S = S + 0.5 * gamma * torch.linalg.slogdet(alpha * eye + Phi[-1])[1]
    for l in range(len(Phi)):
        Sigma = s0 * Phi0 if l == 0 else s0 * g**2 * Phi[l - 1]
        sign, logdet = torch.linalg.slogdet(eye + (Phi_hat[l] + lam * eye) @ Sigma)
        assert sign.item() > 0, f"layer {l}: I + T Σ has a negative determinant"
        S = S - 0.5 * torch.trace(Phi[l] @ Phi_hat[l]) + 0.5 * logdet
    return S


def action_gradients(result, X, Y, s0, g, alpha, c, lam, gamma=0.0):
    """dS/dPhi_l and dS/dPhi_hat_l at the returned point, in an eigenbasis V of Phi0 that this
    test computes: the action is invariant under the rotation and the gradients' norms with it.
    In that basis Phi0 and every Phi_l have exactly zero null blocks (Phi_l's are asserted to be
    round-off, then zeroed), so the null blocks of the tilts, about -2c YY^T/alpha^2 for a small
    alpha, multiply exact zeros instead of leaking their round-off into the oracle."""
    L = result.Phi.shape[0]
    w, V = torch.linalg.eigh(X @ X.T / X.shape[1])
    null = w <= 1e-12 * w.max()
    w = torch.where(null, torch.zeros_like(w), w)
    keep = (~null).to(torch.float64)
    mask = keep[:, None] * keep[None, :]

    def rotated_kernel(Phi_l):
        R = V.T @ Phi_l @ V
        assert (R * (1 - mask)).abs().max() <= 1e-12 * R.abs().max()
        return R * mask

    Phi = [rotated_kernel(result.Phi[l]).requires_grad_(True) for l in range(L)]
    Phi_hat = [(V.T @ result.Phi_hat[l] @ V).requires_grad_(True) for l in range(L)]
    S = gaussian_action(Phi, Phi_hat, torch.diag(w), V.T @ Y, s0, g, alpha, c, lam, gamma)
    grads = torch.autograd.grad(S, [*Phi, *Phi_hat])
    return grads[:L], grads[L:]


@pytest.mark.parametrize(("L", "D_in"), [(1, 12), (2, 12), (3, 12), (2, 5)])
def test_the_gaussian_action_is_stationary_at_the_returned_point(L, D_in):
    """D_in = 5 < P makes Φ0, and every Φ_l, singular."""
    P, g, s0, alpha, c, lam = 8, 1.3, 1.5, 0.4, 0.5, 0.2
    X = torch.randn(P, D_in, generator=seeded(20 + L), **F64)
    # Data of moderate strength: from much stronger data (0.5 and up at L = 3) the damped
    # iteration from the prior does not reach the saddle point (UnconvergedSolveError).
    Y = 0.3 * torch.randn(P, 3, generator=seeded(30 + L), **F64)
    result = solve_id(X, Y, L, constants(), g=g, gamma=0.0)

    d_Phi, d_Phi_hat = action_gradients(result, X, Y, s0, g, alpha, c, lam)
    for l in range(L):
        assert d_Phi_hat[l].norm() / result.Phi[l].norm() < 1e-8, l
        assert d_Phi[l].norm() / result.Phi_hat[l].norm() < 1e-8, l
    # The data tilt is of the order of the kernel's inverse scale, so stationarity is not trivial.
    assert result.Phi_hat[-1].norm() * result.Phi[-1].diagonal().mean() > 0.1


# ----------------------------------------------------------------------------- the prior limit
@pytest.mark.parametrize("L", [1, 3])
def test_without_targets_and_rate_tilt_the_kernels_are_the_prior_kernels(L):
    P, D_in, g, s0 = 7, 4, 1.2, 1.5
    X = torch.randn(P, D_in, generator=seeded(40), **F64)
    Y = torch.zeros(P, 2, **F64)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):  # nothing to learn
        result = solve_id(X, Y, L, constants(rate_tilt=0.0), g=g, gamma=0.0)
    prior = s0 * X @ X.T / D_in
    for l in range(L):  # exact up to the round-off of Σ^½ (eigh) in (a)
        torch.testing.assert_close(result.Phi[l], prior, rtol=1e-12, atol=1e-14 * prior.abs().max())
        assert torch.count_nonzero(result.Phi_hat[l]) == 0
        prior = s0 * g**2 * prior


def test_without_targets_a_rate_tilt_gives_the_tilted_gaussian_kernel():
    """Y = 0, L = 1: Φ = (Σ⁻¹ + λ_r I)⁻¹ = Σ(I + λ_r Σ)⁻¹, Φ̂ = 0."""
    P, D_in, s0, lam = 6, 6, 1.5, 0.2
    X = torch.randn(P, D_in, generator=seeded(41), **F64)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):  # nothing to learn
        result = solve_id(X, torch.zeros(P, 1, **F64), 1, constants(), gamma=0.0)
    Sigma = s0 * X @ X.T / D_in
    expected = torch.linalg.inv(torch.linalg.inv(Sigma) + lam * torch.eye(P, **F64))
    torch.testing.assert_close(result.Phi[0], expected, rtol=1e-10, atol=0)
    assert torch.count_nonzero(result.Phi_hat[0]) == 0


# ----------------------------------------------------------------------------- damping
def one_strong_mode():
    """Φ0 = I (P = 4) and one target mode with 2c y σ/(α + σ)² = 3.3 > 1: the undamped first
    step, from the prior, has 1 + Φ̂σ < 0 on that mode (not normalisable); η = 1/4 is."""
    P = 4
    X = math.sqrt(P) * torch.eye(P, **F64)
    Y = torch.zeros(P, 1, **F64)
    Y[0, 0] = 2.0  # y = 4 on the first basis vector
    return X, Y, constants(prior_scale=1.0, alpha=0.1, rate_tilt=0.0)


def test_a_non_normalisable_undamped_step_is_cured_by_halving_and_converges():
    X, Y, cfg = one_strong_mode()
    result = solve_id(X, Y, 1, cfg, gamma=0.0)
    h = result.history
    assert h["exact_n_halved"][0] == 2 and h["exact_eta"][0] == 0.25
    expected = scalar_mode(1.0, 4.0, 0.1, 0.5, 0.0)
    assert result.Phi[0, 0, 0].item() == pytest.approx(expected, rel=1e-8)
    assert result.Phi[0, 1, 1].item() == pytest.approx(1.0, rel=1e-12)
    assert max(h["exact_resid"][-1]) < cfg.solver.linear_tol


@pytest.mark.filterwarnings("ignore::fct.linear_meanfield.ReferenceSolveFailedWarning")
def test_a_problem_without_a_normalisable_fixed_point_raises_and_writes_nothing(tmp_path):
    """λ_r = -2 with Σ = I: every tilt Φ̂ ≼ 0 (which (c) always gives at L = 1) leaves
    I + Σ^½ T Σ^½ ≼ (1 + λ_r) I = -I, so no normalisable fixed point exists."""
    P = 4
    X = math.sqrt(P) * torch.eye(P, **F64)
    Y = torch.ones(P, 1, **F64)
    cfg = constants(prior_scale=1.0, rate_tilt=None)
    with pytest.raises(UnconvergedSolveError, match="normalisable"):
        solve(X, Y, 1, 1.0, -2.0, identity, 1.0, cfg, log=silent, checkpoint_dir=tmp_path,
              config_hash="h", gamma=0.0)  # fmt: skip
    assert list(tmp_path.iterdir()) == []


def test_reaching_the_damping_floor_raises():
    X, Y, cfg = one_strong_mode()
    cfg = cfg.model_copy(update={"solver": cfg.solver.model_copy(update={"linear_eta_min": 0.3})})
    with pytest.raises(UnconvergedSolveError, match="linear_eta_min"):
        solve_id(X, Y, 1, cfg, gamma=0.0)


@pytest.mark.filterwarnings("ignore::fct.linear_meanfield.ReferenceSolveFailedWarning")
def test_reaching_the_sweep_cap_raises():
    X = torch.randn(6, 6, generator=seeded(50), **F64)
    Y = torch.randn(6, 2, generator=seeded(51), **F64)
    cfg = constants()
    cfg = cfg.model_copy(update={"solver": cfg.solver.model_copy(update={"linear_max_sweeps": 2})})
    with pytest.raises(UnconvergedSolveError, match="linear_max_sweeps"):
        solve_id(X, Y, 2, cfg, gamma=0.0)


def test_the_history_has_one_entry_per_sweep_and_the_live_callback_sees_each():
    X = torch.randn(6, 6, generator=seeded(52), **F64)
    Y = torch.randn(6, 2, generator=seeded(53), **F64)
    seen = []
    result = solve_id(X, Y, 2, constants(), on_outer=seen.append, gamma=0.0)
    h = result.history
    n = len(h["outer_step"])
    assert h["outer_step"] == list(range(n)) and n > 1
    assert set(h) == set(mf.EXACT_HISTORY_KEYS) - set(mf.NET_KEYS)
    assert all(len(v) == n for v in h.values())
    assert [s.outer for s in seen] == h["outer_step"]
    torch.testing.assert_close(seen[-1].Phi, result.Phi, rtol=0, atol=0)
    assert all(h["exact_step"][k].shape == (2,) for k in range(n))


# ----------------------------------------------------------------------------- run / load / hash
@pytest.fixture
def cached_linear_run(tmp_path):
    cfg = small_config()
    dataset = small_dataset(cfg)
    net = make_net(cfg.net, cfg.data.D_in, cfg.data.d, "cpu", torch.float64)
    result = run_meanfield(cfg, dataset, net, tmp_path, log=silent)
    return cfg, dataset, net, tmp_path, result


def test_run_meanfield_caches_and_load_meanfield_round_trips(cached_linear_run, monkeypatch):
    cfg, dataset, net, cache_dir, first = cached_linear_run
    final = cache_dir / "meanfield" / "final.pt"
    assert sorted(p.name for p in final.parent.iterdir()) == ["final.pt"]

    def forbidden(*args, **kwargs):
        raise AssertionError("solved again although final.pt exists")

    monkeypatch.setattr(mf, "_solve_exact", forbidden)
    lines = []
    second = run_meanfield(cfg, dataset, net, cache_dir, log=lines.append)
    assert len(lines) == 2 and "subset" in lines[0]  # n_points = 10 of P = 12
    assert lines[1] == (
        f"loaded finished solve from {final} ({len(first.history['outer_step'])} sweeps)"
    )
    torch.testing.assert_close(second.Phi, first.Phi, rtol=0, atol=0)
    torch.testing.assert_close(second.Phi_hat, first.Phi_hat, rtol=0, atol=0)

    Phi, Phi_hat, history = load_meanfield(cache_dir, cfg, "cpu")
    torch.testing.assert_close(Phi, first.Phi, rtol=0, atol=0)
    torch.testing.assert_close(Phi_hat, first.Phi_hat, rtol=0, atol=0)
    assert set(history) == set(mf.EXACT_HISTORY_KEYS)
    for key in ("exact_resid", "exact_step", "align_net"):
        for a, b in zip(history[key], first.history[key], strict=True):
            assert isinstance(a, np.ndarray) and (a == b).all(), key
    assert history["exact_eta"] == first.history["exact_eta"]


def test_the_cached_linear_result_records_its_net_and_its_single_site(cached_linear_run):
    from fct.cache import read_field

    _, _, _, cache_dir, _ = cached_linear_run
    final = cache_dir / "meanfield" / "final.pt"
    assert read_field(final, "net_Phi") is not None
    assert read_field(final, "single_site") == "exact"


# The hash of a default config on a linear network, pinned: a change here makes every cached
# exact solve stale, which must be deliberate.
PINNED_DEFAULT_ID_HASH = "51824c645aef"  # MEANFIELD_ACTION_VERSION 2, linear_accel anderson


def test_the_exact_result_hash_of_a_default_linear_config_is_pinned():
    assert meanfield_hash(Config(net=NetConfig(phi="id"))) == PINNED_DEFAULT_ID_HASH


def _with_solver(cfg: Config, **solver) -> Config:
    mfc = cfg.meanfield.model_copy(
        update={"solver": cfg.meanfield.solver.model_copy(update=solver)}
    )
    return cfg.model_copy(update={"meanfield": mfc})


def test_the_exact_hash_ignores_the_sampler_and_covers_the_iteration():
    cfg = Config(net=NetConfig(phi="id"))
    h = meanfield_hash(cfg)
    assert meanfield_hash(_with_solver(cfg, n_chains=7, sampler="importance", seed=3)) == h
    assert meanfield_hash(_with_solver(cfg, linear_tol=1e-9)) != h
    assert meanfield_hash(_with_solver(cfg, linear_eta_min=1e-3)) != h
    assert meanfield_hash(_with_solver(cfg, linear_max_sweeps=5)) != h
    assert meanfield_hash(_with_solver(cfg, linear_eta=0.5)) != h
    other = cfg.model_copy(update={"meanfield": cfg.meanfield.model_copy(update={"alpha": 2.0})})
    assert meanfield_hash(other) != h


def test_linear_single_site_is_hashed_only_at_its_non_default_value():
    default = Config()
    payload = default.meanfield.hash_payload(default.net.phi)
    assert "linear_single_site" not in payload
    sampled = MeanFieldConfig(linear_single_site="sampled")
    assert sampled.hash_payload("tanh")["linear_single_site"] == "sampled"
    assert sampled.hash_payload("id")["linear_single_site"] == "sampled"
    # the exact fields enter only an exact linear payload
    assert "linear_tol" not in default.meanfield.hash_payload("tanh")
    assert "linear_tol" not in sampled.hash_payload("id")


def test_a_saved_linear_config_round_trips(tmp_path):
    cfg = small_config(linear_single_site="sampled")
    save_config(cfg, tmp_path / "config.json")
    assert (
        json.loads((tmp_path / "config.json").read_text())["meanfield"]["linear_single_site"]
        == "sampled"
    )


# ----------------------------------------------------------------------------- the range basis
@pytest.mark.parametrize("L", [2, 3])
def test_a_deep_solve_with_many_more_points_than_inputs_and_a_small_alpha_is_stationary(L):
    """P = 12 points, rank-4 inputs, alpha = 1e-3: the last layer's tilt in null(Phi0) is about
    -2c YY^T/alpha^2 and (b) multiplies it by s per layer. Its round-off must not reach the
    kernels (the iteration runs on the range block), and the null blocks of the returned tilts
    must still satisfy dS/dPhi = 0 (they are filled from the block form of (b) and (c))."""
    P, D_in, g, s0, alpha, c, lam = 12, 4, 1.3, 1.5, 1e-3, 0.5, 0.2
    X = torch.randn(P, D_in, generator=seeded(70 + L), **F64)
    Y = 0.3 * torch.randn(P, 3, generator=seeded(80 + L), **F64)
    result = solve_id(X, Y, L, constants(alpha=alpha), g=g, gamma=0.0)
    assert result.Phi_hat[-1].norm() > 1e5  # the huge null blocks are there
    d_Phi, d_Phi_hat = action_gradients(result, X, Y, s0, g, alpha, c, lam)
    # The solve before the range basis did not converge on these problems (damping floor).
    for l in range(L):
        assert d_Phi_hat[l].norm() / result.Phi[l].norm() < 1e-9, l
        assert d_Phi[l].norm() / result.Phi_hat[l].norm() < 1e-9, l


def test_the_rank_tolerance_keeps_eigenvalues_above_it_and_drops_those_at_or_below():
    """RANK_RTOL is relative to the largest eigenvalue of Phi0."""
    U, _ = torch.linalg.qr(torch.randn(4, 4, generator=seeded(90), **F64))
    w = torch.tensor([2.0, 2.0 * 10 * lin.RANK_RTOL, 2.0 * 0.1 * lin.RANK_RTOL, 0.0], **F64)
    kept, basis = lin.range_basis(U @ torch.diag(w) @ U.T, torch.zeros(4, 1, **F64))
    assert kept.shape == (2,) and basis.V_r.shape == (4, 2) and basis.V_n.shape == (4, 2)
    torch.testing.assert_close(kept.sort().values, w[:2].sort().values, rtol=1e-3, atol=0)


def test_zero_inputs_fail_loudly():
    with pytest.raises(ValueError, match="inputs X are all zero"):
        solve_id(torch.zeros(4, 3, **F64), torch.ones(4, 1, **F64), 1, constants(), gamma=0.0)


# ----------------------------------------------------------------------------- the line search
def _point(resid, margin=float("inf")):
    z = torch.zeros(1, 1, 1, **F64)
    return lin.Point(z, z, z, np.array(resid, dtype=float), margin)


def test_an_infinite_residual_is_taken_only_while_the_window_holds_one():
    """An infinite residual (G(Phi) not normalisable) is a step back after finite residuals;
    finite residuals are held to the window's largest (or tol)."""
    inf, tol = float("inf"), 1e-10
    assert not lin._acceptable(_point([inf], -1e-9), 0.3, tol)
    assert lin._acceptable(_point([inf], -5.0), inf, tol)
    assert lin._acceptable(_point([0.2]), 0.3, tol)
    assert not lin._acceptable(_point([0.4]), 0.3, tol)
    assert lin._acceptable(_point([1e-11]), 1e-12, tol)  # below tol a rise is round-off
    assert lin._acceptable(_point([5.0]), inf, tol)  # infinite to finite is progress


def _flags(pattern):
    return deque(pattern, maxlen=lin.INF_WINDOW)


def test_the_guard_counts_infinite_residuals_in_its_window_not_in_a_row():
    """Alternating infinite and finite residuals never make a run, but fill half the window:
    the guard raises at MAX_INF_IN_WINDOW of the last INF_WINDOW, wherever they are."""
    point = _point([0.1, float("inf")], -0.3)
    with pytest.raises(lin.LinearIterationError, match=r"layer\(s\) \[1\]"):
        lin._check_infinite_residuals(_flags([True, False] * 50), point, 99)
    lin._check_infinite_residuals(_flags([True] * 49 + [False] * 51), point, 99)
    with pytest.raises(lin.LinearIterationError, match="50 of the last 100"):
        lin._check_infinite_residuals(_flags([False] * 50 + [True] * 50), point, 99)


def test_an_iteration_that_stays_at_infinite_residuals_raises_early():
    """P = D_in = 12, alpha = 1e-3, L = 2: the tilts the kernels imply stay non-normalisable;
    the solve raises once half of its last INF_WINDOW sweeps had them, instead of running to
    the cap."""
    X = torch.randn(12, 12, generator=seeded(72), **F64)
    Y = 0.3 * torch.randn(12, 3, generator=seeded(82), **F64)
    seen = []
    with pytest.raises(UnconvergedSolveError, match="50 of the last"):
        solve_id(X, Y, 2, constants(alpha=1e-3), g=1.3, on_outer=seen.append, gamma=0.0)
    assert len(seen) <= lin.INF_WINDOW


# ----------------------------------------------------------------------------- per-mode oracle
def mode_saddle(sigma1, y, L, s, alpha, c, lam, steps=20):
    """The saddle point of one eigenmode (sigma1 > 0) of a problem whose X X^T and Y Y^T share an
    eigenbasis: phi_l and Phi_hat_l (h_l) solve (a), (b), (c) as 2L scalar equations, here in
    the dimensionless a_l = phi_l / sigma_l, b_l = h_l sigma_l (sigma_{l+1} = s phi_l). Solved
    by scipy root-finding with continuation from lam = 0, y = 0, where a = 1, b = 0 is exact:
    lam up first, then y, each step from the last solution. Independent of the solver: no
    matrices, no damping, no residual window."""

    def unpack(v):
        a, b = v[:L], v[L:]
        sig, phi = [sigma1], []
        for l in range(L):
            phi.append(a[l] * sig[l])
            if l + 1 < L:
                sig.append(s * phi[l])
        return np.array(sig), np.array(phi), b / np.array(sig)

    def equations(v, lam_t, y_t):
        a, b = v[:L], v[L:]
        sig, phi, h = unpack(v)
        out = [a[l] * (1 + b[l] + lam_t * sig[l]) - 1 for l in range(L)]  # (a)
        for l in range(L - 1):  # (b), divided by its scale
            T = h[l + 1] + lam_t
            out.append((h[l] * (1 + sig[l + 1] * T) - s * T) / (s * max(abs(T), 1 / sig[l + 1])))
        out.append(b[L - 1] + 2 * c * y_t * sig[L - 1] / (alpha + phi[L - 1]) ** 2)  # (c)
        return np.array(out)

    v = np.r_[np.ones(L), np.zeros(L)]
    path = [(lam * t, 0.0) for t in np.linspace(0, 1, steps + 1)[1:]]
    path += [(lam, y * t) for t in np.linspace(0, 1, steps + 1)[1:]]
    for lam_t, y_t in path:
        v = scipy.optimize.root(equations, v, args=(lam_t, y_t), method="hybr", tol=1e-15).x
    assert np.abs(equations(v, lam, y)).max() < 1e-12
    return unpack(v)[1]


def oracle_kernels(U, x_eig, y_eig, L, s0, g, alpha, c, lam):
    """Phi_l (L, P, P) of an orthonormal teacher (`orthonormal_teacher`), mode by mode; sigma = 0
    modes have phi = 0 in every layer."""
    phis = np.zeros((L, U.shape[0]))
    for k, x in enumerate(x_eig):
        phis[:, k] = mode_saddle(s0 * x, y_eig[k], L, s0 * g**2, alpha, c, lam)
    return torch.stack([U @ torch.diag(torch.tensor(phis[l], **F64)) @ U.T for l in range(L)])


def kernel_error(Phi, ref):
    return (torch.linalg.matrix_norm(Phi - ref) / torch.linalg.matrix_norm(ref)).max().item()


# A slow problem: at prior scale s0 = 50 with a rate tilt the sweep map of L = 3 contracts by
# about 0.91 per sweep, so the kernels' error at a residual of 1e-10 is about ten times that.
SLOW = {"prior_scale": 50.0, "alpha": 0.4, "learning_prefactor": 0.5, "rate_tilt": 0.2}


def picard(cfg: MeanFieldConfig) -> MeanFieldConfig:
    """cfg solved by the damped Picard iteration alone (linear_accel "none"), whose geometric
    convergence the error estimate's rho and the learned part's cancellation below describe;
    tests/test_linear_anderson.py covers both under the default acceleration."""
    return cfg.model_copy(update={"solver": cfg.solver.model_copy(update={"linear_accel": "none"})})


@pytest.mark.parametrize("L", [2, 3])
def test_the_saddle_point_without_data_matches_the_per_mode_oracle(L):
    """Y = 0 with a rate tilt: (b) carries the tilt back through the layers, so this is not the
    start Phi_hat = 0, and the oracle solves it from its own equations."""
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):
        result = solve_id(X, 0 * Y, L, constants(), g=1.3, gamma=0.0)
    ref = oracle_kernels(U, X_EIG, [0.0] * 10, L, 1.5, 1.3, 0.4, 0.5, 0.2)
    assert kernel_error(result.Phi, ref) < 1e-8


@pytest.mark.parametrize("L", [2, 3])
def test_the_learned_part_matches_the_per_mode_oracle(L):
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    h = solve_id(X, Y, L, constants(), g=1.3, gamma=0.0).history
    ref = oracle_kernels(U, X_EIG, Y_EIG, L, 1.5, 1.3, 0.4, 0.5, 0.2)
    ref0 = oracle_kernels(U, X_EIG, [0.0] * 10, L, 1.5, 1.3, 0.4, 0.5, 0.2)
    learned = (torch.linalg.matrix_norm(ref - ref0) / torch.linalg.matrix_norm(ref)).numpy()
    np.testing.assert_allclose(h["exact_learned"][-1], learned, rtol=1e-6)
    assert h["exact_prior_converged"][-1] is True
    assert h["exact_learned_resolved"][-1].all()


def test_the_learned_part_is_accurate_far_below_the_kernels_error_by_cancellation():
    """At slow contraction the kernels are off by about ten times the residual tolerance, but
    the data solve and the Y = 0 solve share the slow direction and their errors cancel in the
    learned part: here 1e-7 of the kernel, known to a relative 1e-6 although the kernels' own
    error is 1e-9."""
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    weak = 1e-6
    result = solve_id(X, weak**0.5 * Y, 3, picard(constants(**SLOW)), gamma=0.0)
    ref = oracle_kernels(U, X_EIG, [weak * y for y in Y_EIG], 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    ref0 = oracle_kernels(U, X_EIG, [0.0] * 10, 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    assert kernel_error(result.Phi, ref) > 10 * 1e-10  # far above linear_tol
    learned = (torch.linalg.matrix_norm(ref - ref0) / torch.linalg.matrix_norm(ref)).numpy()
    assert (learned < 1e-6).all()
    np.testing.assert_allclose(result.history["exact_learned"][-1], learned, rtol=1e-6)


def test_the_error_estimate_follows_the_kernels_error_at_slow_contraction():
    """linear_tol bounds the residual, not the error: the kernels' error is about
    residual / (1 - rho), and exact_error_estimate tracks it (here within a factor of 3)."""
    X, Y, U = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    result = solve_id(X, Y, 3, picard(constants(**SLOW)), gamma=0.0)
    ref = oracle_kernels(U, X_EIG, Y_EIG, 3, 50.0, 1.0, 0.4, 0.5, 0.2)
    error, estimate = kernel_error(result.Phi, ref), result.history["exact_error_estimate"][-1]
    assert error > 5e-10  # five times linear_tol
    assert error / 3 < estimate < 3 * error


def test_the_damped_error_estimate_is_undefined_before_three_sweeps():
    """The ρ̂ of the damped iteration needs three residuals; pinned to "none" because the Anderson
    estimate (residual / min |Ritz|) is defined from the first sweep on."""
    X = torch.randn(6, 6, generator=seeded(98), **F64)
    cfg = picard(constants(rate_tilt=0.0))
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):
        h = solve_id(X, torch.zeros(6, 1, **F64), 2, cfg, gamma=0.0).history
    assert len(h["outer_step"]) == 1 and np.isnan(h["exact_error_estimate"][0])


# ----------------------------------------------------------------------------- the learned part
@pytest.mark.parametrize("L", [2, 3])
def test_without_targets_nothing_is_learned_also_under_a_rate_tilt(L):
    X = torch.randn(6, 6, generator=seeded(93), **F64)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning, match="round-off"):
        h = solve_id(
            X, torch.zeros(6, 1, **F64), L, constants(rate_tilt=0.2), g=1.3, gamma=0.0
        ).history
    assert (h["exact_learned"][-1] == 0).all()
    assert not h["exact_learned_resolved"][-1].any()


def test_a_learned_part_below_the_floor_is_flagged_and_warned_about():
    """Data far too weak to move the kernels at float64: the answer is the prior."""
    X = torch.randn(6, 6, generator=seeded(94), **F64)
    Y = 1e-12 * torch.randn(6, 1, generator=seeded(95), **F64)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning, match="round-off"):
        h = solve_id(X, Y, 2, constants(), gamma=0.0).history
    assert (h["exact_learned"][-1] < lin.learned_floor()).all()
    assert not h["exact_learned_resolved"][-1].any()


def test_the_floor_is_round_off_without_an_error_and_a_multiple_of_the_error_above_it():
    eps = torch.finfo(torch.float64).eps
    assert lin.learned_floor() == lin.LEARNED_FLOOR_EPS * eps and lin.learned_floor() < 1e-12
    assert lin.learned_floor(1e-20) == lin.learned_floor()  # round-off is the lower bound
    assert lin.learned_floor(1e-9) == lin.LEARNED_ERROR_FACTOR * 1e-9
    assert lin.learned_floor(float("inf")) == float("inf")  # no rate: nothing is resolved


def test_the_solver_error_is_the_estimate_or_the_residual_where_there_is_no_estimate():
    point = lin.Point(*(torch.zeros(1, 2, 2, **F64),) * 3, resid=np.array([3e-11, 1e-11]))
    sweep = lin.Sweep(point, np.zeros(1), 1.0, 0)
    assert math.isnan(sweep.error_estimate) and lin.solver_error(sweep) == 3e-11
    assert lin.solver_error(dataclasses.replace(sweep, error_estimate=2e-9)) == 2e-9
    inf = dataclasses.replace(sweep, error_estimate=float("inf"))
    assert lin.solver_error(inf) == float("inf")


def test_a_learned_part_inside_the_solves_error_is_flagged_not_trusted():
    """With the damped iteration at slow contraction the kernels are off by 1e-9, ten times
    linear_tol: a learned part of 6.7e-14 to 2.4e-13 (above round-off) is inside that and is
    flagged."""
    X, Y, _ = orthonormal_teacher(10, 6, X_EIG, Y_EIG, seed=3)
    cfg = picard(constants(**SLOW))
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):
        h = solve_id(X, 1e-6 * Y, 3, cfg, gamma=0.0).history
    assert (h["exact_learned"][-1] > lin.learned_floor()).all()
    assert (h["exact_learned"][-1] < lin.LEARNED_ERROR_FACTOR * h["exact_error_estimate"][-1]).all()
    assert not h["exact_learned_resolved"][-1].any()


def test_a_nan_solver_error_is_refused_not_read_as_zero():
    with pytest.raises(ValueError, match="NaN"):
        lin.learned_floor(float("nan"))


def test_a_reference_with_kernels_needs_its_error_estimate():
    Phi = torch.zeros(1, 2, 2, **F64)
    with pytest.raises(ValueError, match="error estimate"):
        lin.Reference(Phi, 3)
    assert lin.Reference(Phi, 3, error=1e-11).error == 1e-11
    assert np.isnan(lin.Reference(None, 3, "failed").error)  # failed: no error to give


def test_a_failed_reference_solve_is_warned_about_and_leaves_the_learned_part_undefined(
    monkeypatch,
):
    """If the Y = 0 solve does not converge the learned part is undefined; the data solve
    still returns."""
    real = lin._iterate

    def no_prior(reduced, settings, on_sweep=None, start=None):
        if torch.count_nonzero(reduced.Y) == 0:
            raise lin.LinearIterationError(
                "the test's Y = 0 solve fails", lin.IterationFailure.SWEEP_CAP
            )
        return real(reduced, settings, on_sweep, start=start)

    monkeypatch.setattr(lin, "_iterate", no_prior)
    X = torch.randn(6, 6, generator=seeded(96), **F64)
    Y = 0.3 * torch.randn(6, 2, generator=seeded(97), **F64)
    with pytest.warns(lin.ReferenceSolveFailedWarning, match="the test's Y = 0 solve fails"):
        h = solve_id(X, Y, 2, constants(), gamma=0.0).history
    assert h["exact_prior_converged"][-1] is False
    assert np.isnan(h["exact_learned"][-1]).all()
    assert not h["exact_learned_resolved"][-1].any()


def test_the_reference_solve_is_logged_and_not_timed_with_the_data_solve(monkeypatch):
    X = torch.randn(6, 6, generator=seeded(96), **F64)
    Y = 0.3 * torch.randn(6, 2, generator=seeded(97), **F64)
    real = lin._iterate

    def slow_reference(reduced, settings, on_sweep=None, start=None):
        if torch.count_nonzero(reduced.Y) == 0:
            time.sleep(0.5)
        return real(reduced, settings, on_sweep, start=start)

    monkeypatch.setattr(lin, "_iterate", slow_reference)
    lines = []
    result = solve(X, Y, 2, 1.0, 0.0, identity, 1.0, constants(), log=lines.append, gamma=0.0)
    assert any(line.startswith("Y = 0 reference solve") for line in lines)
    assert any("Y = 0 reference solve converged" in line for line in lines)
    assert result.history["time"][0] < 0.4  # the reference's half second is not in it
