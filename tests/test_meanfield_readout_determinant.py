"""The readout determinant term (gamma / 2) log det(alpha I + Phi_L), gamma = D_out / N, in the
mean-field action, and the points the exact solve runs on.

Oracles, none of which calls the solver:
- per latent mode, the note's saddle equation with the + gamma R term
  (latex/notes/large_data_saddle_point.tex, eq:saddle-Q), solved by root finding, for a teacher
  whose latents, input maps and output maps have orthogonal columns;
- the closed-form Gaussian action with the term, differentiated by autograd
  (`tests.test_linear_meanfield.action_gradients`);
- the finite-gamma saddle point of scripts/large_data_theory.py on the `large_data` constants;
- the null-space block of (c), written down directly.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.config
import fct.linear_meanfield as lin
import fct.meanfield as mf
from fct.activations import identity
from fct.cache import StaleCacheError, save_artefact
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import Dataset
from fct.exp import _artefact_status
from fct.meanfield import load_meanfield, meanfield_hash, network_constants, solve
from fct.model import make_net, readout_gain
from tests.test_linear_meanfield import action_gradients, constants, seeded, solve_id

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "latex" / "notes" / "scripts"))

import check_large_data_saddle_point as chk
import large_data_theory as th

F64 = {"device": "cpu", "dtype": torch.float64}


def silent(_msg):
    pass


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def orthogonal_columns(rows, scales, seed):
    """(rows, K) with orthogonal columns of squared norm rows * scales[k]."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(rows, len(scales))))
    return q * np.sqrt(rows * np.asarray(scales))


def mode_teacher(P, D, s, om_x, om_y, seed):
    """Z, X = Z W_X^T, Y = Z W_Y^T with diagonal latent moment matrices, so Q is diagonal."""
    Z = orthogonal_columns(P, s, seed)
    W_X = orthogonal_columns(D, om_x, seed + 1)
    W_Y = orthogonal_columns(D, om_y, seed + 2)
    return Z, Z @ W_X.T, Z @ W_Y.T


def saddle_q_mode(s, om_x, om_y, lam, beta, D, c2, gamma):
    """The positive root of the note's per-mode saddle equation at finite gamma = D / N:
    1/q = lam/om_x - (lam D / c2) om_y R^2 + gamma R,  R = 1 / (q + tau_eff / s),
    tau_eff = lam D / (beta c2). 1/q - gamma R falls from +inf to 0 for gamma <= 1 (its
    derivative is -1/q^2 + gamma R^2 < 0) and so does the data term, so the root is unique."""
    b = lam * D / (beta * c2) / s

    def f(q):
        R = 1.0 / (q + b)
        return 1.0 / q - lam / om_x + (lam * D / c2) * om_y * R**2 - gamma * R

    hi = 1.0
    while f(hi) > 0:
        hi *= 2.0
    return scipy.optimize.brentq(f, 1e-14, hi, xtol=1e-15, rtol=1e-15)


def solve_det(X, Y, lam, beta, gain, gamma, L=1):
    cfg = MeanFieldConfig(beta=beta)
    return solve(
        torch.as_tensor(X), torch.as_tensor(Y), L, lam, 0.0, identity, 1.0, cfg,
        log=silent, readout_gain=gain, gamma=gamma,
    )  # fmt: skip


# ----------------------------------------------------------------------------- per-mode oracle
@pytest.mark.parametrize("gamma", [1.0, 0.5, 0.125, 1 / 64])
@pytest.mark.parametrize("c2_is_D", [False, True])
def test_solve_matches_the_per_mode_oracle_with_the_determinant_term(gamma, c2_is_D):
    P, D, beta, lam = 32, 16, 10.0, 1.0
    c2 = float(D) if c2_is_D else 1.0
    s, om_x, om_y = [1.2, 0.5, 0.2], [0.9, 1.1, 0.8], [1.0, 0.6, 1.4]
    Z, X, Y = mode_teacher(P, D, s, om_x, om_y, seed=11)
    q = [saddle_q_mode(*a, lam, beta, D, c2, gamma) for a in zip(s, om_x, om_y, strict=True)]
    Phi_ref = Z @ np.diag(q) @ Z.T
    result = solve_det(X, Y, lam, beta, c2**0.5, gamma)
    assert rel(result.Phi[-1].numpy(), Phi_ref) < 1e-8


def test_the_term_matters_gamma_one_moves_the_kernel_by_order_one_at_c_squared_D():
    P, D, beta, lam = 32, 16, 10.0, 1.0
    _, X, Y = mode_teacher(P, D, [1.2, 0.5, 0.2], [0.9, 1.1, 0.8], [1.0, 0.6, 1.4], seed=11)
    with_term = solve_det(X, Y, lam, beta, D**0.5, 1.0).Phi[-1].numpy()
    without = solve_det(X, Y, lam, beta, D**0.5, 0.0).Phi[-1].numpy()
    assert rel(without, with_term) > 0.1


# ----------------------------------------------------------------------------- autograd oracle
@pytest.mark.parametrize(("L", "D_in"), [(1, 12), (2, 12), (2, 5), (3, 5)])
@pytest.mark.parametrize("gamma", [0.25, 1.0])
def test_the_gaussian_action_with_the_term_is_stationary_at_the_returned_point(L, D_in, gamma):
    """D_in = 5 < P = 8: Phi0 is singular, so the null blocks of the tilts (lifted in closed
    form) enter the oracle's gradients too."""
    P, g, s0, alpha, c, lam = 8, 1.3, 1.5, 0.4, 0.5, 0.2
    X = torch.randn(P, D_in, generator=seeded(120 + L), **F64)
    Y = 0.3 * torch.randn(P, 3, generator=seeded(130 + L), **F64)
    result = solve_id(X, Y, L, constants(), g=g, gamma=gamma)
    d_Phi, d_Phi_hat = action_gradients(result, X, Y, s0, g, alpha, c, lam, gamma)
    for l in range(L):
        assert d_Phi_hat[l].norm() / result.Phi[l].norm() < 1e-8, l
        assert d_Phi[l].norm() / result.Phi_hat[l].norm() < 1e-8, l


# ----------------------------------------------------------------------------- the null block
def null_projector(X):
    w, V = torch.linalg.eigh(X @ X.T / X.shape[1])
    V_n = V[:, w <= 1e-12 * w.max()]
    return V_n @ V_n.T


@pytest.mark.parametrize("L", [1, 2])
def test_the_null_block_of_the_last_tilt_is_gamma_over_alpha_plus_the_data_term(L):
    """In null(Phi0), A = (alpha I + Phi_L)^{-1} is I / alpha, so (c) reads
    (gamma / alpha) I - 2c Y Y^T / alpha^2 there; and (c) holds densely on all of R^P."""
    P, D_in, alpha, c, gamma = 10, 4, 0.4, 0.5, 0.75
    X = torch.randn(P, D_in, generator=seeded(140 + L), **F64)
    Y = 0.3 * torch.randn(P, 3, generator=seeded(150 + L), **F64)
    result = solve_id(X, Y, L, constants(), g=1.3, gamma=gamma)
    Pn, eye = null_projector(X), torch.eye(P, **F64)
    expected_null = Pn @ (gamma / alpha * eye - 2 * c * Y @ Y.T / alpha**2) @ Pn
    torch.testing.assert_close(Pn @ result.Phi_hat[-1] @ Pn, expected_null, rtol=1e-12, atol=1e-12)
    A = torch.linalg.inv(alpha * eye + result.Phi[-1])
    dense_c = -2 * c * A @ Y @ Y.T @ A + gamma * A
    torch.testing.assert_close(result.Phi_hat[-1], dense_c, rtol=1e-10, atol=1e-10)


def test_without_targets_the_last_tilt_is_gamma_a_alone():
    """Y = 0: the determinant term still tilts the last layer, Phi_hat_L = gamma A."""
    P, D_in, alpha, gamma = 6, 4, 0.4, 0.5
    X = torch.randn(P, D_in, generator=seeded(160), **F64)
    with pytest.warns(lin.PriorToWorkingPrecisionWarning):  # the Y = 0 reference is the solve
        result = solve_id(X, torch.zeros(P, 2, **F64), 1, constants(rate_tilt=0.0), gamma=gamma)
    A = torch.linalg.inv(alpha * torch.eye(P, **F64) + result.Phi[-1])
    torch.testing.assert_close(result.Phi_hat[-1], gamma * A, rtol=1e-10, atol=1e-12)


# ----------------------------------------------------------------------------- large-data theory
LD_BETA, LD_LAM, LD_WIDTHS = 10.0, 1.0, (1.0, 0.7, 0.4)


def large_data_problem(N, seed=0):
    """The large_data constants at width N: P = 2N, D = N, beta 10, lambda 1."""
    P, D = 2 * N, N
    Z, W_X, W_Y = chk.teacher(np.random.default_rng(seed), P, D, LD_WIDTHS)
    return Z, W_X, W_Y, th.moments(Z, W_X, W_Y), D


def solved_phi(Z, W_X, W_Y, D, gamma):
    c = readout_gain("sqrt_D_over_N", D)
    return solve_det(Z @ W_X.T, Z @ W_Y.T, LD_LAM, LD_BETA, c, gamma).Phi[-1].numpy()


@pytest.mark.parametrize("N", [16, 32, 64, 128])
def test_solve_equals_the_finite_gamma_large_data_theory(N):
    Z, W_X, W_Y, m, D = large_data_problem(N)
    Q = th.saddle_point(m, N, D, LD_BETA, LD_LAM, float(D))
    assert rel(solved_phi(Z, W_X, W_Y, D, gamma=D / N), Z @ Q @ Z.T) < 1e-6


def test_as_gamma_falls_the_solve_tends_to_the_action_without_the_term_linearly():
    """At fixed D, N -> infinity: the distance to the gamma = 0 solve halves with gamma."""
    Z, W_X, W_Y, _, D = large_data_problem(16)
    limit = solved_phi(Z, W_X, W_Y, D, gamma=0.0)
    gaps = [rel(solved_phi(Z, W_X, W_Y, D, gamma=g), limit) for g in (1 / 8, 1 / 16, 1 / 32)]
    ratios = [gaps[0] / gaps[1], gaps[1] / gaps[2]]
    assert all(1.9 < r < 2.1 for r in ratios), (gaps, ratios)
    assert gaps[-1] < 0.05


# ----------------------------------------------------------------------------- history
def test_the_history_reports_the_determinant_term():
    P, D_in, alpha, gamma = 8, 5, 0.4, 0.5
    X = torch.randn(P, D_in, generator=seeded(170), **F64)
    Y = 0.3 * torch.randn(P, 2, generator=seeded(171), **F64)
    result = solve_id(X, Y, 1, constants(), gamma=gamma)
    eye = torch.eye(P, **F64)
    expected = 0.5 * gamma * torch.linalg.slogdet(eye + result.Phi[-1] / alpha)[1].item()
    assert result.history["s_det"][-1] == pytest.approx(expected, rel=1e-10)
    assert len(result.history["s_det"]) == len(result.history["outer_step"])
    without = solve_id(X, Y, 1, constants(), gamma=0.0)
    assert all(v == 0.0 for v in without.history["s_det"])


@pytest.mark.parametrize(
    "bad", [-0.5, float("nan"), float("inf"), True, np.bool_(False), "0.5", 10**400]
)
def test_a_gamma_that_is_not_a_finite_non_negative_real_is_refused(bad):
    X, Y = torch.randn(6, 4, **F64), torch.randn(6, 2, **F64)
    with pytest.raises(ValueError, match="gamma"):
        solve_id(X, Y, 1, constants(), gamma=bad)


# ----------------------------------------------------------------------------- run_meanfield
def config(N=16, n_points=None, readout="sqrt_D_over_N", **meanfield):
    return Config(
        data=DataConfig(P=12, D_in=8),
        net=NetConfig(N=N, L=1, phi="id", readout=readout),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=0.0, beta=10.0, optimizer="sgld"),
        meanfield=MeanFieldConfig(n_points=n_points, **meanfield),
        device="cpu",
    )


def dataset_for(cfg):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(cfg.data.P, cfg.data.D_in, generator=g, **F64)
    y = torch.randn(cfg.data.P, cfg.data.d, generator=g, **F64)
    return Dataset(x=x, y=y, Q=None, period=None)


def run(cfg, root, log=silent):
    net = make_net(cfg.net, cfg.data.D_in, cfg.data.d, "cpu", torch.float64)
    return mf.run_meanfield(cfg, dataset_for(cfg), net, root, log=log)


def test_run_meanfield_weighs_the_term_by_d_out_over_the_width(tmp_path):
    cfg = config(N=16)
    ds = dataset_for(cfg)
    D = ds.y.shape[1]
    direct = solve(
        ds.x, ds.y, 1, 0.5, 0.0, identity, 1.0, cfg.meanfield.model_copy(update={"beta": 10.0}),
        log=silent, readout_gain=D**0.5, gamma=D / 16,
    )  # fmt: skip
    torch.testing.assert_close(run(cfg, tmp_path / "a").Phi, direct.Phi, rtol=0, atol=0)
    wider = run(config(N=64), tmp_path / "b").Phi
    assert (wider - direct.Phi).abs().max() > 0
    saved = torch.load(tmp_path / "a" / "meanfield" / "final.pt", weights_only=True)
    assert saved["gamma"] == D / 16
    assert saved["action_version"] == fct.config.MEANFIELD_ACTION_VERSION


def test_the_exact_solve_runs_on_all_training_points_by_default(tmp_path):
    cfg = config()
    assert cfg.meanfield.n_points is None
    lines = []
    result = run(cfg, tmp_path, log=lines.append)
    assert result.Phi.shape == (1, 12, 12)
    assert not [line for line in lines if "subset" in line]
    saved = torch.load(tmp_path / "meanfield" / "final.pt", weights_only=True)
    D = cfg.data.d
    k = network_constants(10.0, 0.5, 0.0, 12, D, readout_gain=D**0.5)
    assert saved["n_points"] == 12
    assert saved["alpha"] == k["alpha"]


def test_an_explicit_subset_is_solved_logged_in_one_line_and_its_alpha_is_its_own(tmp_path):
    cfg = config(n_points=10)
    lines = []
    result = run(cfg, tmp_path, log=lines.append)
    assert result.Phi.shape == (1, 10, 10)
    subset = [line for line in lines if "subset" in line]
    assert len(subset) == 1
    assert "10" in subset[0] and "12" in subset[0]
    saved = torch.load(tmp_path / "meanfield" / "final.pt", weights_only=True)
    D = cfg.data.d
    assert saved["n_points"] == 10
    assert saved["alpha"] == network_constants(10.0, 0.5, 0.0, 10, D, readout_gain=D**0.5)["alpha"]


def test_net_kernels_use_the_same_points_as_the_solve():
    cfg = config()
    net = make_net(cfg.net, cfg.data.D_in, cfg.data.d, "cpu", torch.float64)
    assert mf.net_kernels(net, dataset_for(cfg), cfg).shape == (1, 12, 12)


def test_a_dataset_that_does_not_match_the_config_is_refused(tmp_path):
    cfg = config()
    other = config().model_copy(update={"data": DataConfig(P=14, D_in=8)})
    net = make_net(cfg.net, cfg.data.D_in, cfg.data.d, "cpu", torch.float64)
    with pytest.raises(ValueError, match="data.P"):
        mf.run_meanfield(cfg, dataset_for(other), net, tmp_path, log=silent)
    assert not (tmp_path / "meanfield").exists()


# ----------------------------------------------------------------------------- hashes
def test_the_action_version_is_in_every_solve_hash_and_in_no_other(monkeypatch):
    cfg = config()
    before = {s: cfg.section_hash(*s) for s in [("data",), ("net",), ("data", "net", "train")]}
    solve_hash = meanfield_hash(cfg)
    monkeypatch.setattr(fct.config, "MEANFIELD_ACTION_VERSION", 1)
    assert meanfield_hash(cfg) != solve_hash
    assert meanfield_hash(config(readout="N")) != solve_hash
    assert {s: cfg.section_hash(*s) for s in before} == before


def test_a_cache_of_the_old_action_is_stale_not_loaded(tmp_path, monkeypatch):
    cfg = config()
    with monkeypatch.context() as patch:
        patch.setattr(fct.config, "MEANFIELD_ACTION_VERSION", 1)
        run(cfg, tmp_path)
    directory = tmp_path / "meanfield"
    assert _artefact_status(directory, meanfield_hash(cfg)) == "stale"
    with pytest.raises(StaleCacheError):
        run(cfg, tmp_path)
    with pytest.raises(StaleCacheError):
        load_meanfield(tmp_path, cfg, "cpu")


def test_a_final_pt_without_the_action_version_is_refused_under_any_hash(tmp_path):
    """A direct solve with a caller-supplied config hash: the payload's own record decides."""
    X = torch.randn(8, 5, generator=seeded(180), **F64)
    Y = torch.randn(8, 2, generator=seeded(181), **F64)
    cfg = MeanFieldConfig(beta=3.0)
    solve(X, Y, 1, 0.6, 0.0, identity, 1.0, cfg, log=silent, checkpoint_dir=tmp_path,
          config_hash="h", gamma=0.0)  # fmt: skip
    saved = torch.load(tmp_path / "final.pt", weights_only=True)
    del saved["action_version"], saved["config_hash"]
    save_artefact(tmp_path / "final.pt", saved, "h")
    with pytest.raises(StaleCacheError, match="action_version"):
        solve(X, Y, 1, 0.6, 0.0, identity, 1.0, cfg, log=silent, checkpoint_dir=tmp_path,
              config_hash="h", gamma=0.0)  # fmt: skip


# ----------------------------------------------------------------------------- provenance
def solve_into(root, gain=1.0, gamma=0.0, cfg=None):
    g = torch.Generator().manual_seed(4)
    X, Y = torch.randn(8, 5, generator=g, **F64), torch.randn(8, 5, generator=g, **F64)
    return solve(
        X, Y, 1, 0.6, 0.0, identity, 1.0, cfg or MeanFieldConfig(beta=3.0), log=silent,
        checkpoint_dir=root, config_hash="h", readout_gain=gain, gamma=gamma,
    )  # fmt: skip


def test_a_final_pt_of_another_gamma_is_refused(tmp_path):
    solve_into(tmp_path, gamma=0.5)
    with pytest.raises(StaleCacheError, match="gamma"):
        solve_into(tmp_path, gamma=0.25)
    assert solve_into(tmp_path, gamma=0.5).Phi.shape == (1, 8, 8)


def test_the_gain_is_not_compared_when_the_config_fixes_both_constants_it_sets(tmp_path):
    fixed = MeanFieldConfig(beta=3.0, alpha=0.3, learning_prefactor=0.2)
    first = solve_into(tmp_path, gain=2.0, cfg=fixed)
    again = solve_into(tmp_path, gain=1.0, cfg=fixed)  # the same problem: loaded, not refused
    torch.testing.assert_close(again.Phi, first.Phi, rtol=0, atol=0)
    only_alpha = MeanFieldConfig(beta=3.0, alpha=0.3)
    solve_into(tmp_path / "b", gain=2.0, cfg=only_alpha)
    with pytest.raises(StaleCacheError):
        solve_into(tmp_path / "b", gain=1.0, cfg=only_alpha)


def test_load_meanfield_checks_the_record_not_only_the_hash(tmp_path):
    cfg = config()
    run(cfg, tmp_path)
    final = tmp_path / "meanfield" / "final.pt"
    saved = torch.load(final, weights_only=True)
    del saved["config_hash"]
    saved["alpha"] = saved["alpha"] * 2
    save_artefact(final, saved, meanfield_hash(cfg))
    with pytest.raises(StaleCacheError, match="alpha"):
        load_meanfield(tmp_path, cfg, "cpu")


def test_the_sampled_checkpoint_payload_carries_and_checks_the_record(tmp_path):
    """The sampled path is unreachable from `solve`; its checkpoint payload is checked directly:
    a checkpoint of another gamma is refused on resume, not continued."""
    X = torch.randn(5, 3, generator=seeded(190), **F64)
    Y = torch.randn(5, 2, generator=seeded(191), **F64)
    cfg = MeanFieldConfig(
        beta=1e3, sampler="importance", n_importance_samples=256, n_outer=2, n_inner_max=2,
        n_init_samples=256, log_int=1, save_int=1, tilt_tripwire_resid=1e9, init="gaussian",
    )  # fmt: skip
    prob = mf._make_problem(X, Y, 1, 1e-2, 0.0, torch.tanh, 1.0, cfg, gamma=0.5)
    record = mf._provenance(prob)
    assert record["gamma"] == 0.5
    assert record["action_version"] == fct.config.MEANFIELD_ACTION_VERSION
    with pytest.raises(StaleCacheError, match="gamma"):
        mf._check_provenance({**record, "gamma": 0.25}, prob, tmp_path / "ckpt_00001.pt")
    common = {"net": None, "log": silent, "checkpoint_dir": tmp_path, "config_hash": "h"}
    mf._solve_sampled(
        X,
        Y,
        1,
        1e-2,
        0.0,
        torch.tanh,
        1.0,
        cfg.model_copy(update={"solver": cfg.solver.model_copy(update={"n_outer": 1})}),
        gamma=0.5,
        **common,
    )
    assert (tmp_path / "final.pt").exists()
    with pytest.raises(StaleCacheError, match="gamma"):
        mf._solve_sampled(X, Y, 1, 1e-2, 0.0, torch.tanh, 1.0, cfg, gamma=0.25, **common)


# ----------------------------------------------------------------------------- gain validation
@pytest.mark.parametrize(
    "bad",
    [True, np.bool_(True), "2.0", 10**200, 10**400],
    ids=["bool", "numpy bool", "str", "int 1e200", "int 1e400"],
)
def test_a_bool_a_string_or_an_int_beyond_the_float_range_is_refused_as_a_gain(bad):
    with pytest.raises(ValueError, match="readout gain"):
        network_constants(10.0, 0.7, 0.2, 40, 16, readout_gain=bad)


def test_derived_constants_that_are_not_normal_floats_are_refused():
    # weight_lambda 1e-310 is subnormal: prior_scale overflows, the prefactor is subnormal
    with pytest.raises(ValueError, match="prior_scale|learning_prefactor|alpha"):
        network_constants(10.0, 1e-310, 0.0, 4, 2)


def test_an_integer_gain_in_the_float_range_still_works():
    assert network_constants(10.0, 0.7, 0.0, 40, 16, readout_gain=4) == network_constants(
        10.0, 0.7, 0.0, 40, 16, readout_gain=4.0
    )


# ----------------------------------------------------------------------------- review round 1
def test_gamma_is_a_required_keyword_everywhere_the_action_is_built():
    """No default: a caller that forgets gamma fails, instead of silently dropping the term."""
    X, Y = torch.randn(6, 4, **F64), torch.randn(6, 2, **F64)
    cfg = constants()
    with pytest.raises(TypeError, match="gamma"):
        solve(X, Y, 1, 1.0, 0.0, identity, 1.0, cfg, log=silent)
    with pytest.raises(TypeError, match="gamma"):
        mf._make_problem(X, Y, 1, 1.0, 0.0, identity, 1.0, cfg)
    with pytest.raises(TypeError, match="gamma"):
        mf._solve_sampled(X, Y, 1, 1.0, 0.0, torch.tanh, 1.0, cfg, log=silent)
    with pytest.raises(TypeError, match="gamma"):
        lin.LinearProblem(X @ X.T, Y, 1, 1.0, 1.0, 0.4, 0.0, 0.5)


@pytest.mark.parametrize("n_points", [None, 10])
def test_the_record_a_solve_writes_is_the_one_the_loaders_expect(tmp_path, n_points):
    """`solve_settings` is the one derivation of gain, beta, gamma and points behind both."""
    cfg = config(n_points=n_points)
    run(cfg, tmp_path)
    saved = torch.load(tmp_path / "meanfield" / "final.pt", weights_only=True)
    wanted = mf._config_provenance(cfg)
    assert {k: saved[k] for k in wanted} == wanted


def test_exp_status_calls_a_solve_with_another_record_stale_as_the_loader_refuses_it(tmp_path):
    from fct.cache import cache_paths
    from fct.exp import _solve_state

    cfg = config()
    run(cfg, tmp_path)
    paths = cache_paths(tmp_path)
    assert _solve_state(paths, cfg)[0] == "done"
    final = paths.meanfield / "final.pt"
    saved = torch.load(final, weights_only=True)
    del saved["config_hash"]
    saved["gamma"] = 0.0
    save_artefact(final, saved, meanfield_hash(cfg))  # the hash still matches
    assert _solve_state(paths, cfg)[0] == "stale"
    with pytest.raises(StaleCacheError, match="gamma"):
        load_meanfield(tmp_path, cfg, "cpu")


def test_unset_n_points_means_every_point_for_the_exact_solve_and_100_for_the_sampled_one():
    unset = MeanFieldConfig()
    assert unset.points(4096, "id") == 4096
    assert unset.points(4096, "relu") == fct.config.SAMPLED_DEFAULT_POINTS == 100
    assert MeanFieldConfig(linear_single_site="sampled").points(4096, "id") == 100
    with pytest.raises(ValueError, match="default 100 points"):
        unset.points(50, "tanh")
    assert MeanFieldConfig(n_points=7).points(50, "relu") == 7


def test_the_regeneration_script_refuses_before_writing_anything(tmp_path, monkeypatch):
    import json

    import regenerate_meanfield_fixtures as regen

    pins = json.loads(regen.PRESET_HASHES.read_text())
    del pins["tiny"]
    pins_file, fixture = tmp_path / "preset_hashes.json", tmp_path / "fixture.pt"
    pins_file.write_text(json.dumps(pins))
    monkeypatch.setattr(regen, "PRESET_HASHES", pins_file)
    monkeypatch.setattr(regen, "EXACT_LINEAR_READOUT_N", fixture)
    with pytest.raises(ValueError, match="tiny"):
        regen.main()
    assert json.loads(pins_file.read_text()) == pins
    assert not fixture.exists()
