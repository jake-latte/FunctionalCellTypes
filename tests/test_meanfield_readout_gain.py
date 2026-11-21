"""The readout gain of `net.readout = "sqrt_D_over_N"` in the exact linear mean-field solve.

Oracles, none of which calls the solver:
- per latent mode, the note's saddle equation with the gain (latex/notes/large_data_saddle_point.tex,
  Section 6.6, at large N where the determinant term vanishes), solved by root finding, for a
  teacher whose latents, input maps and output maps have orthogonal columns;
- the limit theory of scripts/large_data_theory.py (the note's matrix saddle point, c^2 = D), on the
  `large_data` constants.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import torch

import fct.meanfield as mf
from fct.activations import identity
from fct.cache import StaleCacheError
from fct.cli import main
from fct.config import Config, DataConfig, MeanFieldConfig, NetConfig, TrainConfig
from fct.data import Dataset
from fct.exp import preset, save_exp
from fct.meanfield import ReadoutUnsupportedError, meanfield_hash, network_constants, solve
from fct.model import make_net, readout_gain

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "latex" / "notes" / "scripts"))

import check_large_data_saddle_point as chk
import large_data_theory as th

F64 = {"device": "cpu", "dtype": torch.float64}


def silent(_msg):
    pass


def orthogonal_columns(rows, scales, seed):
    """(rows, K) with orthogonal columns of squared norm rows * scales[k]."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(rows, len(scales))))
    return q * np.sqrt(rows * np.asarray(scales))


def mode_teacher(P, D, s, om_x, om_y, seed):
    """Z, X = Z W_X^T, Y = Z W_Y^T with Z^T Z / P = diag(s), W^T W / D = diag(om): the three
    latent moment matrices of the note are diagonal, so Q is diagonal."""
    Z = orthogonal_columns(P, s, seed)
    W_X = orthogonal_columns(D, om_x, seed + 1)
    W_Y = orthogonal_columns(D, om_y, seed + 2)
    return Z, Z @ W_X.T, Z @ W_Y.T


def saddle_q_mode(s, om_x, om_y, lam, beta, D, c2):
    """The positive root of the note's per-mode saddle equation at large N (gamma = D/N -> 0):
    1/q = lam/om_x - (lam D / c2) om_y / (q + tau_eff / s)^2, tau_eff = lam D / (beta c2).
    The left side falls from +inf to 0 and the right side rises, so the root is unique."""
    tau_eff = lam * D / (beta * c2)

    def f(q):
        return 1.0 / q - lam / om_x + (lam * D / c2) * om_y / (q + tau_eff / s) ** 2

    hi = 1.0
    while f(hi) > 0:
        hi *= 2.0
    return scipy.optimize.brentq(f, 1e-14, hi, xtol=1e-15, rtol=1e-15)


def solve_gain(X, Y, lam, beta, gain):
    cfg = MeanFieldConfig(beta=beta)
    return solve(
        torch.tensor(X), torch.tensor(Y), 1, lam, 0.0, identity, 1.0, cfg,
        log=silent, readout_gain=gain,
    )  # fmt: skip


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


# ----------------------------------------------------------------------------- network_constants
def test_the_gain_divides_the_ridge_and_the_learning_prefactor_by_c_squared():
    base = network_constants(10.0, 0.7, 0.2, 40, 16)
    scaled = network_constants(10.0, 0.7, 0.2, 40, 16, readout_gain=4.0)
    assert scaled["alpha"] == pytest.approx(base["alpha"] / 16.0, rel=1e-15)
    assert scaled["learning_prefactor"] == pytest.approx(base["learning_prefactor"] / 16.0)
    assert scaled["prior_scale"] == base["prior_scale"]
    assert scaled["rate_tilt"] == base["rate_tilt"]


def test_c_squared_equal_to_D_gives_alpha_lambda_P_over_beta():
    D = 16
    c = readout_gain("sqrt_D_over_N", D)
    k = network_constants(10.0, 0.7, 0.0, 40, D, readout_gain=c)
    assert k["alpha"] == pytest.approx(0.7 * 40 / 10.0, rel=1e-14)
    assert k["learning_prefactor"] == pytest.approx(0.7 / (2 * D), rel=1e-14)


def test_the_default_gain_leaves_the_constants_bitwise_as_they_were():
    default = network_constants(3.0, 0.3, 0.1, 25, 7)
    assert default == network_constants(3.0, 0.3, 0.1, 25, 7, readout_gain=1.0)
    assert default["alpha"] == 0.3 * 25 * 7 / 3.0
    assert default["learning_prefactor"] == 0.5 * 0.3


# ----------------------------------------------------------------------------- per-mode oracle
@pytest.mark.parametrize(
    ("P", "D", "beta", "lam"),
    [(32, 16, 10.0, 1.0), (48, 24, 6.0, 0.7), (30, 10, 25.0, 1.5), (20, 20, 3.0, 1.0)],
)
def test_solve_matches_the_per_mode_oracle_at_the_gain_c_squared_equal_D(P, D, beta, lam):
    # N does not enter the action (it is per N), so the cases vary P, D, beta and lambda only.
    s, om_x, om_y = [1.2, 0.5, 0.2], [0.9, 1.1, 0.8], [1.0, 0.6, 1.4]
    Z, X, Y = mode_teacher(P, D, s, om_x, om_y, seed=D)
    q = [saddle_q_mode(*a, lam, beta, D, D) for a in zip(s, om_x, om_y, strict=True)]
    Phi_ref = Z @ np.diag(q) @ Z.T
    result = solve_gain(X, Y, lam, beta, readout_gain("sqrt_D_over_N", D))
    assert rel(result.Phi[-1].numpy(), Phi_ref) < 1e-8


@pytest.mark.parametrize("c2", [1.0, 4.0, 9.0])
def test_solve_matches_the_per_mode_oracle_at_other_gains(c2):
    P, D, beta, lam = 30, 12, 8.0, 1.0
    s, om_x, om_y = [1.0, 0.4], [1.0, 0.7], [0.8, 1.2]
    Z, X, Y = mode_teacher(P, D, s, om_x, om_y, seed=5)
    q = [saddle_q_mode(*a, lam, beta, D, c2) for a in zip(s, om_x, om_y, strict=True)]
    Phi_ref = Z @ np.diag(q) @ Z.T
    result = solve_gain(X, Y, lam, beta, c2**0.5)
    assert rel(result.Phi[-1].numpy(), Phi_ref) < 1e-8


def test_the_gain_matters_the_same_data_give_another_kernel_at_c_equal_1():
    P, D, beta, lam = 32, 16, 10.0, 1.0
    s, om_x, om_y = [1.2, 0.5, 0.2], [0.9, 1.1, 0.8], [1.0, 0.6, 1.4]
    _, X, Y = mode_teacher(P, D, s, om_x, om_y, seed=3)
    with_gain = solve_gain(X, Y, lam, beta, D**0.5).Phi[-1].numpy()
    without = solve_gain(X, Y, lam, beta, 1.0).Phi[-1].numpy()
    assert rel(without, with_gain) > 0.05


# ----------------------------------------------------------------------------- large-data theory
LD_BETA, LD_LAM, LD_WIDTHS = 10.0, 1.0, (1.0, 0.7, 0.4)


def large_data_problem(N, seed=0):
    """The large_data constants at width N: nu = alpha = 2, so P = 2N, D = N, beta 10, lambda 1."""
    P, D = 2 * N, N
    Z, W_X, W_Y = chk.teacher(np.random.default_rng(seed), P, D, LD_WIDTHS)
    return Z, W_X, W_Y, th.moments(Z, W_X, W_Y), D


def solved_phi(Z, W_X, W_Y, D):
    c = readout_gain("sqrt_D_over_N", D)
    return solve_gain(Z @ W_X.T, Z @ W_Y.T, LD_LAM, LD_BETA, c).Phi[-1].numpy()


def theory_phi(Z, m, N, D):
    Q = th.saddle_point(m, N, D, LD_BETA, LD_LAM, float(D))
    return Z @ Q @ Z.T


@pytest.mark.parametrize("N", [16, 32, 64])
def test_solve_is_the_limit_saddle_point_without_the_determinant_term(N):
    """The solve has no determinant term: it is the saddle point of the note's S^(sqrt D) with
    gamma = D / N -> 0, whatever N (the solve does not depend on N)."""
    Z, W_X, W_Y, m, D = large_data_problem(N)
    no_det = theory_phi(Z, m, N=10**9 * D, D=D)
    assert rel(solved_phi(Z, W_X, W_Y, D), no_det) < 1e-6  # measured 4e-9 to 2e-8


@pytest.mark.parametrize("N", [16, 32, 64])
def test_solve_differs_from_the_full_theory_at_gamma_one_by_the_determinant_term(N):
    """At the large_data ratio gamma = D / N = 1 the determinant term is an O(1) correction to
    Phi: the solve is not the limit theory of scripts/large_data_theory.py there."""
    Z, W_X, W_Y, m, D = large_data_problem(N)
    gap = rel(solved_phi(Z, W_X, W_Y, D), theory_phi(Z, m, N, D))
    assert 0.3 < gap < 1.0  # measured 0.60 to 0.78: solve above its prior's trace, theory below


def test_the_gap_to_the_full_theory_halves_with_gamma():
    """At fixed D the full theory's gamma = D / N -> 0 reaches the solve, linearly (the first
    halving, from gamma = 1, is still 2.4: the term is not yet in its linear regime)."""
    Z, W_X, W_Y, m, D = large_data_problem(32)
    phi = solved_phi(Z, W_X, W_Y, D)
    gaps = [rel(phi, theory_phi(Z, m, int(D / g), D)) for g in (1.0, 0.5, 0.25, 0.125, 0.0625)]
    ratios = [a / b for a, b in itertools.pairwise(gaps[1:])]
    assert all(1.8 < r < 2.3 for r in ratios), (gaps, ratios)


# ----------------------------------------------------------------------------- run_meanfield
def readout_config(readout):
    return Config(
        data=DataConfig(P=12, D_in=8),
        net=NetConfig(N=16, L=1, phi="id", readout=readout),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=0.0, beta=10.0, optimizer="sgld"),
        meanfield=MeanFieldConfig(n_points=10),
        device="cpu",
    )


def dataset_for(cfg):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(cfg.data.P, cfg.data.D_in, generator=g, **F64)
    y = torch.randn(cfg.data.P, cfg.data.d, generator=g, **F64)
    return Dataset(x=x, y=y, Q=None, period=None)


def run(cfg, root, net_readout=None):
    """run_meanfield on `cfg`, with a net built for `net_readout` (the config's by default: a net
    cannot be built for a readout that make_net does not know)."""
    net_cfg = cfg.net.model_copy(update={"readout": net_readout or cfg.net.readout})
    net = make_net(net_cfg, cfg.data.D_in, cfg.data.d, "cpu", torch.float64)
    return mf.run_meanfield(cfg, dataset_for(cfg), net, root, log=silent)


def test_run_meanfield_applies_the_gain_of_the_configs_readout(tmp_path):
    cfg = readout_config("sqrt_D_over_N")
    ds = dataset_for(cfg)
    direct = solve(
        ds.x[:10], ds.y[:10], 1, 0.5, 0.0, identity, 1.0,
        cfg.meanfield.model_copy(update={"beta": 10.0}), log=silent,
        readout_gain=cfg.data.d**0.5,
    )  # fmt: skip
    scaled = run(cfg, tmp_path / "sqrt")
    torch.testing.assert_close(scaled.Phi, direct.Phi, rtol=0, atol=0)
    unscaled = run(readout_config("N"), tmp_path / "n")
    assert (scaled.Phi - unscaled.Phi).abs().max() > 0


def test_run_meanfield_refuses_any_other_readout_value_by_name(tmp_path):
    cfg = readout_config("N")
    bad = cfg.model_copy(update={"net": cfg.net.model_copy(update={"readout": "mystery"})})
    with pytest.raises(ReadoutUnsupportedError, match="mystery"):
        run(bad, tmp_path, net_readout="N")
    assert not (tmp_path / "meanfield").exists()


def test_a_scaled_readout_has_its_own_solve_hash():
    assert meanfield_hash(readout_config("N")) != meanfield_hash(readout_config("sqrt_D_over_N"))


def test_the_n_readout_solve_is_bitwise_the_one_before_the_gain_existed(tmp_path):
    """The fixture holds Phi, Phi_hat and the hash of this config as the code before the readout
    gain existed produced them (generated from that commit's tree, see the issue's Record)."""
    cfg = Config(
        data=DataConfig(P=12, D_in=8),
        net=NetConfig(N=16, L=2, phi="id"),
        train=TrainConfig(weight_lambda=0.5, rate_lambda=0.1, beta=10.0, optimizer="sgld"),
        meanfield=MeanFieldConfig(n_points=10),
        device="cpu",
    )
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(12, 8, generator=gen, **F64)
    y = torch.randn(12, 8, generator=gen, **F64)
    net = make_net(cfg.net, 8, 8, "cpu", torch.float64)
    result = mf.run_meanfield(
        cfg, Dataset(x=x, y=y, Q=None, period=None), net, tmp_path, log=silent
    )
    pinned = torch.load(ROOT / "tests" / "fixtures" / "meanfield_exact_linear_readout_n.pt")
    assert meanfield_hash(cfg) == pinned["meanfield_hash"]
    assert torch.equal(result.Phi, pinned["Phi"])
    assert torch.equal(result.Phi_hat, pinned["Phi_hat"])


# ----------------------------------------------------------------------------- validation
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0.0, -2.0, 1e200, 1e-200])
def test_a_readout_gain_that_is_not_finite_positive_and_representable_is_refused(bad):
    # 1e200 and 1e-200 are finite, but c^2 overflows to inf or underflows to 0 (alpha would be 0
    # or a ZeroDivisionError).
    with pytest.raises(ValueError, match="readout gain"):
        network_constants(10.0, 0.7, 0.2, 40, 16, readout_gain=bad)
    X, Y = torch.randn(6, 4, **F64), torch.randn(6, 4, **F64)
    with pytest.raises(ValueError, match="readout gain"):
        solve(X, Y, 1, 0.7, 0.0, identity, 1.0, MeanFieldConfig(beta=1.0), log=silent,
              readout_gain=bad)  # fmt: skip


def test_the_refusal_names_the_value():
    with pytest.raises(ValueError, match="-2.0"):
        network_constants(10.0, 0.7, 0.2, 40, 16, readout_gain=-2.0)


# ----------------------------------------------------------------------------- provenance
def solve_into(root, gain, cfg=None):
    g = torch.Generator().manual_seed(4)
    X, Y = torch.randn(8, 5, generator=g, **F64), torch.randn(8, 5, generator=g, **F64)
    return solve(
        X, Y, 1, 0.6, 0.0, identity, 1.0, cfg or MeanFieldConfig(beta=3.0), log=silent,
        checkpoint_dir=root, config_hash="h", readout_gain=gain,
    )  # fmt: skip


def test_final_pt_records_the_gain_and_the_effective_constants(tmp_path):
    solve_into(tmp_path, gain=2.0)
    saved = torch.load(tmp_path / "final.pt", weights_only=True)
    k = network_constants(3.0, 0.6, 0.0, 8, 5, readout_gain=2.0)
    assert saved["readout_gain"] == 2.0
    assert saved["alpha"] == k["alpha"]
    assert saved["learning_prefactor"] == k["learning_prefactor"]


def test_a_final_pt_of_another_gain_is_refused_not_returned(tmp_path):
    solve_into(tmp_path, gain=2.0)
    with pytest.raises(StaleCacheError, match="readout_gain"):
        solve_into(tmp_path, gain=1.0)
    again = solve_into(tmp_path, gain=2.0)  # the same gain still loads
    assert again.Phi.shape == (1, 8, 8)


def test_a_final_pt_with_other_effective_constants_is_refused(tmp_path):
    solve_into(tmp_path, gain=1.0)
    with pytest.raises(StaleCacheError, match="alpha"):
        solve_into(tmp_path, gain=1.0, cfg=MeanFieldConfig(beta=3.0, alpha=0.123))


def test_a_final_pt_written_before_the_gain_was_recorded_counts_as_gain_one(tmp_path):
    solve_into(tmp_path, gain=1.0)
    saved = torch.load(tmp_path / "final.pt", weights_only=True)
    for key in ("readout_gain", "alpha", "learning_prefactor"):
        del saved[key]
    torch.save(saved, tmp_path / "final.pt")
    assert solve_into(tmp_path, gain=1.0).Phi.shape == (1, 8, 8)
    with pytest.raises(StaleCacheError, match="readout_gain"):
        solve_into(tmp_path, gain=2.0)


def test_the_exp_solve_stage_runs_a_large_data_tiny_experiment(tmp_path):
    exp = preset("large_data_tiny")
    exp = exp.model_copy(
        update={
            "meanfield": exp.meanfield.model_copy(update={"n_points": 16}),
            "axes": {"net.N": [8], "net.B": [1]},
        }
    )
    save_exp(exp, tmp_path)
    assert main(["exp", "run", str(tmp_path), "--index", "0"]) == 0
    assert main(["exp", "run", str(tmp_path), "--index", "0", "--stage", "solve"]) == 0
    assert list(tmp_path.rglob("meanfield/final.pt"))
