"""The spatial mean-field inputs built from a config (`fct.spatial_meanfield`): the spectra, the
output kernel and Phi0 are those of the kernels the run SAMPLES (K under "whitened", the floored
prior S_floored^2 under "penalty").

References: `linear_theory.network_parameters` and `ansatz_free_kernel` (which call the same
`fct.spatial.sampled_spectrum` as the code under test, so they pin the ring's dictionary and the
solve, not the spectrum rule) and, for the rule itself, eigenvalues computed here from
`fct.spatial`'s K and its floor: eigvalsh of K, and of V max(lam, floor) V^T for the penalty.
"""

import dataclasses

import pytest
import torch

import fct.linear_meanfield as lin
from fct import linear_theory as lt
from fct import spatial_meanfield as sm
from fct.config import Config
from fct.data import make_dataset, task_dims
from fct.exp import get_setting, preset, setting_config, with_axes
from fct.meanfield import config_linear_problem
from fct.spatial import build_spaces

CPU64 = {"device": "cpu", "dtype": torch.float64}
PENALTY, WHITENED = 0, 3  # the diagonal settings of linear_ring_tiny


def tiny_ring(index: int) -> Config:
    exp = preset("linear_ring_tiny")
    return setting_config(exp, get_setting(exp, index))


def phase_config(L: int = 1, parametrisation: str = "penalty", min_rel_eig: float = 0.3) -> Config:
    """A small phase_transition setting: random embeddings, d = 2, lambda_max 0.5, every kernel
    non-scalar (length scale 0.15). `min_rel_eig` is large enough that every population has
    floored modes, so that the penalty's kernels differ from K."""
    base = preset("phase_transition").model_copy(
        update={
            "N": 12, "P": 16, "device": "cpu", "lr": 0.01 / 12,
            "linear_teacher": preset("tiny").linear_teacher.model_copy(update={"n_features": 8}),
        }
    )  # fmt: skip
    exp = with_axes(base, {"spatial.d": [2], "spatial.lambda_max": [0.5], "net.L": [L]})
    cfg = setting_config(exp, get_setting(exp, 0))
    spatial = cfg.spatial.model_copy(
        update={"parametrisation": parametrisation, "min_rel_eig": min_rel_eig}
    )
    net = cfg.net.model_copy(update={"init": "prior"}) if parametrisation == "whitened" else cfg.net
    return cfg.model_copy(update={"spatial": spatial, "net": net})


def parametrisation_of(cfg: Config) -> str:
    return cfg.spatial.parametrisation


def dataset_of(cfg: Config):
    return make_dataset(cfg.data, torch.device("cpu"), torch.float64)


def expanded(spec: lin.Spectrum, N: int) -> torch.Tensor:
    """The positive eigenvalues of a spectrum with multiplicity, ascending."""
    counts = torch.round(spec.weights * N).long()
    assert torch.allclose(counts.to(torch.float64) / N, spec.weights, atol=1e-12)
    return torch.repeat_interleave(spec.values, counts)


def positive_sorted(eig: torch.Tensor) -> torch.Tensor:
    eig = torch.sort(eig).values
    return eig[eig > 1e-12 * eig.max()]


def sampled(pop, parametrisation: str) -> torch.Tensor:
    """The kernel a population is sampled from, rebuilt here from K and the floor: K itself, or
    V max(lam, floor) V^T under the penalty."""
    if parametrisation == "whitened":
        return pop.K
    lam, V = torch.linalg.eigh(pop.K)
    return (V * lam.clamp(min=pop.report.floor)) @ V.T


@pytest.mark.parametrize("index", [PENALTY, WHITENED])
def test_ring_spectrum_is_network_parameters_lambda_with_multiplicity(index):
    cfg = tiny_ring(index)
    ds = dataset_of(cfg)
    lam = torch.as_tensor(lt.network_parameters(cfg, ds).lam, **CPU64)
    spec = sm.spatial_meanfield_inputs(cfg, ds).kernels.hidden[0]
    ref = positive_sorted(lam)
    got = expanded(spec, cfg.net.N)
    assert got.shape == ref.shape
    assert (got - ref).abs().max() < 1e-12
    pop = build_spaces(cfg.spatial, m=4, N=cfg.net.N, L=1, n_out=4)[0].post
    direct = positive_sorted(torch.linalg.eigvalsh(sampled(pop, parametrisation_of(cfg))))
    assert (got - direct).abs().max() < 1e-10
    # The ring's eigenvalues are grouped exactly: N / 2 + 1 distinct values, not N.
    assert spec.values.numel() <= cfg.net.N // 2 + 1


@pytest.mark.parametrize("parametrisation", ["penalty", "whitened"])
def test_random_embedding_spectra_and_kernels_are_the_sampled_ones(parametrisation):
    cfg = phase_config(parametrisation=parametrisation)
    ds = dataset_of(cfg)
    m, n = task_dims(cfg.data)
    spaces = build_spaces(cfg.spatial, m=m, N=cfg.net.N, L=1, n_out=n)
    inp, hidden, out = spaces[0].pre, spaces[0].post, spaces[1].post
    for pop in (inp, hidden, out):
        assert pop.report.n_floored > 0  # the penalty's kernel is not K in any population
    assert (out.K - out.K[0, 0] * torch.eye(n, **CPU64)).abs().max() > 1e-3  # non-scalar
    inputs = sm.spatial_meanfield_inputs(cfg, ds)
    ref = positive_sorted(torch.linalg.eigvalsh(sampled(hidden, parametrisation)))
    got = expanded(inputs.kernels.hidden[0], cfg.net.N)
    assert got.shape == ref.shape
    assert (got - ref).abs().max() < 1e-10
    K_out = inputs.kernels.output
    rebuilt = (K_out.eigvecs * K_out.eigvals) @ K_out.eigvecs.T
    assert (rebuilt - sampled(out, parametrisation)).abs().max() < 1e-10
    assert (inputs.K_in - sampled(inp, parametrisation)).abs().max() < 1e-12
    other = "whitened" if parametrisation == "penalty" else "penalty"
    assert (sampled(inp, other) - sampled(inp, parametrisation)).abs().max() > 1e-3
    assert (sampled(out, other) - sampled(out, parametrisation)).abs().max() > 1e-3
    X = ds.x.to(torch.float64)
    expected = X @ sampled(inp, parametrisation) @ X.T / m
    assert (inputs.Phi0 - expected).abs().max() < 1e-10


def test_penalty_floors_the_spectrum_and_whitened_does_not():
    # min_rel_eig larger than the smallest relative eigenvalue, so the floor binds.
    cfg = phase_config()
    spatial = cfg.spatial.model_copy(update={"min_rel_eig": 0.1})
    cfg = cfg.model_copy(update={"spatial": spatial})

    def hidden(c: Config) -> lin.Spectrum:
        return sm.spatial_meanfield_inputs(c, dataset_of(c)).kernels.hidden[0]

    pen = hidden(cfg)
    assert pen.values.min() >= 0.1 * pen.values.max() * (1 - 1e-12)
    white = cfg.model_copy(
        update={
            "spatial": spatial.model_copy(update={"parametrisation": "whitened"}),
            "net": cfg.net.model_copy(update={"init": "prior"}),
        }
    )
    assert hidden(white).values.min() < pen.values.min()


def test_consecutive_layers_share_a_population():
    cfg = phase_config(L=2)
    ds = dataset_of(cfg)
    m, n = task_dims(cfg.data)
    spaces = build_spaces(cfg.spatial, m=m, N=cfg.net.N, L=2, n_out=n)
    assert spaces[0].post is spaces[1].pre and spaces[1].post is spaces[2].pre
    hidden = sm.spatial_meanfield_inputs(cfg, ds).kernels.hidden
    assert len(hidden) == 2
    for l in range(2):
        ref = positive_sorted(
            torch.linalg.eigvalsh(spaces[l].post.S_floored @ spaces[l].post.S_floored)
        )
        assert (expanded(hidden[l], cfg.net.N) - ref).abs().max() < 1e-10
    # Random embeddings differ per population, so the two layers' spectra are not the same.
    assert (expanded(hidden[0], cfg.net.N) - expanded(hidden[1], cfg.net.N)).abs().max() > 1e-6


def test_grid_layers_have_the_same_spectrum():
    cfg = tiny_ring(PENALTY)
    cfg = cfg.model_copy(update={"net": cfg.net.model_copy(update={"L": 2})})
    hidden = sm.spatial_meanfield_inputs(cfg, dataset_of(cfg)).kernels.hidden
    assert torch.equal(hidden[0].values, hidden[1].values)


def test_refuses_a_config_without_a_spatial_section():
    cfg = tiny_ring(PENALTY).model_copy(update={"spatial": None})
    with pytest.raises(ValueError, match="spatial"):
        sm.spatial_meanfield_inputs(cfg, dataset_of(cfg))


def test_refuses_a_nonlinear_network():
    cfg = tiny_ring(PENALTY)
    relu = cfg.model_copy(update={"net": cfg.net.model_copy(update={"phi": "relu"})})
    with pytest.raises(ValueError, match="phi"):
        sm.spatial_meanfield_inputs(relu, dataset_of(cfg))


def test_refuses_a_dataset_of_the_wrong_size():
    cfg = tiny_ring(PENALTY)
    ds = dataset_of(cfg)
    bad = dataclasses.replace(ds, x=ds.x[:-1], y=ds.y[:-1])
    with pytest.raises(ValueError, match="dataset"):
        sm.spatial_meanfield_inputs(cfg, bad)


@pytest.mark.parametrize("index", [PENALTY, WHITENED])
def test_l1_solve_from_the_inputs_is_the_ansatz_free_kernel(index):
    """The ring at L = 1 and gamma = 0 (the master equation's case): the problem of
    `config_linear_problem` with Phi0 and the spatial kernels replaced by the built inputs, solved
    at the config's own settings. C~ = C + delta I in the ring dictionary."""
    cfg = tiny_ring(index)
    ds = dataset_of(cfg)
    # The isotropic constants come from the config without its spatial section and the inputs
    # are put in by hand, so this tests the inputs alone, not `config_linear_problem`'s wiring
    # (tests/test_meanfield_spatial.py).
    prob, settings = config_linear_problem(cfg.model_copy(update={"spatial": None}), ds)
    inputs = sm.spatial_meanfield_inputs(cfg, ds)
    prob = dataclasses.replace(prob, Phi0=inputs.Phi0, spatial=inputs.kernels, gamma=0.0)
    C = lin.solve_linear(prob, settings).Phi[0]
    net = lt.network_parameters(cfg, ds)
    C_tilde = torch.as_tensor(lt.ansatz_free_kernel(cfg, ds), **CPU64)
    err = (C + net.delta * torch.eye(net.P, **CPU64) - C_tilde).norm() / C_tilde.norm()
    assert err < 1e-8


def test_phi0_is_built_on_the_first_n_points():
    cfg = phase_config()
    ds = dataset_of(cfg)
    full = sm.spatial_meanfield_inputs(cfg, ds)
    part = sm.spatial_meanfield_inputs(cfg, ds, n_points=5)
    assert part.Phi0.shape == (5, 5)
    assert (part.Phi0 - full.Phi0[:5, :5]).abs().max() < 1e-12
    for bad in (0, cfg.data.P + 1):
        with pytest.raises(ValueError, match="n_points"):
            sm.spatial_meanfield_inputs(cfg, ds, n_points=bad)


def test_linear_problem_refuses_a_phi0_of_other_points_than_y():
    cfg = tiny_ring(PENALTY)
    ds = dataset_of(cfg)
    prob, _ = config_linear_problem(cfg.model_copy(update={"spatial": None}), ds)
    inputs = sm.spatial_meanfield_inputs(cfg, ds, n_points=5)
    with pytest.raises(ValueError, match="Phi0"):
        dataclasses.replace(prob, Phi0=inputs.Phi0)
