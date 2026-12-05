"""The spatial inputs of the exact linear mean field, built from a `Config` and its dataset.

`spatial_meanfield_inputs` is pure: no file access, no solve. It gives `LinearProblem` the three
things the spectral solver needs beyond the isotropic constants: one `Spectrum` per hidden
population, the `OutputKernel`, and Phi0 = X K_in X^T / D_in on the first `n_points` training
points (all P by default; the points `config_linear_problem` solves on). A separate module because
`fct.meanfield` is the sampled solver's and `fct.linear_theory` is numpy theory of the ring; this
joins `fct.spatial`'s populations to `fct.linear_meanfield`'s types.

Every kernel is the one the run SAMPLES (latex/notes/linear_meanfield_iteration.tex,
eq:spectrum-source): K itself under `spatial.parametrisation = "whitened"`, and under "penalty"
the floored prior N(0, M^{-1}), with M^{-1} = S_floored^2, after any lambda_max rescaling. The
amplitude 1 / train.weight_lambda of Cov(W) is not in the kernels: it is the solver's
`prior_scale` (`fct.meanfield.config_linear_problem`).

The rule for the hidden spectra is `fct.spatial.sampled_spectrum`, which the ring theory's
`network_parameters` uses too. A d = 1 grid population is a ring and gets its exact circulant
spectrum (N / 2 + 1 distinct values, no eigh round-off); any other population (a random
embedding, d > 1) gets `eigvalsh`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import fct.linear_meanfield as lin
from fct.config import Config, refuse_bias, refuse_online
from fct.data import check_dataset_sizes, task_dims
from fct.linear_meanfield import OutputKernel, SpatialKernels, Spectrum
from fct.spatial import LayerSpace, Population, build_spaces, sampled_spectrum
from fct.tasks import Dataset


@dataclass(frozen=True)
class SpatialMeanfieldInputs:
    """`kernels` for `LinearProblem.spatial`, `Phi0` for `LinearProblem.Phi0`, and the sampled
    input kernel `K_in` (m x m) that Phi0 was built from."""

    kernels: SpatialKernels
    Phi0: torch.Tensor  # (n_points, n_points)
    K_in: torch.Tensor  # (D_in, D_in)


def sampled_kernel(pop: Population, floored: bool) -> torch.Tensor:
    """The kernel the population's weights are sampled from, S S with S the square root the run
    draws with: S_floored (the penalty's prior, M^{-1}) if `floored`, else S (K itself, its
    round-off negatives clamped as the run clamps them)."""
    S = pop.S_floored if floored else pop.S
    K = S @ S
    # A product of symmetric matrices is symmetric only to round-off, and the kernel checks of
    # `input_kernel` and `OutputKernel.of` are on symmetry.
    return (0.5 * (K + K.mT)).to(lin.F64)


def _is_ring(cfg: Config) -> bool:
    """Hidden units evenly spaced on a circle: the kernel is circulant."""
    return cfg.spatial.d == 1 and cfg.spatial.hidden.embedding.kind == "grid"


def hidden_spectra(layers: list[LayerSpace], floored: bool, ring: bool) -> tuple[Spectrum, ...]:
    """One `Spectrum` per hidden population (layer l's `post`, which is layer l + 1's `pre`)."""
    return tuple(
        Spectrum.of(torch.as_tensor(sampled_spectrum(layer.post, floored, ring), dtype=lin.F64))
        for layer in layers[:-1]
    )


def spatial_meanfield_inputs(
    cfg: Config, dataset: Dataset, n_points: int | None = None
) -> SpatialMeanfieldInputs:
    """The spatial kernels and Phi0 of the exact linear mean field for `cfg` and its dataset,
    Phi0 on the first `n_points` points (None: all P). ValueError for a config without a spatial
    section, with net.phi != 'id', a dataset that is not the config's, or n_points outside 1..P;
    BiasUnsupportedError for a net with biases (net.bias); OnlineUnsupportedError for an online
    run (train.batch_size)."""
    refuse_bias(cfg.net, "the spatial mean field")
    refuse_online(cfg.train, "the spatial mean field")
    if cfg.spatial is None:
        raise ValueError("the spatial mean-field inputs need a spatial prior; cfg.spatial is None")
    if cfg.net.phi != "id":
        raise ValueError(f"the exact linear mean field needs net.phi = 'id', got {cfg.net.phi!r}")
    check_dataset_sizes(cfg, dataset)
    n_points = cfg.data.P if n_points is None else n_points
    if not 1 <= n_points <= cfg.data.P:
        raise ValueError(f"n_points must lie in 1..{cfg.data.P} (data.P), got {n_points}")
    m, n_out = task_dims(cfg.data)
    layers = build_spaces(cfg.spatial, m=m, N=cfg.net.N, L=cfg.net.L, n_out=n_out)
    floored = not cfg.is_whitened
    K_in = sampled_kernel(layers[0].pre, floored)
    kernels = SpatialKernels(
        hidden=hidden_spectra(layers, floored, _is_ring(cfg)),
        output=OutputKernel.of(sampled_kernel(layers[-1].post, floored)),
    )
    X = torch.as_tensor(dataset.x[:n_points], dtype=lin.F64)
    return SpatialMeanfieldInputs(kernels, lin.input_kernel(X, K_in), K_in)
