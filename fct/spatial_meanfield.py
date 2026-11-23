"""The spatial inputs of the exact linear mean field, built from a `Config` and its dataset.

`spatial_meanfield_inputs` is pure: no file access, no solve. It gives `LinearProblem` the three
things the spectral solver needs beyond the isotropic constants: one `Spectrum` per hidden
population, the `OutputKernel`, and Phi0 = X K_in X^T / D_in. A separate module because
`fct.meanfield` is the sampled solver's and `fct.linear_theory` is numpy theory of the ring; this
joins `fct.spatial`'s populations to `fct.linear_meanfield`'s types.

Every kernel is the one the run SAMPLES (latex/notes/linear_meanfield_iteration.tex,
eq:spectrum-source): K itself under `spatial.parametrisation = "whitened"`, and under "penalty"
the floored prior N(0, M^{-1}), with M^{-1} = S_floored^2, after any lambda_max rescaling. The
amplitude 1 / train.weight_lambda of Cov(W) is not in the kernels: it is the solver's
`prior_scale` (`fct.meanfield.config_linear_problem`).

The rule for the hidden spectra is `fct.linear_theory.sampled_spectrum`, which the ring theory's
`network_parameters` uses too. A d = 1 grid population is a ring and gets its exact circulant
spectrum (N / 2 + 1 distinct values, no eigh round-off); any other population (a random
embedding, d > 1) gets `eigvalsh`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fct.config import Config
from fct.data import task_dims
from fct.linear_meanfield import OutputKernel, SpatialKernels, Spectrum, input_kernel
from fct.linear_theory import sampled_spectrum
from fct.spatial import LayerSpace, Population, build_spaces
from fct.tasks import Dataset

F64 = torch.float64


@dataclass(frozen=True)
class SpatialMeanfieldInputs:
    """`kernels` for `LinearProblem.spatial`, `Phi0` for `LinearProblem.Phi0`, and the sampled
    input kernel `K_in` (m x m) that Phi0 was built from."""

    kernels: SpatialKernels
    Phi0: torch.Tensor  # (P, P)
    K_in: torch.Tensor  # (D_in, D_in)


def sampled_kernel(pop: Population, floored: bool) -> torch.Tensor:
    """The kernel the population's weights are sampled from, as a symmetric float64 matrix: K,
    or under the penalty the floored prior S_floored^2 = M^{-1}."""
    K = pop.S_floored @ pop.S_floored if floored else pop.K
    return 0.5 * (K + K.mT).to(F64)


def _is_ring(cfg: Config) -> bool:
    """Hidden units evenly spaced on a circle: the kernel is circulant."""
    return cfg.spatial.d == 1 and cfg.spatial.hidden.embedding.kind == "grid"


def _check_inputs(cfg: Config, dataset: Dataset) -> None:
    if cfg.spatial is None:
        raise ValueError("the spatial mean-field inputs need a spatial prior; cfg.spatial is None")
    if cfg.net.phi != "id":
        raise ValueError(f"the exact linear mean field needs net.phi = 'id', got {cfg.net.phi!r}")
    m, n = task_dims(cfg.data)
    for name, data, cols in (("x", dataset.x, m), ("y", dataset.y, n)):
        if tuple(data.shape) != (cfg.data.P, cols):
            raise ValueError(
                f"dataset.{name} has shape {tuple(data.shape)}, expected {(cfg.data.P, cols)} "
                "(data.P rows)"
            )


def hidden_spectra(cfg: Config, layers: list[LayerSpace]) -> tuple[Spectrum, ...]:
    """One `Spectrum` per hidden population (layer l's `post`, which is layer l + 1's `pre`)."""
    floored, ring = not cfg.is_whitened, _is_ring(cfg)
    return tuple(
        Spectrum.of(torch.as_tensor(sampled_spectrum(layer.post, floored, ring), dtype=F64))
        for layer in layers[:-1]
    )


def spatial_meanfield_inputs(cfg: Config, dataset: Dataset) -> SpatialMeanfieldInputs:
    """The spatial kernels and Phi0 of the exact linear mean field for `cfg` and its dataset.
    ValueError for a config without a spatial section, with net.phi != 'id', or a dataset whose
    shape is not the config's."""
    _check_inputs(cfg, dataset)
    m, n_out = task_dims(cfg.data)
    layers = build_spaces(cfg.spatial, m=m, N=cfg.net.N, L=cfg.net.L, n_out=n_out)
    floored = not cfg.is_whitened
    K_in = sampled_kernel(layers[0].pre, floored)
    kernels = SpatialKernels(
        hidden=hidden_spectra(cfg, layers),
        output=OutputKernel.of(sampled_kernel(layers[-1].post, floored)),
    )
    X = torch.as_tensor(dataset.x, dtype=F64)
    return SpatialMeanfieldInputs(kernels, input_kernel(X, K_in), K_in)
