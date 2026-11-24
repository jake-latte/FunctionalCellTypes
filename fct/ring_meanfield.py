"""The exact finite-data spatial mean-field solve, read as the ring theory's tuning-map spectra.

`fct.linear_meanfield.spatial_solution` gives, for each distinct eigenvalue lambda_j of the hidden
kernel, the second moment Phi_j (r x r, on the range basis V_r) of every spatial mode with that
eigenvalue. The spectrum monitor measures the power of the tuning map t_k = u_k^T h at frequency q
(unitary DFT, `fct.spectrum.mode_spectra`), whose mean for a circulant law is the eigenvalue of
the map's covariance at q, i.e. the k-th diagonal entry of mode q's moment in the frame U:

    D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k,     lambda_{j(q)} = lambda_q,

which is phi_{1,q,k} of eq:scalar-K in latex/notes/linear_meanfield_iteration.tex (sec:spatial).
`predicted_spectra`'s d_q is the same quantity in the shared basis at gamma = 0, so the two must
agree there (the note's paragraph "eq:linear-soln and predicted_spectra"); at the config's
gamma = D_out / N the difference is the readout determinant term that `predicted_spectra` omits.

The frame U and the spectrum lambda_q (DFT order) are the ring theory's (`theory_frame`,
`network_parameters`): both the theory and `spatial_meanfield_inputs` take lambda_q from
`fct.spatial.sampled_spectrum`, so each lambda_q is one of the solution's values to round-off.

Reading only the diagonal is the whole solution when the solve is diagonal in U: its range lies
in span(U) and every Phi_j is diagonal there. That holds for an orthonormal teacher, where
X X^T and Y Y^T are both proportional to Z Z^T, and not for a general one, so `mode_power`
checks both and raises otherwise (`DIAGONAL_RTOL`).

A solve already cached by the experiment's solve stage (`fct.meanfield.TheorySolve`) saves C,
the plain Phi and the tilts but not the per-mode moments; `cached_theory_spectra` rebuilds them
with `spatial_solution` at the saved point and checks that they give back the saved kernels.

Pure computation, except that `solve_spectra` runs the solve (no file access).
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import torch

import fct.linear_meanfield as lin
from fct.config import Config
from fct.linear_ring import Law, law_statistics, statistic_label, statistic_list
from fct.linear_theory import network_parameters, theory_frame
from fct.meanfield import TheorySolve, config_linear_problem
from fct.tasks import Dataset

# lambda_q and the solution's values come from the same `sampled_spectrum`; a q is matched to a
# value within this relative distance, and anything farther means a different spectrum.
MATCH_RTOL = 1e-12
# For an orthonormal teacher the solve is diagonal in U up to round-off (4e-13 relative measured on
# linear_ring_tiny and linear_ring); a teacher that breaks the shared basis gives off-diagonal
# moments and a range outside span(U) of order one. 1e-9 lies between the two with room on both
# sides.
DIAGONAL_RTOL = 1e-9
# The saved tilts are G(Phi) of the solve's last sweep, which equal the iterate the saved C was
# computed from to within the solve's residual (linear_tol 1e-10 on the presets), so the kernels
# rebuilt from them match the saved ones to about that or better (measured 2e-14 on
# linear_ring_tiny, 3e-13 on linear_ring and linear_ring_equivalence). A cache of another problem
# (another config, data or spectrum) misses by orders of magnitude more: even a 1% change of C
# gives an error of 1e-2. 1e-6 lies far from both.
REBUILD_RTOL = 1e-6


def _value_index(values: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """(N,) index into `values` of each lambda_q; -1 for a lambda_q the solution dropped as a
    round-off zero (`lin.SPECTRUM_RTOL`), whose mode carries no power."""
    top = max(values.max(), lam.max())
    nearest = np.abs(values[None, :] - lam[:, None]).argmin(axis=1)
    matched = np.abs(values[nearest] - lam) <= MATCH_RTOL * top
    dropped = np.abs(lam) <= lin.SPECTRUM_RTOL * top
    stray = ~(matched | dropped)
    if stray.any():
        raise ValueError(
            f"lambda_q at q = {np.flatnonzero(stray).tolist()} ({lam[stray][:3].tolist()} ...) is "
            "not among the solution's spectral values: the solve used another spectrum"
        )
    return np.where(matched, nearest, -1)


def mode_power(
    solution: lin.SpatialSolution, lam: np.ndarray, U: np.ndarray, layer: int = 0
) -> np.ndarray:
    """(K, N): the mean tuning-map power D[k, q] = u_k^T V_r Phi_{j(q)} V_r^T u_k of hidden
    `layer` of `solution`, for the spectrum `lam` (N,) in DFT order and the frame U (P, K)."""
    V_r = solution.V_r.detach().cpu().numpy()
    if U.ndim != 2 or U.shape[0] != V_r.shape[0]:
        raise ValueError(
            f"the frame U must have P = {V_r.shape[0]} rows (one per data point), got {U.shape}"
        )
    modes = solution.modes[layer]
    blocks = modes.blocks.detach().cpu().numpy()
    index = _value_index(modes.values.detach().cpu().numpy(), np.asarray(lam, dtype=np.float64))
    proj = U.T @ V_r  # (K, r)
    moments = np.einsum("kr,jrs,ls->jkl", proj, blocks, proj)  # (distinct values, K, K)
    _check_diagonal_in_frame(moments, V_r, U)
    per_value = np.einsum("jkk->kj", moments)  # (K, distinct values)
    return np.where(index >= 0, per_value[:, np.maximum(index, 0)], 0.0)


def _check_diagonal_in_frame(moments: np.ndarray, V_r: np.ndarray, U: np.ndarray) -> None:
    """Raise unless the solve's range lies in span(U) and every per-value moment (j, K, K) in
    the frame is diagonal, both to DIAGONAL_RTOL: otherwise D[k, q] would drop part of it."""
    outside = np.linalg.norm(V_r - U @ (U.T @ V_r))
    if outside > DIAGONAL_RTOL * np.sqrt(V_r.shape[1]):
        raise ValueError(
            f"the solve's range is not in the span of the frame U (|V_r - U U^T V_r| = "
            f"{outside:.3g}): the spectra in U would miss part of the solution"
        )
    # each off-diagonal entry against the geometric mean of its two diagonal entries, the bound a
    # PSD matrix puts on it (|M_kl| <= sqrt(M_kk M_ll)); the tiny floor keeps 0 / 0 at 0
    diag = np.abs(np.einsum("jkk->jk", moments))
    scale = np.sqrt(diag[:, :, None] * diag[:, None, :])
    off = np.abs(moments * (1.0 - np.eye(U.shape[1])))
    worst = float((off / np.maximum(scale, np.finfo(float).tiny)).max())
    if worst > DIAGONAL_RTOL:
        raise ValueError(
            f"the solve is not diagonal in the frame U (largest off-diagonal moment {worst:.3g} of "
            "the diagonal): the teacher breaks the shared basis, so the spectra in U are not the "
            "solution"
        )


def theory_spectra(cfg: Config, dataset: Dataset, solution: lin.SpatialSolution) -> np.ndarray:
    """(K, N): `mode_power` of a one-hidden-layer solve of cfg on all of its P points, in the ring
    theory's spectrum and frame, i.e. on the axes of `predicted_spectra(cfg, dataset).d`."""
    if len(solution.modes) != 1:
        raise ValueError(
            f"the ring theory has one hidden layer; the solve has {len(solution.modes)}"
        )
    if solution.V_r.shape[0] != cfg.data.P:
        raise ValueError(
            f"the solve is on {solution.V_r.shape[0]} points, the theory on all data.P = "
            f"{cfg.data.P} (meanfield n_points)"
        )
    lam = network_parameters(cfg, dataset).lam
    return mode_power(solution, lam, theory_frame(cfg, dataset).U)


class RingSolve(NamedTuple):
    D: np.ndarray  # (K, N) tuning-map spectra, on the axes of `predicted_spectra(...).d`
    gamma: float  # the readout weight the solve was run at


def solve_spectra(
    cfg: Config, dataset: Dataset, gamma: float | None = None, tol: float | None = None
) -> RingSolve:
    """The tuning-map spectra of the exact spatial solve of cfg (`config_linear_problem`) and the
    gamma it was solved at: the config's own D_out / N unless `gamma` is given (0 is the theory's
    N -> infinity limit), to the residual `tol` (the config's linear_tol if None)."""
    problem, settings = config_linear_problem(cfg, dataset)
    if gamma is not None:
        problem = replace(problem, gamma=gamma)
    if tol is not None:
        settings = replace(settings, tol=tol)
    point = lin.solve_linear(problem, settings)
    return RingSolve(
        theory_spectra(cfg, dataset, lin.spatial_solution(problem, point)), problem.gamma
    )


class IdentityError(NamedTuple):
    max_relative: float  # max |solved / predicted - 1| over the resolved frequencies
    dropped_share: float  # largest share of a mode's predicted power on the unresolved ones


def identity_error(solved: np.ndarray, predicted: np.ndarray, lam: np.ndarray) -> IdentityError:
    """How far two spectra (K, N) differ, on the frequencies the solve resolves: those with
    lambda_q above lin.SPECTRUM_RTOL times the largest. The solve takes the others as exact zeros
    (`Spectrum.of`), while `predicted_spectra` keeps their round-off-sized power (1e-19 of the
    top on a smooth kernel), so a relative error there is 1 by construction; their share of the
    predicted power is returned instead. ValueError if the solve has power where the prediction
    has none."""
    resolved = lam > lin.SPECTRUM_RTOL * lam.max()
    stray = (predicted == 0) & (solved != 0)
    if stray.any():
        raise ValueError(
            f"the solve has power {np.abs(solved[stray]).max():.3g} where the prediction "
            "predicts zero"
        )
    compared = resolved[None, :] & (predicted > 0)
    relative = np.abs(solved[compared] / predicted[compared] - 1)
    dropped = predicted[:, ~resolved].sum(axis=1) / predicted.sum(axis=1)
    return IdentityError(float(relative.max()), float(dropped.max()))


class StatisticRatio(NamedTuple):
    statistic: str  # `statistic_label`, or "q0 power, mode 1"
    solved: float
    predicted: float
    ratio: float  # solved / predicted


def compare_statistics(law: Law, solved: np.ndarray, predicted: np.ndarray) -> list[StatisticRatio]:
    """The ring analysis's statistics (`law_statistics`: lag1, lagl, band per mode, the mode-1/2
    band ratio, over the law's kept frequencies) of two spectra (K, N), then the q = 0 power of
    mode 1, each as solved / predicted."""
    stats = law_statistics(law)
    a = stats(torch.as_tensor(solved)).numpy()
    b = stats(torch.as_tensor(predicted)).numpy()
    labels = [statistic_label(s, law.ell) for s in statistic_list(solved.shape[0])]
    rows = [
        StatisticRatio(name, float(x), float(y), float(x / y)) for name, x, y in zip(labels, a, b)
    ]
    q0 = StatisticRatio(
        "q0 power, mode 1", float(solved[0, 0]), float(predicted[0, 0]),
        float(solved[0, 0] / predicted[0, 0]),
    )  # fmt: skip
    return rows + [q0]


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def theory_point(theory: TheorySolve) -> lin.Point:
    """A cached solve as the `lin.Point` `spatial_solution` reads: its K-weighted C and, as the
    tilts, the saved G(C) of its last sweep (the iterate itself is not saved; at the fixed point
    the two agree to the solve's residual)."""
    return lin.Point(
        Phi_hat=theory.Phi_hat,
        Phi=theory.C,
        Phi_hat_new=theory.Phi_hat,
        resid=np.full(theory.C.shape[0], np.nan),
    )


def cached_theory_spectra(cfg: Config, dataset: Dataset, theory: TheorySolve) -> np.ndarray:
    """(K, N): `theory_spectra` of the cached theory solve of cfg (`load_theory_meanfield`), its
    per-mode moments rebuilt by `spatial_solution` at the saved point. ValueError unless the
    rebuilt C and plain Phi give back the saved ones to REBUILD_RTOL (a cache of another problem
    would not), or for a solve without a spatial prior."""
    if theory.spatial is None:
        raise ValueError(
            "the cached solve has no spatial prior, so it has no tuning-map spectra; the ring "
            "theory needs the spatial solve"
        )
    problem, _ = config_linear_problem(cfg, dataset)
    solution = lin.spatial_solution(problem, theory_point(theory))
    errors = {
        "C": _relative(solution.C, theory.C),
        "Phi": _relative(solution.Phi, theory.Phi),
    }
    # `not <=`, so that a NaN error (a NaN in the cache) fails too
    if any(not (err <= REBUILD_RTOL) for err in errors.values()):
        found = ", ".join(f"{name} {err:.3g}" for name, err in errors.items())
        raise ValueError(
            f"the cached theory does not rebuild from cfg's problem (relative error {found}, "
            f"above {REBUILD_RTOL:g}): it is a solve of another config or data"
        )
    return theory_spectra(cfg, dataset, solution)
