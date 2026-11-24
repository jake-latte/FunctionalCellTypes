"""The exact posterior (`fct.gibbs`) against the ring theory and the finite-gamma mean field.

The geometries are those of docs/results/ring_meanfield_vs_predicted_2026-11.md:
- the smoke geometry (`smoke_exp`): linear_ring_tiny at width N with box = N (hidden length scale
  2 sites), P = 32, m = n = 4, K = 2, the preset's data seed;
- the plan's geometry (`plan_exp`): linear_ring at N 64, box 64, P 256, m = n = 8, K 3, hidden
  length scale 4 sites, whitened.

Every statistic is read from the posterior mean spectrum (mean over chains and sweeps) and compared
with five denominators, each a deterministic spectrum (K, N):
- `predicted_spectra` (measured s_k^2 of the latents, the convention the repo uses);
- the same theory with the P -> infinity s_k^2 of latents U[0, a], `uniform_latent_s2`
  (P a^2 (3K + 1) / 12 on the mean direction, P a^2 / 12 on the contrasts): the "formula"
  denominator;
- the finite-gamma mean-field solve, `fct.ring_meanfield.solve_spectra` at the config's
  gamma = D_out / N (measured data, no choice of convention);
- the prior spectrum lambda_q sx2_k, under each convention for s_k^2.
A ratio's SE is the exact value's SE over the denominator. Pure functions; no file I/O.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import torch
from scipy.stats import chi2 as chi2_law
from torch import Tensor

from fct.config import Config
from fct.exp import ExpConfig, preset
from fct.gibbs import GibbsRun, chain_estimate
from fct.linear_ring import Law, law_statistics, statistic_label, statistic_list
from fct.linear_theory import solve_mode, theory_parameters, uniform_latent_s2
from fct.tasks import Dataset

SMOKE_BETA = 10.0
DENOMINATORS = ("predicted", "predicted_formula", "mean_field", "prior", "prior_formula")


def smoke_exp(N: int, beta: float = SMOKE_BETA, parametrisation: str = "whitened") -> ExpConfig:
    """linear_ring_tiny at width N and `beta`, box = N (length scale 2 sites), one setting."""
    tree = preset("linear_ring_tiny").model_dump()
    tree.update(
        N=N,
        beta=beta,
        description=f"smoke geometry at beta {beta}, N = {N}",
        spatial=dict(tree["spatial"], box=float(N)),
        axes={"spatial.parametrisation": [parametrisation]},
    )
    return ExpConfig.model_validate(tree)


def plan_exp(beta: float) -> ExpConfig:
    """The experiment plan's full geometry at `beta`, from linear_ring (whitened): N 64, box 64,
    P 256, m = n = 8, K 3, hidden length scale 4 sites."""
    tree = preset("linear_ring").model_dump()
    spatial = tree["spatial"]
    hidden = dict(spatial["hidden"], kernel=dict(spatial["hidden"]["kernel"], length_scale=4.0))
    tree.update(
        N=64,
        P=256,
        beta=beta,
        description=f"the experiment plan's full geometry at beta {beta}",
        linear_teacher=dict(tree["linear_teacher"], n_features=8),
        spatial=dict(spatial, box=64.0, hidden=hidden),
        axes={"spatial.parametrisation": ["whitened"]},
    )
    return ExpConfig.model_validate(tree)


def formula_s2(cfg: Config) -> np.ndarray:
    """(K,) the P -> infinity squared singular values of latents U[0, a] (`uniform_latent_s2`).
    ValueError unless the latents start at 0, the case the formula is for."""
    data = cfg.data
    low, high = np.unique(data.latent_min), np.unique(data.latent_max)  # a float or per latent
    if low.size != 1 or high.size != 1 or low[0] != 0:
        raise ValueError(
            "the formula is for every latent on one interval [0, a]; got latent_min "
            f"{data.latent_min}, latent_max {data.latent_max}"
        )
    return uniform_latent_s2(data.P, data.n_latents, float(high[0]))


def theory_spectra(
    cfg: Config, dataset: Dataset, s2: np.ndarray, targets: bool = True
) -> np.ndarray:
    """(K, N): `predicted_spectra`' d with the latents' squared singular values replaced by `s2`
    (K,), with the targets (`targets`) or without them (the prior, sY2 = 0)."""
    tp = theory_parameters(cfg, dataset)
    if s2.shape != tp.s2.shape:
        raise ValueError(f"s2 must have shape {tp.s2.shape}, got {s2.shape}")
    sx2 = tp.sx2 * s2 / tp.s2  # sx2 and sy2 are proportional to s2 (k0 c_X / m and c_Y / k1)
    sy2 = tp.sy2 * s2 / tp.s2 if targets else np.zeros_like(s2)
    modes = [solve_mode(tp.lam, a, b, tp.sig2, tp.r, tp.delta) for a, b in zip(sx2, sy2)]
    return np.stack([mode.d for mode in modes])


def denominators(law: Law, mean_field: np.ndarray) -> dict[str, np.ndarray]:
    """The five comparison spectra (K, N) of a setting (module docstring), by DENOMINATORS name;
    `mean_field` is `solve_spectra(...).D`, run by the caller."""
    cfg, data = law.cfg, law.dataset
    measured = theory_parameters(cfg, data).s2
    formula = formula_s2(cfg)
    return {
        "predicted": law.D.numpy(),
        "predicted_formula": theory_spectra(cfg, data, formula),
        "mean_field": mean_field,
        "prior": theory_spectra(cfg, data, measured, targets=False),
        "prior_formula": theory_spectra(cfg, data, formula, targets=False),
    }


def scan_statistic(law: Law) -> Callable[[Tensor], Tensor]:
    """Mean spectra (..., K, N) -> (..., 3K + 2): the ring statistics (`law_statistics`, over the
    law's kept frequencies), then the q = 0 power of mode 1."""
    ring = law_statistics(law)

    def statistic(D: Tensor) -> Tensor:
        return torch.cat([ring(D), D[..., 0:1, 0]], dim=-1)

    return statistic


def scan_labels(law: Law) -> list[str]:
    """The names of `scan_statistic`'s entries, in order."""
    stats = statistic_list(law.D.shape[0])
    return [statistic_label(s, law.ell) for s in stats] + ["q0 power, mode 1"]


class ScanRow(NamedTuple):
    statistic: str
    exact: float
    se: float  # bootstrap over chains
    tau: float  # in sweeps; NaN where unreliable
    se_tau: float
    drift_z: float
    reference: dict[str, float]  # the statistic of each denominator spectrum
    ratio: dict[str, float]  # exact / reference
    ratio_se: dict[str, float]  # se / reference


def compare(
    run: GibbsRun, law: Law, references: dict[str, np.ndarray], seed: int = 0
) -> list[ScanRow]:
    """One row per `scan_statistic` entry: the exact value with its MC error, and its ratio to
    each reference spectrum's value (`denominators`)."""
    statistic = scan_statistic(law)
    est = chain_estimate(run, statistic, seed)
    values = {name: statistic(torch.as_tensor(D)).numpy() for name, D in references.items()}
    rows = []
    for i, label in enumerate(scan_labels(law)):
        exact, se = float(est.value[i]), float(est.se[i])
        reference = {name: float(v[i]) for name, v in values.items()}
        rows.append(
            ScanRow(
                statistic=label,
                exact=exact,
                se=se,
                tau=float(est.tau[i]),
                se_tau=float(est.se_tau[i]),
                drift_z=float(est.drift_z[i]),
                reference=reference,
                ratio={name: exact / r for name, r in reference.items()},
                ratio_se={name: se / abs(r) for name, r in reference.items()},
            )
        )
    return rows


# Candidate forms of a remainder r(N), as the functions of N whose linear combination is fitted.
def _inverse(N: np.ndarray) -> np.ndarray:
    return 1 / N


def _inverse_square(N: np.ndarray) -> np.ndarray:
    return 1 / N**2


def _log_over_n(N: np.ndarray) -> np.ndarray:
    return np.log(N) / N


def _inverse_sqrt(N: np.ndarray) -> np.ndarray:
    return 1 / np.sqrt(N)


# Candidate forms of a remainder r(N), as the functions of N whose linear combination is fitted.
# Each vanishing form also appears with an N-independent offset d (the last coefficient), so a fit
# can say how large an offset the data allow, not only whether a form without one fits.
REMAINDER_FORMS: dict[str, list[Callable[[np.ndarray], np.ndarray]]] = {
    "a/N": [_inverse],
    "a/N + d": [_inverse, np.ones_like],
    "a/sqrt(N)": [_inverse_sqrt],
    "a/N + b/N^2": [_inverse, _inverse_square],
    "a/N + b/N^2 + d": [_inverse, _inverse_square, np.ones_like],
    "(a + b ln N)/N": [_inverse, _log_over_n],
    "(a + b ln N)/N + d": [_inverse, _log_over_n, np.ones_like],
}


class RemainderFit(NamedTuple):
    form: str
    coef: np.ndarray  # in the order of the form's functions
    cov: np.ndarray  # the weighted least squares' covariance of coef
    chi2: float
    dof: int
    p: float  # P(chi^2_dof >= chi2): the probability of a worse fit if the form were right

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


def _check_remainder_data(N: np.ndarray, r: np.ndarray, se: np.ndarray) -> None:
    if not (N.ndim == 1 and N.shape == r.shape == se.shape):
        raise ValueError(
            f"N, r and se must be 1-d of one length, got {N.shape}, {r.shape}, {se.shape}"
        )
    if not (np.isfinite(r).all() and np.isfinite(N).all() and (N > 0).all()):
        raise ValueError("N must be positive and N and r finite")
    if not (np.isfinite(se).all() and (se > 0).all()):
        raise ValueError(f"every SE must be positive and finite, got {se}")


def _basis(form: str) -> list[Callable[[np.ndarray], np.ndarray]]:
    if form not in REMAINDER_FORMS:
        raise ValueError(f"unknown form {form!r}; known: {list(REMAINDER_FORMS)}")
    return REMAINDER_FORMS[form]


def fit_remainder(N: np.ndarray, r: np.ndarray, se: np.ndarray, form: str) -> RemainderFit:
    """Weighted least squares of r (with independent SEs `se`) on the functions of
    REMAINDER_FORMS[form] of N. ValueError for an unknown form, mismatched shapes, an SE that
    is not positive and finite, or no more points than coefficients."""
    basis = _basis(form)
    N, r, se = (np.asarray(x, dtype=float) for x in (N, r, se))
    _check_remainder_data(N, r, se)
    if len(N) <= len(basis):
        raise ValueError(f"{len(N)} points cannot test {form!r} ({len(basis)} coefficients)")
    A = np.stack([f(N) for f in basis], axis=1) / se[:, None]
    coef, *_ = np.linalg.lstsq(A, r / se, rcond=None)
    chi2 = float(((A @ coef - r / se) ** 2).sum())
    dof = len(N) - len(basis)
    cov = np.linalg.inv(A.T @ A)
    return RemainderFit(form, coef, cov, chi2, dof, float(chi2_law.sf(chi2, dof)))


def fit_remainder_cuts(
    N: np.ndarray, r: np.ndarray, se: np.ndarray, cuts: Sequence[int]
) -> list[tuple[int, RemainderFit]]:
    """`fit_remainder` of every form on the widths N >= each cut, as (cut, fit) in the order of
    `cuts` and REMAINDER_FORMS; a form with no more points than coefficients at a cut is left
    out. Fitting at several cuts shows how much a conclusion depends on which small widths, not
    yet asymptotic, are kept."""
    N, r, se = (np.asarray(x, dtype=float) for x in (N, r, se))
    _check_remainder_data(N, r, se)
    fits = []
    for cut in cuts:
        kept = N >= cut
        for form, basis in REMAINDER_FORMS.items():
            if kept.sum() > len(basis):
                fits.append((cut, fit_remainder(N[kept], r[kept], se[kept], form)))
    return fits


def extrapolate(fit: RemainderFit, N: float) -> tuple[float, float]:
    """(value, SE) of a fitted form at width N, the SE from the fit's covariance alone."""
    x = np.array([f(np.asarray(float(N))) for f in _basis(fit.form)], dtype=float)
    return float(x @ fit.coef), float(np.sqrt(x @ fit.cov @ x))


def design_cov(
    N: np.ndarray, se: np.ndarray, form: str, extra_N: Sequence[float], extra_se: Sequence[float]
) -> np.ndarray:
    """The covariance a weighted fit of `form` would have on widths N (SEs `se`) plus planned
    widths `extra_N` measured with SEs `extra_se`: the inverse of the summed Fisher information.
    It depends on the design alone, not on the values, so it sizes a run before it is made."""
    basis = _basis(form)
    widths = np.concatenate([np.asarray(N, dtype=float), np.asarray(extra_N, dtype=float)])
    errors = np.concatenate([np.asarray(se, dtype=float), np.asarray(extra_se, dtype=float)])
    _check_remainder_data(widths, np.zeros_like(widths), errors)
    A = np.stack([f(widths) for f in basis], axis=1) / errors[:, None]
    return np.linalg.inv(A.T @ A)
