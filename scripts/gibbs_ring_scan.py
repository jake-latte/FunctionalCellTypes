"""The exact posterior of the linear ring (Gibbs sampler, `fct.gibbs`) against the ring theory.

    uv run python scripts/gibbs_ring_scan.py [--out DIR] [--cache DIR] [--device cuda:0]
                                             [--only NAME ...] [--scan-n N ...]
                                             [--chains C] [--burn B] [--sweeps S] [--seed SEED]

Cases (`cases()`), every one at its preset's data seed (0: one data realisation per geometry):
- "scan N=..": the smoke geometry (linear_ring_tiny, box = N, P 32, m = n = 4, K 2) at beta 10,
  N = 16, 32, 64, 128, 256, 512 whitened (--scan-n to change); and penalty at N = 16 and 64 as
  a parametrisation check;
- "plan beta=..": the plan's geometry (N 64, P 256, m = n = 8, K 3, length scale 4 sites) at
  beta 10 and 0.25;
- "linear_ring": the preset itself (N 512, P 256, K 3, beta 10, whitened).
For each: C independent chains from the prior, a burn-in, then S recorded sweeps, with a noise
seed of its own (--seed plus `seed_offset`, fixed per case whatever else is run); the ring
statistics and the q = 0 power of mode 1 of the posterior mean spectrum, each with its bootstrap
SE over chains, autocorrelation time and burn-in drift, and its ratio to `predicted_spectra`
(measured s_k^2), to the same theory with the P -> infinity s_k^2 ("formula"), to the
finite-gamma mean field (`fct.ring_meanfield.solve_spectra`) and to the prior (both conventions).

Writes gibbs_ring_scan.csv (one row per case and statistic) and gibbs_ring_scan.md (the tables)
into --out (default docs/results/gibbs_ring_scan_2026-11). Each case's chains are cached in
--cache (default cache/gibbs_ring_scan, git-ignored), keyed on its config, sizes, seed and the
source of every fct module the chains depend on (`DEPENDENCIES`), so re-rendering the tables
costs seconds; delete the cache to rerun.
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from fct import gibbs
from fct.cache import load_or_compute
from fct.exp import ExpConfig, preset
from fct.gibbs_scan import (
    DENOMINATORS,
    ScanRow,
    compare,
    denominators,
    design_cov,
    extrapolate,
    fit_remainder,
    fit_remainder_cuts,
    plan_exp,
    smoke_exp,
)
from fct.linear_ring import Law, budget_se, predicted_law
from fct.ring_meanfield import solve_spectra

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs/results/gibbs_ring_scan_2026-11"
DEFAULT_CACHE = ROOT / "cache/gibbs_ring_scan"
SCAN_NS = (16, 32, 64, 128, 256, 512)
PENALTY_NS = (16, 64)
PLAN_BETAS = (10.0, 0.25)
# Chains, burn-in and recorded sweeps. The measured autocorrelation times are 2-4 sweeps on every
# case, so the burn-in is over 100 of them and S / tau over 1000 per chain.
CHAINS, BURN, SWEEPS = 1024, 500, 4000
SEED = 0
# The recorded exact / predicted q = 0 power of mode 1 on the smoke geometry at beta 10
# (docs/issues/linear-ring-presets.md, "The large-N regime"), two digits, no recorded settings.
RECORDED_Q0 = {16: 0.53, 32: 0.69, 64: 0.81, 128: 0.90, 256: 0.94}
RECORDED_ROUNDING = 0.005  # half a unit in the second digit
# linear_ring's preset was designed with B = 32 members; its accuracy budget is one delta-method
# SE at B_max = 4 B (`fct.linear_ring.budget_se`).
LINEAR_RING_BASE_B = 32
# The remainder's forms are fitted on the widths N >= each cut (16: all of them). No cut is
# privileged: which small widths are already asymptotic is not known, so every cut is shown.
FIT_CUTS = (16, 32, 64, 128)
# The fct modules a case's chains depend on: the sampler, the prior's construction, the data and
# its latent frame, the readout gain and the config; their source is part of the cache key.
DEPENDENCIES = ("gibbs", "spatial", "data", "tasks", "spectrum", "model", "config", "exp")
# Planned runs at larger N for the remainder's form, (widths, chains per width), sized by
# `projection_table` from the measured SEs.
DESIGNS = (
    ((1024,), 4096),
    ((1024,), 16384),
    ((1024, 2048), 4096),
    ((1024, 2048), 16384),
    ((2048, 4096), 16384),
)


class Case(NamedTuple):
    name: str
    group: str  # "scan", "plan" or "linear_ring"
    exp: ExpConfig
    # added to the run's seed: every case draws its own noise, so the cases are independent
    seed_offset: int


class Sizes(NamedTuple):
    chains: int
    burn: int
    sweeps: int
    seed: int


class Result(NamedTuple):
    case: Case
    law: Law
    sizes: Sizes
    seconds: float
    device: str
    gamma: float
    rows: list[ScanRow]
    budget: torch.Tensor | None  # linear_ring only: `budget_se` of the ring statistics


def cases(scan_ns: tuple[int, ...] = SCAN_NS) -> list[Case]:
    """Every case, in run order. The seed offsets depend only on the case (log2 N on the scan),
    never on which other cases are run, so a width added later draws new noise."""
    scan = [Case(f"scan N={N} whitened", "scan", smoke_exp(N), int(math.log2(N)))
            for N in scan_ns]  # fmt: skip
    scan += [
        Case(f"scan N={N} penalty", "scan", smoke_exp(N, parametrisation="penalty"),
             100 + int(math.log2(N)))
        for N in PENALTY_NS
    ]  # fmt: skip
    plan = [
        Case(f"plan beta={b:g}", "plan", plan_exp(b), 200 + i) for i, b in enumerate(PLAN_BETAS)
    ]
    return scan + plan + [Case("linear_ring", "linear_ring", preset("linear_ring"), 300)]


def run_key(law: Law, sizes: Sizes) -> str:
    """The cache key of a case's chains: its config, the sizes and seed, and the source of every
    module in DEPENDENCIES."""
    fct_dir = Path(gibbs.__file__).parent
    code = b"".join((fct_dir / f"{name}.py").read_bytes() for name in DEPENDENCIES)
    blob = json.dumps(
        {"config": law.cfg.model_dump(mode="json"), "sizes": sizes._asdict()}, sort_keys=True
    ).encode()
    return hashlib.sha256(blob + code).hexdigest()[:16]


def sample(law: Law, sizes: Sizes, device: torch.device) -> dict:
    """Run the chains of one case and time them: the payload `load_or_compute` caches."""
    problem = gibbs.problem_from_config(law.cfg, law.dataset)
    start = time.perf_counter()
    run = gibbs.run_chains(problem, gibbs.monitor_frame(law.dataset), *sizes, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    return {**run._asdict(), "seconds": seconds, "device": str(device)}


def evaluate(case: Case, sizes: Sizes, device: torch.device, cache: Path) -> Result:
    """One case: its chains (from the cache, or run and cached), its mean-field solve and the
    comparison of every statistic with every reference."""
    sizes = sizes._replace(seed=sizes.seed + case.seed_offset)
    law = predicted_law(case.exp, 0)
    key = run_key(law, sizes)
    path = cache / f"{case.name.replace(' ', '_').replace('=', '')}-{key}.pt"
    payload = load_or_compute(path, key, lambda: sample(law, sizes, device), "cpu")
    run = gibbs.GibbsRun(**{f: payload[f] for f in gibbs.GibbsRun._fields})
    solved = solve_spectra(law.cfg, law.dataset)
    rows = compare(run, law, denominators(law, solved.D), seed=sizes.seed)
    budget = budget_se(law, LINEAR_RING_BASE_B) if case.group == "linear_ring" else None
    return Result(case, law, sizes, payload["seconds"], payload["device"], solved.gamma, rows,
                  budget)  # fmt: skip


# ------------------------------------------------------------------ output
def csv_rows(results: list[Result]) -> list[dict]:
    """One CSV row per case and statistic: the run's settings, the exact value with its MC
    diagnostics, and each reference with the ratio and its SE."""
    out = []
    for r in results:
        cfg = r.law.cfg
        for row in r.rows:
            entry = {
                "case": r.case.name,
                "parametrisation": cfg.spatial.parametrisation,
                "N": cfg.net.N,
                "P": cfg.data.P,
                "K": cfg.data.n_latents,
                "beta": cfg.train.beta,
                "gamma": f"{r.gamma:.6g}",
                "data_seed": cfg.data.seed,
                "chains": r.sizes.chains,
                "burn_in": r.sizes.burn,
                "sweeps": r.sizes.sweeps,
                "seed": r.sizes.seed,
                "seconds": f"{r.seconds:.1f}",
                "device": r.device,
                "statistic": row.statistic,
                "exact": f"{row.exact:.10g}",
                "se": f"{row.se:.4g}",
                "tau": f"{row.tau:.3g}",
                "se_tau": f"{row.se_tau:.4g}",
                "drift_z": f"{row.drift_z:.3g}",
            }
            for name in DENOMINATORS:
                entry[name] = f"{row.reference[name]:.10g}"
                entry[f"exact/{name}"] = f"{row.ratio[name]:.6f}"
                entry[f"exact/{name} se"] = f"{row.ratio_se[name]:.6f}"
            out.append(entry)
    return out


def _pm(value: float, se: float, digits: int = 4) -> str:
    """value +- se with at least `digits` decimals, and more where they are needed to show the
    SE to two significant figures."""
    if se > 0 and math.isfinite(se):
        digits = max(digits, 1 - math.floor(math.log10(se)))
    return f"{value:.{digits}f} +- {se:.{digits}f}"


def _q0(r: Result) -> ScanRow:
    """The q = 0 power of mode 1, the last entry of `scan_statistic`."""
    return r.rows[-1]


def _finite_max(values: list[float], digits: int = 2) -> str:
    """The largest finite value, and how many were NaN (an unreliable tau gives a NaN SE and so a
    NaN drift and SE ratio), so a NaN is reported rather than silently dropped or propagated."""
    finite = [v for v in values if math.isfinite(v)]
    text = f"{max(finite):.{digits}f}" if finite else "none finite"
    missing = len(values) - len(finite)
    return text if not missing else f"{text} ({missing} NaN)"


def runs_table(results: list[Result]) -> list[str]:
    """Each case's settings, run time and Monte Carlo diagnostics over its statistics."""
    lines = ["## Runs", ""]
    lines += [
        (
            "| case | N | P | K | beta | gamma | chains | burn-in | sweeps | seed | seconds "
            "| device | max tau (sweeps) | max abs drift (SE) | max SE(tau) / SE(chains) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        cfg = r.law.cfg
        tau = _finite_max([row.tau for row in r.rows])
        drift = _finite_max([abs(row.drift_z) for row in r.rows])
        se_ratio = _finite_max([row.se_tau / row.se for row in r.rows])
        lines.append(
            f"| {r.case.name} | {cfg.net.N} | {cfg.data.P} | {cfg.data.n_latents} | "
            f"{cfg.train.beta:g} | {r.gamma:.4g} | {r.sizes.chains} | {r.sizes.burn} | "
            f"{r.sizes.sweeps} | {r.sizes.seed} | {r.seconds:.0f} | {r.device} | {tau} | "
            f"{drift} | {se_ratio} |"
        )
    return lines


def _outside_rounding(value: float, se: float, recorded: float) -> float:
    """How far `value` lies outside the interval a two-digit `recorded` value rounds from
    (+-RECORDED_ROUNDING), in units of its SE; 0 inside it."""
    return max(0.0, abs(value - recorded) - RECORDED_ROUNDING) / se


def scan_table(results: list[Result]) -> list[str]:
    """The q = 0 power of mode 1 on the N-scan against each reference and the recorded ratios,
    with each convention's distance outside the recorded value's rounding interval."""
    lines = ["## N-scan, smoke geometry at beta 10: q = 0 power of mode 1", ""]
    lines += [
        (
            "| case | exact / predicted (measured s2) | exact / predicted (formula s2) "
            "| recorded | outside it, measured (SE) | outside it, formula (SE) "
            "| exact / mean field | mean field / predicted | 1 - exact (measured) "
            "| share of the gap the mean field explains |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in results if r.case.group == "scan"):
        q0, N = _q0(r), r.law.cfg.net.N
        mf = q0.reference["mean_field"] / q0.reference["predicted"]
        gap, gap_se = 1 - q0.ratio["predicted"], q0.ratio_se["predicted"]
        share = (1 - mf) / gap
        recorded, outside = "(none)", ["", ""]
        if N in RECORDED_Q0:
            recorded = f"{RECORDED_Q0[N]:.2f}"
            outside = [
                f"{_outside_rounding(q0.ratio[n], q0.ratio_se[n], RECORDED_Q0[N]):.1f}"
                for n in ("predicted", "predicted_formula")
            ]
        lines.append(
            f"| {r.case.name} | {_pm(q0.ratio['predicted'], q0.ratio_se['predicted'])} | "
            f"{_pm(q0.ratio['predicted_formula'], q0.ratio_se['predicted_formula'])} | "
            f"{recorded} | {outside[0]} | {outside[1]} | "
            f"{_pm(q0.ratio['mean_field'], q0.ratio_se['mean_field'])} | "
            f"{mf:.4f} | {_pm(gap, gap_se)} | {_pm(share, share * gap_se / gap, 3)} |"
        )
    return lines


def _remainders(results: list[Result]) -> dict[int, tuple[float, float]]:
    """N -> (r, SE) of r = 1 - exact / mean field, q = 0 power of mode 1, whitened N-scan."""
    scan = {r.law.cfg.net.N: _q0(r) for r in results if r.case.name.endswith("whitened")}
    return {N: (1 - q.ratio["mean_field"], q.ratio_se["mean_field"]) for N, q in scan.items()}


def remainder_table(results: list[Result]) -> list[str]:
    """The remainder r(N) = 1 - exact / mean field of the q = 0 power of mode 1 on the whitened
    N-scan, and r(2N) / r(N), which a remainder of order 1/N puts at 1/2 (and an N-independent
    one at 1); the cases are independent, so the ratio's SE combines theirs."""
    scan = _remainders(results)
    lines = ["## The remainder beyond the mean field (whitened N-scan, q = 0 power of mode 1)", ""]
    lines += [
        "| N | r = 1 - exact / mean field | N r | r(N) / r(N / 2) |",
        "|---|---|---|---|",
    ]
    for N in sorted(scan):
        r, se = scan[N]
        doubling = ""
        if N // 2 in scan:
            r0, se0 = scan[N // 2]
            ratio = r / r0
            doubling = _pm(ratio, abs(ratio) * math.hypot(se / r, se0 / r0), 3)
        lines.append(f"| {N} | {_pm(r, se)} | {_pm(N * r, N * se, 2)} | {doubling} |")
    return lines


def _remainder_arrays(results: list[Result]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(N, r, SE) of the whitened N-scan's remainder, as arrays sorted by N."""
    scan = _remainders(results)
    Ns = sorted(scan)
    return (np.array(Ns, dtype=float), np.array([scan[N][0] for N in Ns]),
            np.array([scan[N][1] for N in Ns]))  # fmt: skip


def fits_table(results: list[Result]) -> list[str]:
    """`fit_remainder_cuts` of the remainder at every cut of FIT_CUTS, each form with and
    without an offset d (its last coefficient)."""
    N, r, se = _remainder_arrays(results)
    lines = ["## Fits of the remainder r(N)", ""]
    lines += [
        "| widths | form | coefficients (+- SE) | chi^2 | dof | p |",
        "|---|---|---|---|---|---|",
    ]
    for cut, fit in fit_remainder_cuts(N, r, se, FIT_CUTS):
        coefs = ", ".join(f"{c:.4g} +- {e:.2g}" for c, e in zip(fit.coef, fit.se))
        lines.append(
            f"| {cut}-{int(N.max())} | {fit.form} | {coefs} | {fit.chi2:.2f} | {fit.dof} | "
            f"{fit.p:.2g} |"
        )
    return lines


def _se_growth(se: np.ndarray, N: np.ndarray) -> float:
    """The measured growth of the remainder's SE per doubling of N at fixed chains and sweeps,
    the geometric mean over the scan."""
    return float(np.exp(np.mean(np.log(se[1:] / se[:-1]) / np.log2(N[1:] / N[:-1]))))


def projection_table(results: list[Result]) -> list[str]:
    """What the DESIGNS would buy, from the measured SEs alone.

    A planned width N' with C chains is given the SE se(N_max) g^log2(N' / N_max)
    sqrt(C_run / C), g = `_se_growth`, and a cost of t(N_max) (N' / N_max)^2 C / C_run GPU
    seconds, which over-estimates slightly (256 -> 512 measured 3.0x, not 4x). For each design
    and each cut (32, 64): the separation of the two vanishing forms that fit, |difference| of
    their extrapolations to the largest planned width over the root sum of squares of the
    planned SE and both extrapolation SEs (fitted on the same data, so treating them as
    independent is approximate); and the SE an offset d would have, `design_cov`, under each of
    the two forms with an offset."""
    N, r, se = _remainder_arrays(results)
    scan = {res.law.cfg.net.N: res for res in results if res.case.name.endswith("whitened")}
    top = scan[int(N.max())]
    growth = _se_growth(se, N)
    lines = ["## What larger widths would resolve (projected from the measured SEs)", ""]
    lines += [
        (
            f"SE growth per doubling of N at fixed chains: {growth:.3f}. Reference run: N = "
            f"{int(N.max())}, {top.sizes.chains} chains, {top.seconds:.0f} s."
        ),
        "",
        (
            "| fitted on | widths x chains | planned SE | GPU hours | (a + b ln N)/N there | "
            "a/N + b/N^2 there | separation (sigma) | SE(d), a/N + b/N^2 + d | "
            "SE(d), (a + b ln N)/N + d |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for cut in (32, 64):
        kept = N >= cut
        if kept.sum() < 3:
            continue  # a two-coefficient form needs a third width to be fitted, not just solved
        log_fit = fit_remainder(N[kept], r[kept], se[kept], "(a + b ln N)/N")
        n2_fit = fit_remainder(N[kept], r[kept], se[kept], "a/N + b/N^2")
        for widths, chains in DESIGNS:
            planned = [se[-1] * growth ** math.log2(w / N.max()) * math.sqrt(
                top.sizes.chains / chains) for w in widths]  # fmt: skip
            hours = sum(top.seconds * (w / N.max()) ** 2 * chains / top.sizes.chains
                        for w in widths) / 3600  # fmt: skip
            (v1, e1), (v2, e2) = (extrapolate(f, widths[-1]) for f in (log_fit, n2_fit))
            separation = abs(v1 - v2) / math.sqrt(planned[-1] ** 2 + e1**2 + e2**2)
            d_se = [math.sqrt(design_cov(N[kept], se[kept], form, widths, planned)[-1, -1])
                    for form in ("a/N + b/N^2 + d", "(a + b ln N)/N + d")]  # fmt: skip
            lines.append(
                f"| N >= {cut} | {', '.join(map(str, widths))} x {chains} | "
                f"{', '.join(f'{p:.5f}' for p in planned)} | {hours:.1f} | {_pm(v1, e1)} | "
                f"{_pm(v2, e2)} | {separation:.1f} | {d_se[0]:.5f} | {d_se[1]:.5f} |"
            )
    return lines


def plan_table(results: list[Result]) -> list[str]:
    """The q = 0 power of mode 1 on the plan's geometry against the prior and the references."""
    lines = ["## The plan's geometry (N 64, n 8): q = 0 power of mode 1", ""]
    lines += [
        (
            "| beta | exact / prior (measured) | exact / prior (formula) | predicted / prior | "
            "mean field / prior | exact / predicted (measured) | exact / predicted (formula) | "
            "exact / mean field |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in results if r.case.group == "plan"):
        q0 = _q0(r)
        prior = q0.reference["prior"]
        lines.append(
            f"| {r.law.cfg.train.beta:g} | {_pm(q0.ratio['prior'], q0.ratio_se['prior'])} | "
            f"{_pm(q0.ratio['prior_formula'], q0.ratio_se['prior_formula'])} | "
            f"{q0.reference['predicted'] / prior:.4f} | "
            f"{q0.reference['mean_field'] / prior:.4f} | "
            f"{_pm(q0.ratio['predicted'], q0.ratio_se['predicted'])} | "
            f"{_pm(q0.ratio['predicted_formula'], q0.ratio_se['predicted_formula'])} | "
            f"{_pm(q0.ratio['mean_field'], q0.ratio_se['mean_field'])} |"
        )
    return lines


def statistics_table(r: Result) -> list[str]:
    """Every statistic of one case: the exact value and its ratios, with SEs; for linear_ring
    also the deviation from the prediction in units of the preset's accuracy budget."""
    lines = [f"### {r.case.name}", ""]
    head = ("| statistic | exact | tau | exact / predicted (measured) "
            "| exact / predicted (formula) | exact / mean field | exact / prior |")  # fmt: skip
    rule = "|---|---|---|---|---|---|---|"
    if r.budget is not None:
        head, rule = head + " (exact - predicted) / budget |", rule + "---|"
    lines += [head, rule]
    for i, row in enumerate(r.rows):
        cells = [
            row.statistic,
            f"{row.exact:.5g} +- {row.se:.2g}",
            f"{row.tau:.2f}",
            *(_pm(row.ratio[n], row.ratio_se[n]) for n in
              ("predicted", "predicted_formula", "mean_field", "prior")),
        ]  # fmt: skip
        if r.budget is not None:
            if i < len(r.budget):
                dev = (row.exact - row.reference["predicted"]) / float(r.budget[i])
                cells.append(_pm(dev, row.se / float(r.budget[i]), 2))
            else:
                cells.append("")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def markdown(results: list[Result]) -> str:
    """All tables. The remainder's tables need at least three whitened scan widths (two for the
    doubling ratios, more for the fits), so a partial run (--only) leaves out the ones it
    cannot form."""
    parts = [runs_table(results), scan_table(results)]
    n_scan = sum(r.case.name.endswith("whitened") for r in results)
    if n_scan >= 2:
        parts += [remainder_table(results)]
    if n_scan >= 4:
        parts += [fits_table(results), projection_table(results)]
    parts += [plan_table(results)]
    parts += [["## Every statistic, per case", ""]] + [statistics_table(r) for r in results]
    return "\n\n".join("\n".join(p) for p in parts) + "\n"


def write(results: list[Result], out: Path) -> None:
    """The CSV and the markdown tables of `results` into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    rows = csv_rows(results)
    with open(out / "gibbs_ring_scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "gibbs_ring_scan.md").write_text(markdown(results))


def main() -> None:
    """Parse the arguments, run or load every chosen case, write and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only", nargs="*", help="run only the cases whose name starts so")
    parser.add_argument("--scan-n", type=int, nargs="+", default=SCAN_NS, help="N-scan widths")
    parser.add_argument("--chains", type=int, default=CHAINS)
    parser.add_argument("--burn", type=int, default=BURN)
    parser.add_argument("--sweeps", type=int, default=SWEEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    sizes = Sizes(args.chains, args.burn, args.sweeps, args.seed)
    available = cases(tuple(args.scan_n))
    chosen = [c for c in available if not args.only or any(c.name.startswith(o) for o in args.only)]
    if not chosen:
        raise SystemExit(f"no case matches {args.only}; cases: {[c.name for c in available]}")
    results = []
    for case in chosen:  # sequential: each case fills the device on its own
        results.append(evaluate(case, sizes, torch.device(args.device), args.cache))
        print(f"{case.name}: {results[-1].seconds:.0f} s", flush=True)
    write(results, args.out)
    print(markdown(results))


if __name__ == "__main__":
    main()
