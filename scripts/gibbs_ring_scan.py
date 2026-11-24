"""The exact posterior of the linear ring (Gibbs sampler, `fct.gibbs`) against the ring theory.

    uv run python scripts/gibbs_ring_scan.py [--out DIR] [--cache DIR] [--device cuda:0]
                                             [--only NAME ...] [--scan-n N ...]
                                             [--chains C] [--burn B] [--sweeps S] [--seed SEED]

Cases (`cases()`), every one at its preset's data seed:
- "scan N=..": the smoke geometry (linear_ring_tiny, box = N, P 32, m = n = 4, K 2) at beta 10,
  N = 16, 32, 64, 128, 256, 512 whitened (--scan-n to change); and penalty at N = 16 and 64 as a parametrisation check;
- "plan beta=..": the plan's geometry (N 64, P 256, m = n = 8, K 3, length scale 4 sites) at
  beta 10 and 0.25;
- "linear_ring": the preset itself (N 512, P 256, K 3, beta 10, whitened).
For each: C independent chains from the prior, a burn-in, then S recorded sweeps; the ring
statistics and the q = 0 power of mode 1 of the posterior mean spectrum, each with its bootstrap
SE over chains, autocorrelation time and burn-in drift, and its ratio to `predicted_spectra`
(measured s_k^2), to the same theory with the P -> infinity s_k^2 ("formula"), to the
finite-gamma mean field (`fct.ring_meanfield.solve_spectra`) and to the prior (both conventions).

Writes gibbs_ring_scan.csv (one row per case and statistic) and gibbs_ring_scan.md (the tables)
into --out (default docs/results/gibbs_ring_scan_2026-11). Each case's chains are cached in
--cache (default cache/gibbs_ring_scan, git-ignored), keyed on its config, sizes, seed and the
sampler's source, so re-rendering the tables costs seconds; delete the cache to rerun.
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
    REMAINDER_FORMS,
    ScanRow,
    compare,
    denominators,
    fit_remainder,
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
# linear_ring's preset was designed with B = 32 members; its accuracy budget is one delta-method
# SE at B_max = 4 B (`fct.linear_ring.budget_se`).
LINEAR_RING_BASE_B = 32
# The remainder's forms are also fitted on the widths from here up only.
MIN_FIT_N = 64


class Case(NamedTuple):
    name: str
    group: str  # "scan", "plan" or "linear_ring"
    exp: ExpConfig
    seed_offset: int = 0  # added to the run's seed, so a check case draws its own noise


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
    scan = [Case(f"scan N={N} whitened", "scan", smoke_exp(N)) for N in scan_ns]
    # the penalty's prior differs from the whitened one only on the floored |q| >= 5, so on the
    # same noise it would repeat the whitened numbers; its own seed makes it an independent check
    scan += [Case(f"scan N={N} penalty", "scan", smoke_exp(N, parametrisation="penalty"), 1)
             for N in PENALTY_NS]  # fmt: skip
    plan = [Case(f"plan beta={b:g}", "plan", plan_exp(b)) for b in PLAN_BETAS]
    return scan + plan + [Case("linear_ring", "linear_ring", preset("linear_ring"))]


def run_key(law: Law, sizes: Sizes) -> str:
    """The cache key of a case's chains: its config, the sizes and seed, and the sampler's code."""
    code = Path(gibbs.__file__).read_bytes()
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
    return r.rows[-1]


def runs_table(results: list[Result]) -> list[str]:
    lines = ["## Runs", ""]
    lines += [
        (
            "| case | N | P | K | beta | gamma | chains | burn-in | sweeps | seed | seconds | device "
            "| max tau (sweeps) | max abs drift (SE) | max SE(tau) / SE(chains) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        cfg = r.law.cfg
        taus = [row.tau for row in r.rows]
        tau = "unreliable" if any(math.isnan(t) for t in taus) else f"{max(taus):.2f}"
        drift = max(abs(row.drift_z) for row in r.rows)
        se_ratio = max(row.se_tau / row.se for row in r.rows)
        lines.append(
            f"| {r.case.name} | {cfg.net.N} | {cfg.data.P} | {cfg.data.n_latents} | "
            f"{cfg.train.beta:g} | {r.gamma:.4g} | {r.sizes.chains} | {r.sizes.burn} | "
            f"{r.sizes.sweeps} | {r.sizes.seed} | {r.seconds:.0f} | {r.device} | {tau} | "
            f"{drift:.2f} | {se_ratio:.2f} |"
        )
    return lines


def scan_table(results: list[Result]) -> list[str]:
    lines = ["## N-scan, smoke geometry at beta 10: q = 0 power of mode 1", ""]
    lines += [
        (
            "| case | exact / predicted (measured s2) | exact / predicted (formula s2) | recorded | "
            "exact / mean field | mean field / predicted | 1 - exact (measured) | share of the gap "
            "the mean field explains |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in (r for r in results if r.case.group == "scan"):
        q0, N = _q0(r), r.law.cfg.net.N
        mf = q0.reference["mean_field"] / q0.reference["predicted"]
        gap, gap_se = 1 - q0.ratio["predicted"], q0.ratio_se["predicted"]
        share = (1 - mf) / gap
        recorded = f"{RECORDED_Q0[N]:.2f}" if N in RECORDED_Q0 else "(none)"
        lines.append(
            f"| {r.case.name} | {_pm(q0.ratio['predicted'], q0.ratio_se['predicted'])} | "
            f"{_pm(q0.ratio['predicted_formula'], q0.ratio_se['predicted_formula'])} | "
            f"{recorded} | {_pm(q0.ratio['mean_field'], q0.ratio_se['mean_field'])} | "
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


def fits_table(results: list[Result]) -> list[str]:
    """Weighted least-squares fits of candidate forms to the remainder (`fit_remainder`), on all
    widths and on N >= MIN_FIT_N, where the smallest widths' corrections matter least."""
    scan = _remainders(results)
    lines = ["## Fits of the remainder r(N)", ""]
    lines += [
        "| widths | form | coefficients (+- SE) | chi^2 | dof | p |",
        "|---|---|---|---|---|---|",
    ]
    for low in (min(scan), MIN_FIT_N):
        Ns = [N for N in sorted(scan) if N >= low]
        r, se = (np.array([scan[N][i] for N in Ns]) for i in (0, 1))
        for form in REMAINDER_FORMS:
            if len(REMAINDER_FORMS[form]) >= len(Ns):
                continue  # as many coefficients as points: nothing is tested
            fit = fit_remainder(np.array(Ns, dtype=float), r, se, form)
            coefs = ", ".join(f"{c:.4g} +- {e:.2g}" for c, e in zip(fit.coef, fit.se))
            lines.append(
                f"| {Ns[0]}-{Ns[-1]} | {form} | {coefs} | {fit.chi2:.1f} | {fit.dof} | "
                f"{fit.p:.2g} |"
            )
    return lines


def plan_table(results: list[Result]) -> list[str]:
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
    """Every statistic of one case: the exact value and its ratios, with SEs; for linear_ring also
    the deviation from the prediction in units of the preset's accuracy budget."""
    lines = [f"### {r.case.name}", ""]
    head = ("| statistic | exact | tau | exact / predicted (measured) | exact / predicted (formula) "
            "| exact / mean field | exact / prior |")  # fmt: skip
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
    parts = [runs_table(results), scan_table(results), remainder_table(results)]
    parts += [fits_table(results)]
    parts += [plan_table(results)]
    parts += [["## Every statistic, per case", ""]] + [statistics_table(r) for r in results]
    return "\n\n".join("\n".join(p) for p in parts) + "\n"


def write(results: list[Result], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = csv_rows(results)
    with open(out / "gibbs_ring_scan.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "gibbs_ring_scan.md").write_text(markdown(results))


def main() -> None:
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
