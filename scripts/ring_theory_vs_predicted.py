"""The exact finite-data spatial mean-field solve against `predicted_spectra` on the ring presets.

    uv run python scripts/ring_theory_vs_predicted.py [--out DIR]

For every setting of linear_ring_tiny, linear_ring and linear_ring_equivalence, and for an N-scan
of the smoke geometry (linear_ring_tiny at beta 10, box = N so the hidden length scale stays 2
sites, N = 16 ... 256, both parametrisations):

1. the gamma = 0 identity: max |D_solve / D_predicted - 1| over every (mode, q), which the theory
   says is zero (fct.ring_meanfield);
2. at the config's own gamma = D_out / N, the ring statistics of the solve over those of
   `predicted_spectra` (lag1, lagl, band per mode, the mode-1/2 band ratio, and the q = 0 power of
   mode 1), over the frequencies the ring analysis keeps.

The N-scan's q = 0 ratios are set beside the exact (Gibbs-sampler, off-repo) exact/predicted
ratios recorded in docs/issues/linear-ring-presets.md, and the tiny preset's (beta 0.25) q = 0
power beside the prior's. Writes ring_meanfield_vs_predicted.csv (one row per case and
statistic) and ring_meanfield_vs_predicted.md (the tables) into --out (default
docs/results/ring_meanfield_vs_predicted_2026-11). Deterministic: data seeds are the presets';
no training, CPU only, about 20 s.
"""

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

from fct.exp import ExpConfig, expand, preset
from fct.linear_ring import Law, predicted_law
from fct.linear_theory import network_parameters, solve_mode, theory_parameters
from fct.ring_meanfield import (
    IdentityError,
    StatisticRatio,
    compare_statistics,
    identity_error,
    solve_spectra,
)

PRESETS = ("linear_ring_tiny", "linear_ring", "linear_ring_equivalence")
SCAN_NS = (16, 32, 64, 128, 256)
SCAN_BETA = 10.0
# exact / predicted q = 0 power of mode 1 on the smoke geometry at beta 10 (Gibbs sampler,
# docs/issues/linear-ring-presets.md, "The large-N regime"), given to two digits
GIBBS_Q0_RATIO = {16: 0.53, 32: 0.69, 64: 0.81, 128: 0.90, 256: 0.94}
GIBBS_ROUNDING = 0.005
# The plan's full geometry of the Gibbs check (fct_experiment_plan.tex, D4 and sec:protocol (vi)):
# N 64, P 256, m = n = 8, K 3, length scale 4 sites, the two betas it records. The recorded exact
# results: q = 0 power 0.57 of the predicted at beta 10; at beta 0.25 the data effect has the
# wrong sign in the theory ("by about 5%").
PLAN_BETAS = (0.25, 10.0)
PLAN_RECORDED = {0.25: "sign of data effect opposite to the prediction (~5%)", 10.0: "0.57"}
DEFAULT_OUT = (
    Path(__file__).resolve().parents[1] / "docs/results/ring_meanfield_vs_predicted_2026-11"
)


class Case(NamedTuple):
    group: str  # "preset", "scan" or "plan"
    name: str
    index: int
    law: Law


class Result(NamedTuple):
    case: Case
    gamma: float
    identity: IdentityError  # D_solve(gamma = 0) against D_predicted
    rows: list[StatisticRatio]


def scan_exp(N: int) -> ExpConfig:
    """linear_ring_tiny at beta SCAN_BETA and width N, box = N (length scale 2 sites), both
    parametrisations at the preset's smaller lr (the lr does not enter the solve)."""
    tree = preset("linear_ring_tiny").model_dump()
    tree.update(
        N=N,
        beta=SCAN_BETA,
        description=f"smoke geometry at beta {SCAN_BETA}, N = {N}",
        spatial=dict(tree["spatial"], box=float(N)),
        axes={"spatial.parametrisation": ["penalty", "whitened"]},
    )
    return ExpConfig.model_validate(tree)


def plan_exp(beta: float) -> ExpConfig:
    """The plan's full geometry at `beta`, built from linear_ring (whitened): N 64, box 64,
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


def cases() -> list[Case]:
    out = [
        Case("preset", name, i, predicted_law(preset(name), i))
        for name in PRESETS
        for i in range(len(expand(preset(name))))
    ]
    for N in SCAN_NS:
        exp = scan_exp(N)
        out += [Case("scan", f"smoke N={N}", i, predicted_law(exp, i)) for i in (0, 1)]
    out += [Case("plan", f"plan beta={b:g}", 0, predicted_law(plan_exp(b), 0)) for b in PLAN_BETAS]
    return out


def evaluate(case: Case) -> Result:
    cfg, data, law = case.law.cfg, case.law.dataset, case.law
    predicted = law.D.numpy()
    at_zero = solve_spectra(cfg, data, gamma=0.0).D
    solved = solve_spectra(cfg, data)
    return Result(
        case,
        solved.gamma,
        identity_error(at_zero, predicted, network_parameters(cfg, data).lam),
        compare_statistics(law, solved.D, predicted),
    )


def prior_q0_power(law: Law) -> float:
    """The q = 0 power of mode 1 without targets (sY2 = 0), the prior's at rate_lambda = 0."""
    tp = theory_parameters(law.cfg, law.dataset)
    return float(solve_mode(tp.lam, tp.sx2[0], 0.0, tp.sig2, tp.r, tp.delta).d[0])


def csv_rows(results: list[Result]) -> list[dict]:
    return [
        {
            "group": r.case.group,
            "case": r.case.name,
            "setting": r.case.index,
            "parametrisation": r.case.law.cfg.spatial.parametrisation,
            "N": r.case.law.cfg.net.N,
            "P": r.case.law.cfg.data.P,
            "beta": r.case.law.cfg.train.beta,
            "gamma": r.gamma,
            "identity_error_gamma0": f"{r.identity.max_relative:.3e}",
            "unresolved_power_share": f"{r.identity.dropped_share:.3e}",
            "statistic": row.statistic,
            "solved": f"{row.solved:.10g}",
            "predicted": f"{row.predicted:.10g}",
            "ratio": f"{row.ratio:.6f}",
        }
        for r in results
        for row in r.rows
    ]


def _setting_label(r: Result) -> str:
    cfg = r.case.law.cfg
    return f"{r.case.name} [{r.case.index}] {cfg.spatial.parametrisation}"


def identity_table(results: list[Result]) -> list[str]:
    lines = ["## gamma = 0: the solve against predicted_spectra", ""]
    lines += [
        (
            "| setting | N | P | beta | max abs(D_solve / D_pred - 1) | predicted power on q with "
            "lambda_q at round-off |"
        ),
        "|---|---|---|---|---|---|",
    ]
    return lines + [
        f"| {_setting_label(r)} | {r.case.law.cfg.net.N} | {r.case.law.cfg.data.P} | "
        f"{r.case.law.cfg.train.beta:g} | {r.identity.max_relative:.1e} | "
        f"{r.identity.dropped_share:.1e} |"
        for r in results
    ]


def preset_table(results: list[Result]) -> list[str]:
    presets = [r for r in results if r.case.group == "preset"]
    lines = ["## The config's gamma = D_out / N: solve / predicted per statistic", ""]
    lines += ["| statistic | " + " | ".join(_setting_label(r) for r in presets) + " |"]
    lines += ["|---|" + "---|" * len(presets)]
    lines += ["| gamma | " + " | ".join(f"{r.gamma:.4g}" for r in presets) + " |"]
    # the presets differ in K (2 or 3 latent modes), so rows are matched by statistic name and a
    # statistic a setting does not have is left blank
    widest = max(presets, key=lambda r: len(r.rows))
    for name in (x.statistic for x in widest.rows):
        ratios = [{x.statistic: x.ratio for x in r.rows}.get(name) for r in presets]
        cells = ["" if v is None else f"{v:.4f}" for v in ratios]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def explained_share(mf: float, gibbs: float, shift: float = 0.0) -> float:
    """(1 - MF) / (1 - Gibbs): the share of the exact gap the mean-field solve explains, with the
    Gibbs ratio moved by `shift` (positive: a smaller gap, a larger share)."""
    return (1 - mf) / (1 - gibbs - shift)


def scan_table(results: list[Result]) -> list[str]:
    lines = [f"## N-scan, smoke geometry at beta {SCAN_BETA:g}: q = 0 power of mode 1", ""]
    lines += [
        (
            "| N | gamma | mean field (penalty) | mean field (whitened) | Gibbs (exact) | "
            f"1 - MF | 1 - Gibbs | share explained | range (Gibbs +-{GIBBS_ROUNDING:g}) |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for N in SCAN_NS:
        pair = [r for r in results if r.case.name == f"smoke N={N}"]
        q0 = {r.case.law.cfg.spatial.parametrisation: r.rows[-1].ratio for r in pair}
        mf, gibbs = q0["whitened"], GIBBS_Q0_RATIO[N]
        low = explained_share(mf, gibbs, -GIBBS_ROUNDING)
        high = explained_share(mf, gibbs, GIBBS_ROUNDING)
        lines.append(
            f"| {N} | {pair[0].gamma:.4g} | {q0['penalty']:.4f} | {mf:.4f} | {gibbs:.2f} | "
            f"{1 - mf:.3f} | {1 - gibbs:.2f} | {explained_share(mf, gibbs):.2f} | "
            f"{low:.2f}-{high:.2f} |"
        )
    return lines


def beta_low_table(results: list[Result]) -> list[str]:
    """linear_ring_tiny (beta 0.25): the q = 0 power of mode 1 of the solve and of the prediction,
    each over the prior's."""
    tiny = [r for r in results if r.case.name == "linear_ring_tiny"]
    lines = ["## linear_ring_tiny (beta 0.25): q = 0 power of mode 1 against the prior", ""]
    lines += [
        "| setting | gamma | predicted / prior | mean field / prior | mean field / predicted |",
        "|---|---|---|---|---|",
    ]
    for r in tiny:
        prior, q0 = prior_q0_power(r.case.law), r.rows[-1]
        lines.append(
            f"| {_setting_label(r)} | {r.gamma:.4g} | {q0.predicted / prior:.4f} | "
            f"{q0.solved / prior:.4f} | {q0.ratio:.4f} |"
        )
    return lines


def plan_table(results: list[Result]) -> list[str]:
    """The plan's full geometry (N 64, n 8): the q = 0 power of mode 1 of the solve and of the
    prediction over the prior's, beside the recorded exact result."""
    lines = ["## The plan's full geometry (N 64, n 8): q = 0 power of mode 1", ""]
    lines += [
        (
            "| beta | gamma | predicted / prior | mean field / prior | mean field / predicted | "
            "recorded exact |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for r in (r for r in results if r.case.group == "plan"):
        prior, q0, beta = prior_q0_power(r.case.law), r.rows[-1], r.case.law.cfg.train.beta
        lines.append(
            f"| {beta:g} | {r.gamma:.4g} | {q0.predicted / prior:.4f} | {q0.solved / prior:.4f} "
            f"| {q0.ratio:.4f} | {PLAN_RECORDED[beta]} |"
        )
    return lines


def markdown(results: list[Result]) -> str:
    tables = (identity_table, preset_table, scan_table, beta_low_table, plan_table)
    return "\n\n".join("\n".join(table(results)) for table in tables) + "\n"


def write(results: list[Result], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = csv_rows(results)
    with open(out / "ring_meanfield_vs_predicted.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "ring_meanfield_vs_predicted.md").write_text(markdown(results))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    results = [evaluate(case) for case in cases()]
    write(results, args.out)
    print(markdown(results))


if __name__ == "__main__":
    main()
