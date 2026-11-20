"""How the SGLD step biases the large_data mse: the excess of the run over the exact theory
against the step h = N lr, from the results.json files of scripts/large_data_compare.py.

An O(h) bias (the Euler-Maruyama discretisation's leading order) halves when the step halves,
and the Richardson combination 2 m(h/2) - m(h) removes it. This script lists the excess of
every setting of every results.json given, and for each pair of runs at the same N and beta
whose steps differ by a factor 2 it reports the halving ratio, the Richardson extrapolation
and the bias per unit step, and the step at which that bias would equal --target-bias.

    PYTHONPATH=. <venv>/bin/python scripts/large_data_step_bias.py \
        tmp/large_data_compare/results.json tmp/step_test/compare_*/results.json \
        --target-bias 1.6e-4
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OBSERVABLES = ("mse", "test_mse")  # train and held-out error of one sample


@dataclass(frozen=True)
class Excess:
    """run - theory of one observable at one setting, with the SE of both combined."""

    source: str
    N: int
    beta: float
    step: float
    value: float
    se: float
    rel: float


# --------------------------------------------------------------------------- I/O


def load_settings(path: Path) -> list[dict]:
    return json.loads(path.read_text())["settings"]


# --------------------------------------------------------------------------- analysis


def excess(setting: dict, name: str, source: str = "") -> Excess:
    rows = [r for r in setting["comparison"] if r["observable"] == name]
    if len(rows) != 1:
        raise KeyError(f"{name}: {len(rows)} comparison rows at N = {setting['N']}, expected 1")
    r = rows[0]
    return Excess(
        source=source,
        N=int(setting["N"]),
        beta=float(setting["beta"]),
        step=float(setting["sgld_step"]),
        value=r["run"] - r["theory"],
        se=float(np.hypot(r["run_se"], r["theory_se"])),
        rel=r["run"] / r["theory"] - 1,
    )


def check_halving(coarse: Excess, fine: Excess) -> None:
    """ValueError unless fine is the setting of coarse at half its step."""
    if (coarse.N, coarse.beta) != (fine.N, fine.beta):
        raise ValueError(
            f"a step pair needs the same N and beta: got N = {coarse.N}, beta = {coarse.beta} "
            f"and N = {fine.N}, beta = {fine.beta}"
        )
    if not np.isclose(fine.step, coarse.step / 2, rtol=1e-6):
        raise ValueError(f"step {fine.step:g} is not half of {coarse.step:g}")


def halving_ratio(coarse: Excess, fine: Excess) -> tuple[float, float]:
    """excess(h/2) / excess(h) and its delta-method SE: 1/2 for an O(h) bias."""
    check_halving(coarse, fine)
    ratio = fine.value / coarse.value
    return ratio, abs(ratio) * float(np.hypot(coarse.se / coarse.value, fine.se / fine.value))


def richardson(coarse: Excess, fine: Excess) -> tuple[float, float]:
    """2 excess(h/2) - excess(h): the excess with its O(h) part removed, and its SE (the two
    runs are independent)."""
    check_halving(coarse, fine)
    return 2 * fine.value - coarse.value, float(np.hypot(2 * fine.se, coarse.se))


def step_coefficient(p: Excess) -> tuple[float, float]:
    """excess / h, the bias per unit step if it is linear in h, with its SE."""
    return p.value / p.step, p.se / p.step


def step_for_bias(coefficient: float, bias: float) -> float:
    """The step at which a bias linear in h, coefficient x h, equals `bias`."""
    if coefficient <= 0:
        raise ValueError(f"the bias per unit step must be positive, got {coefficient:g}")
    return bias / coefficient


def halving_pairs(points: list[Excess]) -> list[tuple[Excess, Excess]]:
    """Every (coarse, fine) pair of points at the same N and beta with fine.step = coarse.step/2."""
    return [
        (c, f)
        for c in points
        for f in points
        if (c.N, c.beta) == (f.N, f.beta) and np.isclose(f.step, c.step / 2, rtol=1e-6)
    ]


# --------------------------------------------------------------------------- report


def excess_table(points: list[Excess]) -> str:
    lines = [
        "| source | N | beta | step h | run - theory ± SE | z | rel. | (run - theory) / h |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in sorted(points, key=lambda p: (p.beta, p.N, p.step)):
        coef, coef_se = step_coefficient(p)
        lines.append(
            f"| {p.source} | {p.N} | {p.beta:g} | {p.step:.4g} | {p.value:+.5f} ± {p.se:.5f} | "
            f"{p.value / p.se:+.1f} | {100 * p.rel:+.2f}% | {coef:.4f} ± {coef_se:.4f} |"
        )
    return "\n".join(lines)


def pair_table(pairs: list[tuple[Excess, Excess]], target_bias: float | None) -> str:
    head = "| N | beta | steps | ratio h/2 : h ± SE | Richardson 2 m(h/2) - m(h) ± SE (z) |"
    if target_bias is not None:
        head += f" step for a bias of {target_bias:g} (from the h/2 run) |"
    lines = [head, "|" + "---|" * head.count(" | ") + "---|"]
    for c, f in pairs:
        ratio, ratio_se = halving_ratio(c, f)
        value, se = richardson(c, f)
        row = (
            f"| {c.N} | {c.beta:g} | {c.step:.4g}, {f.step:.4g} | {ratio:.2f} ± {ratio_se:.2f} | "
            f"{value:+.5f} ± {se:.5f} ({value / se:+.1f}) |"
        )
        if target_bias is not None:
            row += f" {step_for_bias(step_coefficient(f)[0], target_bias):.4f} |"
        lines.append(row)
    return "\n".join(lines)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, nargs="+", help="results.json of the comparison")
    parser.add_argument("--target-bias", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    for name in OBSERVABLES:
        points = [
            excess(s, name, source=path.parent.name)
            for path in args.results
            for s in load_settings(path)
        ]
        print(f"## {name}\n\n{excess_table(points)}\n")
        print(f"{pair_table(halving_pairs(points), args.target_bias)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
