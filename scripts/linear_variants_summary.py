"""The headline numbers of a linear-variants run, read from its executed notebook: the summary
rows as CSV, and the derived numbers the results report quotes.

    uv run python scripts/linear_variants_summary.py NOTEBOOK.ipynb OUT.csv
    uv run python scripts/linear_variants_summary.py --report FINITE.csv EXTENSIVE.csv
    uv run python scripts/linear_variants_summary.py --report --tables FINITE.csv EXTENSIVE.csv
    uv run python scripts/linear_variants_summary.py --correlations ROOT

The first form reads the rows the notebook's summary cell displayed
(`fct.linear_variants_view.summary_rows_of_notebook`), so the CSV holds exactly the numbers of
the notebook. The second prints, from the two CSVs, every range, count and test statistic the
report `docs/results/linear_variants_2026-11.md` quotes (`report_numbers`); the third, the
report's per-setting tables (`report_tables`). The fourth prints how strongly the chains of the three tasks at one N are correlated (they share their seeds),
from the cached sample reductions of a ROOT (read only).
"""

import argparse
import csv
import itertools
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import nbformat
import numpy as np

from fct import linear_variants_view as vv

Row = dict[str, object]


def write_csv(rows: Sequence[Row], out: Path) -> None:
    """The rows as CSV (a None, a non-finite value, as an empty field)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[Row]:
    """The rows of a summary CSV, numbers parsed (an empty field is NaN)."""
    with path.open() as f:
        return [{k: _parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _parse(text: str):
    if text in ("True", "False"):
        return text == "True"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text) if text else math.nan
    except ValueError:
        return text


def _span(values: Sequence[float], spec: str) -> str:
    if not values:
        return "no setting"
    return f"{min(values):{spec}} to {max(values):{spec}}"


def _select(rows: Sequence[Row], **match) -> list[Row]:
    def keep(r: Row) -> bool:
        return all(
            (r[k] in v) if isinstance(v, tuple) else (v(r[k]) if callable(v) else r[k] == v)
            for k, v in match.items()
        )

    return [r for r in rows if keep(r)]


def stouffer(z: Sequence[float]) -> float:
    """sum z / sqrt(n): the combined z of n independent z-scores."""
    return float(np.sum(z) / math.sqrt(len(z)))


def ratios_per_doubling(rows: Sequence[Row], key: str) -> list[float]:
    """row[key] at each N over its value at 2N, in order of N. ValueError unless consecutive
    widths double, since the ratio is quoted per doubling."""
    ordered = sorted(rows, key=lambda r: r["N"])
    pairs = list(itertools.pairwise(ordered))
    if any(b["N"] != 2 * a["N"] for a, b in pairs):
        raise ValueError(f"the widths {[r['N'] for r in ordered]} do not double")
    return [a[key] / b[key] for a, b in pairs]


def report_numbers(finite: Sequence[Row], extensive: Sequence[Row]) -> dict[str, str]:
    """Every number of the report derived from the summary rows, by a short key."""
    both = [*finite, *extensive]
    iso, aniso = ("(i)", "(ii)"), "(iii)"
    out: dict[str, str] = {}

    def put(key: str, rows: Sequence[Row], value: Callable[[Row], float], spec: str) -> None:
        out[key] = _span([value(r) for r in rows], spec)

    for name, rows in (("finite", finite), ("extensive", extensive)):
        put(f"post mse {name}", rows, lambda r: r["post_test_mse"], ".3f")
        put(f"single mse {name}", rows, lambda r: r["single_test_mse"], ".3f")
        put(f"general sweeps {name}", rows, lambda r: r["mf_sweeps"], "d")
        out[f"ansatz sweeps {name}"] = _span(
            [r[k] for r in rows for k in ("ansatz_xx_sweeps", "ansatz_yy_sweeps")], "d"
        )
        for label, tasks in (("(i),(ii)", iso), ("(iii)", (aniso,))):
            put(f"unexplained {name} {label}", _select(rows, task=tasks),
                lambda r: r["post_test_mse"] / r["zero_predictor_test_mse"], ".1%")  # fmt: skip
    put("baseline", both, lambda r: r["train_mean_predictor_test_mse"], ".2f")
    put("margin (SE)", both, lambda r: r["margin_se"], ".0f")
    out["solved"] = f"{sum(bool(r['solved']) for r in both)} of {len(both)}"

    # Section 5: the general mean field against the samples.
    close = [*finite, *_select(extensive, N=lambda n: n >= 128)]
    put("phi raw (finite, extensive N>=128)", close, lambda r: r["phi_raw"], ".2%")
    put("phi debiased (finite, extensive N>=128)", close, lambda r: r["phi"], ".2%")
    put("phi upper end (finite, extensive N>=128)", close, lambda r: r["phi_hi"], ".2%")
    put("phi z (finite, extensive N>=128)", close, lambda r: r["phi_z"], ".2f")
    for name, rows in (("finite", finite), ("extensive", extensive)):
        put(f"trace z {name}", rows, lambda r: r["trace_z"], "+.2f")
        put(f"|trace z| {name}", rows, lambda r: abs(r["trace_z"]), ".2f")
        out[f"trace z < 0 {name}"] = f"{sum(r['trace_z'] < 0 for r in rows)} of {len(rows)}"
    for task in vv.TASKS:
        z = [r["trace_z"] for r in _select(finite, task=task)]
        out[f"trace z Stouffer finite {task} (within task, seeds differ by N)"] = (
            f"{stouffer(z):+.2f}"
        )
    put("trace offset finite (samples / mean field - 1)", finite,
        lambda r: r["trace"] / r["trace_mf"] - 1, "+.2%")  # fmt: skip
    put("learned trace rise", both, lambda r: r["trace_mf"] / r["trace_prior"] - 1, ".0%")
    for r in _select(extensive, N=(64, 128)):
        lo, hi = r["phi_lo"], r["phi_hi"]
        out[f"phi extensive {r['task']} N={r['N']}"] = (
            f"{r['phi']:.2%} [{lo:.2%}, {hi:.2%}], z {r['phi_z']:.2f}, "
            f"of learned {r['phi_of_learned']:.1%}, trace z {r['trace_z']:+.2f}, "
            f"trace offset {r['trace'] / r['trace_mf'] - 1:+.2%}"
        )
    put("outputs raw finite", finite, lambda r: r["outputs_raw"], ".1%")
    put("outputs raw extensive", extensive, lambda r: r["outputs_raw"], ".1%")
    put("outputs debiased finite", finite, lambda r: r["outputs"], ".1%")
    put("outputs debiased extensive", extensive, lambda r: r["outputs"], ".1%")
    put("outputs z", both, lambda r: r["outputs_z"], ".1f")

    # Section 6: the ansatz against the general solve.
    for name, rows in (("finite", finite), ("extensive", extensive)):
        commuting = _select(rows, task=("(i)", "(iii)"))
        put(f"ansatz xx (i),(iii) {name}", commuting, lambda r: r["ansatz_xx"], ".1e")
        put(f"ansatz yy (i),(iii) {name}", commuting, lambda r: r["ansatz_yy"], ".1e")
        put(f"commutator (i),(iii) {name}", commuting, lambda r: r["commutator"], ".1e")
        gauss = _select(rows, task="(ii)")
        put(f"ansatz xx (ii) {name}", gauss, lambda r: r["ansatz_xx"], ".2%")
        put(f"ansatz yy (ii) {name}", gauss, lambda r: r["ansatz_yy"], ".1%")
        put(f"ansatz xx of learned (ii) {name}", gauss,
            lambda r: r["ansatz_xx_of_learned"], ".0%")  # fmt: skip
        put(f"commutator (ii) {name}", gauss, lambda r: r["commutator"], ".2g")
        put(f"samples vs ansatz xx z (ii) {name}", gauss,
            lambda r: r["samples_vs_ansatz_xx_z"], ".1f")  # fmt: skip
        put(f"samples vs ansatz xx (ii) {name}", gauss,
            lambda r: r["samples_vs_ansatz_xx"], ".2%")  # fmt: skip
        put(f"samples vs general z (ii) {name}", gauss, lambda r: r["phi_z"], ".2f")
    ratios = ratios_per_doubling(_select(extensive, task="(ii)"), "commutator")
    out["commutator (ii) extensive, falls per doubling of N by"] = ", ".join(
        f"{x:.1f}" for x in ratios
    )
    for r in _select(extensive, task="(ii)"):
        out[f"(ii) extensive N={r['N']}"] = (
            f"commutator {r['commutator']:.2g}, ansatz xx {r['ansatz_xx']:.2%}, samples vs "
            f"ansatz xx {r['samples_vs_ansatz_xx']:.2%} [{r['samples_vs_ansatz_xx_lo']:.2%}, "
            f"{r['samples_vs_ansatz_xx_hi']:.2%}] z {r['samples_vs_ansatz_xx_z']:.1f}"
        )

    # Section 2: tuning.
    put("MIR (i),(ii)", _select(both, task=iso), lambda r: r["mir_corrected"], ".3f")
    put("MIR (iii)", _select(both, task=aniso), lambda r: r["mir_corrected"], ".3f")
    put("alignment", both, lambda r: r["alignment"], ".3f")
    put("alignment prior", both, lambda r: r["alignment_prior"], ".3f")
    put("MIR samples - prior (z)", both, lambda r: _mir_gap(r)[0] / _mir_gap(r)[1], "+.1f")
    for r in both:
        gap, se = _mir_gap(r)
        if abs(gap / se) > 2:
            key = f"MIR gap {r['regime']} {r['task']} N={r['N']}"
            out[key] = f"{gap:+.3f} ± {se:.3f} ({gap / se:+.1f} SE)"
    return out


def _mir_gap(r: Row) -> tuple[float, float]:
    """(samples - prior, its SE) of the corrected MIR."""
    gap = r["mir_corrected"] - r["mir_corrected_prior"]
    return gap, math.hypot(r["mir_corrected_se"], r["mir_corrected_prior_se"])


def _table(header: Sequence[str], lines: Sequence[Sequence[str]]) -> str:
    rows = [header, ["---"] * len(header), *lines]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def _interval(r: Row, name: str, spec: str) -> str:
    """The debiased distance with its d² ± 2 SE interval and z."""
    est, lo, hi, z = (r[f"{name}{s}"] for s in ("", "_lo", "_hi", "_z"))
    return f"{est:{spec}} [{lo:{spec}}, {hi:{spec}}], z {z:+.2f}"


SOLVED_HEADER = ["regime", "task", "N", "one sample", "posterior mean ± SE",
                 "training-mean baseline", "unexplained", "margin (SE)"]  # fmt: skip
MEANFIELD_HEADER = ["regime", "task", "N", "raw / noise", "debiased [d² ± 2 SE], z",
                    "of learned", "tr Φ / P: samples ± SE vs mean field (z); prior",
                    "outputs: debiased [d² ± 2 SE], z"]  # fmt: skip
TUNING_HEADER = ["regime", "task", "N", "MIR corrected: samples / prior", "gap (SE)",
                 "axis alignment: samples / prior", "MI-overlap contrast: samples / prior"]  # fmt: skip


def _setting(r: Row) -> list[str]:
    return [str(r["regime"]), str(r["task"]), str(r["N"])]


def _solved_line(r: Row) -> list[str]:
    unexplained = r["post_test_mse"] / r["zero_predictor_test_mse"]
    return [
        *_setting(r),
        f"{r['single_test_mse']:.4f}",
        f"{r['post_test_mse']:.4f} ± {r['post_test_mse_se']:.4f}",
        f"{r['train_mean_predictor_test_mse']:.3f}",
        f"{unexplained:.1%}",
        f"{r['margin_se']:.0f}",
    ]


def _meanfield_line(r: Row) -> list[str]:
    trace = f"{r['trace']:.4f} ± {r['trace_se']:.4f} vs {r['trace_mf']:.4f}"
    return [
        *_setting(r),
        f"{r['phi_raw']:.2%} / {r['phi_noise']:.2%}",
        _interval(r, "phi", ".2%"),
        f"{r['phi_of_learned']:.1%}",
        f"{trace} ({r['trace_z']:+.2f}); {r['trace_prior']:.4f}",
        _interval(r, "outputs", ".1%"),
    ]


def _tuning_line(r: Row) -> list[str]:
    samples = f"{r['mir_corrected']:.3f} ± {r['mir_corrected_se']:.3f}"
    prior = f"{r['mir_corrected_prior']:.3f} ± {r['mir_corrected_prior_se']:.3f}"
    gap, se = _mir_gap(r)
    return [
        *_setting(r),
        f"{samples} / {prior}",
        f"{gap / se:+.1f}",
        f"{r['alignment']:.3f} / {r['alignment_prior']:.3f}",
        f"{r['mi_contrast']:.2f} / {r['mi_contrast_prior']:.2f}",
    ]


def report_tables(rows: Sequence[Row]) -> str:
    """The report's per-setting tables (sections 1, 5 and 2) as markdown, every entry read from
    the summary rows, so the report holds no hand-copied number."""
    sections = [
        ("1. Solved?", SOLVED_HEADER, _solved_line),
        ("5. The general mean field against the samples", MEANFIELD_HEADER, _meanfield_line),
        ("2. Tuning", TUNING_HEADER, _tuning_line),
    ]
    return "\n\n".join(
        f"### {title}\n\n{_table(header, [line(r) for r in rows])}"
        for title, header, line in sections
    )


def chain_trace_correlations(root: Path) -> dict[int, dict[str, float]]:
    """Per width N, the correlation over chains of each chain's mean tr Φ / P between every
    pair of tasks. The tasks at one N share the network seeds, so their chains are not
    independent replications; this measures how far. Reads the cached sample reductions."""
    traces: dict[int, dict[str, np.ndarray]] = {}
    for task, settings in vv.done_by_task(root).items():
        for s in settings:
            phi = vv.setting_reduction(s).phi.mean(1)
            traces.setdefault(s.N, {})[task] = (
                phi.diagonal(dim1=-2, dim2=-1).sum(-1) / s.P
            ).numpy()
    return {
        N: {
            f"{a} {b}": float(np.corrcoef(t[a], t[b])[0, 1])
            for i, a in enumerate(t)
            for b in list(t)[i + 1 :]
        }
        for N, t in sorted(traces.items())
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "inputs", type=Path, nargs="+",
        help="NOTEBOOK OUT.csv; two CSVs with --report; a ROOT with --correlations",
    )  # fmt: skip
    parser.add_argument("--report", action="store_true", help="print the report's numbers")
    parser.add_argument(
        "--tables", action="store_true",
        help="with --report: print the report's per-setting tables (markdown) instead",
    )  # fmt: skip
    parser.add_argument(
        "--correlations", action="store_true",
        help="print the per-chain tr Φ / P correlations between the tasks at each N",
    )  # fmt: skip
    args = parser.parse_args()
    if args.tables and not args.report:
        parser.error("--tables goes with --report")
    expected = 1 if args.correlations else 2
    if len(args.inputs) != expected:
        parser.error(f"expected {expected} paths, got {len(args.inputs)}")
    if args.correlations:
        for N, pairs in chain_trace_correlations(*args.inputs).items():
            print(f"N = {N}: " + ", ".join(f"{k} {v:.3f}" for k, v in pairs.items()))
        return
    if args.report and args.tables:
        finite, extensive = map(read_csv, args.inputs)
        print(report_tables([*finite, *extensive]))
        return
    if args.report:
        for key, value in report_numbers(*map(read_csv, args.inputs)).items():
            print(f"{key}: {value}")
        return
    notebook, out = args.inputs
    rows = vv.summary_rows_of_notebook(nbformat.read(notebook, as_version=4))
    write_csv(rows, out)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
