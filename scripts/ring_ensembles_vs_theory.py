"""The SGLD ensembles of a linear-ring experiment against both predictions of each setting.

    uv run python scripts/ring_ensembles_vs_theory.py ROOT [--index I ...] [--out MD] [--csv CSV]

ROOT is an experiment made from a linear-ring preset (`python -m fct exp init ROOT --preset
linear_ring`, `linear_ring_tiny` or `linear_ring_equivalence`). For every setting (or the given
--index ones) the member-averaged final-state statistics (lag1, lagl, band, the mode-1/2 ratio
and the q = 0 shares), with their bootstrap SEs over members, are set beside
`predicted_spectra` and the finite-gamma mean field of the cached theory solve
(`python -m fct exp run ROOT --stage solve`), each with both rules' verdicts
(`fct.ring_view.theory_tables`). A setting that is not trained or not solved is reported with
what is missing. Prints the markdown; --out writes it too, --csv one row per (setting,
statistic, prediction). CPU only; reads the ROOT, never writes into it.
"""

import argparse
import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from fct import linear_ring as lr
from fct import ring_view as rv

CSV_HEADER = (
    "index", "parametrisation", "lr", "B", "statistic", "mode", "observed", "se", "prediction",
    "predicted", "delta_se", "z", "disagrees", "pipeline_fails",
)  # fmt: skip


def selected_runs(root: Path, indices: Sequence[int] | None) -> list[rv.RingRun]:
    """Every setting of ROOT in index order, or those of `indices` (LookupError for one the
    experiment does not have)."""
    runs = rv.load_ring_settings(root)
    if indices is None:
        return runs
    by_index = {run.chosen.setting.index: run for run in runs}
    if missing := sorted(set(indices) - set(by_index)):
        raise LookupError(f"{root} has settings {sorted(by_index)}, not {missing}")
    return [by_index[i] for i in indices]


def z_text(value: float, predicted: float, se: float) -> str:
    """(value - predicted) / se, or "n/a" for a zero SE, as the view's tables write it."""
    return f"{(value - predicted) / se:.4f}" if se > 0 else "n/a"


def csv_rows(run: rv.RingRun, comparison: lr.TheoryComparison) -> list[list]:
    """One row per statistic and prediction of a setting's comparison."""
    cfg, rows = run.law.cfg, []
    for check in comparison.checks:
        for i, stat in enumerate(comparison.stats):
            value, se = float(comparison.values[i]), float(comparison.se[i])
            predicted = float(check.predicted[i])
            rows.append([
                run.chosen.setting.index, cfg.spatial.parametrisation, f"{cfg.train.lr:g}",
                comparison.B, lr.statistic_name(stat, run.law.ell), lr.statistic_mode(stat),
                f"{value:.8g}", f"{se:.6g}", check.name, f"{predicted:.8g}",
                f"{float(check.delta_se[i]):.6g}", z_text(value, predicted, se),
                int(check.disagree[i]), int(check.pipeline_fails[i]),
            ])  # fmt: skip
    return rows


def write_csv(
    path: Path, runs: Mapping[str, rv.RingRun], comparisons: Mapping[str, lr.TheoryComparison]
) -> None:
    """One row per statistic and prediction of every compared setting (`csv_rows`)."""
    rows = [row for name, c in comparisons.items() for row in csv_rows(runs[name], c)]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="the experiment ROOT (holds exp.json)")
    parser.add_argument("--index", type=int, nargs="+", help="settings to compare (default all)")
    parser.add_argument("--out", type=Path, help="also write the markdown here")
    parser.add_argument("--csv", type=Path, help="write one row per statistic and prediction")
    parser.add_argument("--seed", type=int, default=0, help="of the bootstrap over members")
    args = parser.parse_args(argv)
    runs = {str(i): run for i, run in enumerate(selected_runs(args.root, args.index))}
    # one bootstrap per setting, shared by the markdown and the CSV
    comparisons = rv.compare_runs(runs, args.seed, log=lambda _: None)
    text = rv.theory_tables(runs, comparisons=comparisons)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n")
    if args.csv is not None:
        write_csv(args.csv, runs, comparisons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
