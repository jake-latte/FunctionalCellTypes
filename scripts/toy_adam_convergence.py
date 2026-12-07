"""Convergence of the `toy_adam` preset under Adam: the measures along a run, to choose n_epochs
(docs/issues/toy-adam-preset.md).

A *run* is one spectrum of the `toy_adam` preset (every activation setting of it) at a chosen
length and lr; nothing else of the preset changes. Each setting is trained by
`fct.train.train_from_config`, the preset's own training, with a monitor that measures every
member every MONITOR_INT steps on the evaluation set: the fit (mse / signal), each penalty
(as the loss carries it, per sample), the sector-weight ratio q^_last / q^_0, the off-block
mass, the mixing summary, the non-negative fraction and the median b / b* over active neurons
(`fct.toy_analysis`). The monitor reads the net only, so the trajectory is the one the preset's
run takes. Rows are cached in ROOT/<run>/<setting>/rows.json; delete it to measure again.

    PYTHONPATH=. <venv>/bin/python scripts/toy_adam_convergence.py run two-lambda \
        --steps 200000 [--lr 0.003125] [--root tmp/toy_adam_conv]
    PYTHONPATH=. <venv>/bin/python scripts/toy_adam_convergence.py table two-lambda \
        --steps 200000 [--lr 0.003125] [--every 10]
    PYTHONPATH=. <venv>/bin/python scripts/toy_adam_convergence.py settle two-lambda --steps 200000

`settle` gives each measure's end value, its jitter and the step from which it stays on its
plateau (`settle_rows`).
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from fct.config import Config
from fct.data import Dataset, get_dataset
from fct.exp import expand, preset, setting_config, with_axes
from fct.model import Net
from fct.toy_analysis import (
    active_neurons,
    hidden_rates,
    loading_norms,
    mixing_summary,
    nonneg_fraction,
    off_block_mass,
    population_law,
    predicted_bias,
    sector_weights,
    toy_encoders,
    toy_sectors,
)
from fct.train import compute_loss, loss_coefficients, train_from_config

PRESET = "toy_adam"
DEFAULT_ROOT = Path("tmp/toy_adam_conv")
SPECTRA = "data.toy_sector_dims+data.toy_sector_radii"
SPECTRA_BY_NAME = {
    "iso": [[4], [1.0]],
    "two-lambda": [[2, 2], [1.0, 0.5]],
    "two-d": [[2, 4], [1.0, 1.0]],
}
MONITOR_POINTS = 100  # monitor calls per run
SETTLE_TOL = 0.01  # the smallest end band of `settle_rows`, relative to the end mean
PENALTIES = ("weight_l2", "rate_l2", "neg_l2", "bias_l2")
COLUMNS = ("fit", "q_ratio", "off_block", "mixing", "nonneg", "b_ratio", *PENALTIES)


def run_settings(spectrum: str, steps: int, lr: float) -> list[tuple[str, Config]]:
    """(name, config) of each activation setting of `spectrum` in a `steps`-long run at `lr`,
    monitored MONITOR_POINTS times."""
    base = preset(PRESET)
    axes = {**base.axes, SPECTRA: [SPECTRA_BY_NAME[spectrum]]}
    monitor_int = steps // MONITOR_POINTS
    exp = with_axes(base, axes).model_copy(
        update={"n_epochs": steps, "lr": lr, "monitor_int": monitor_int, "log_int": monitor_int,
                "save_int": steps}
    )  # fmt: skip
    return [(s.relpath.name, setting_config(exp, s)) for s in expand(exp)]


def member_row(cfg: Config, dataset: Dataset, net: Net) -> dict[str, float]:
    """The measures of one member `net` on the evaluation set (module docstring)."""
    sectors = toy_sectors(dataset)
    W, b = (t[0] for t in toy_encoders(net))
    _, parts = compute_loss(net, dataset.x, dataset.y, loss_coefficients(cfg.train))
    q = sector_weights(W, sectors)
    active = active_neurons(W)
    rates = hidden_rates(W, b, dataset.x, net.phi)
    _, radii = population_law(cfg, W.device, W.dtype)
    b_star = predicted_bias(loading_norms(W, sectors), radii)
    signal = dataset.y.square().mean().item()
    return {
        "fit": parts["mse"].item() / signal,
        "q_ratio": (q[-1] / q[0]).item(),
        "off_block": off_block_mass(W, sectors),
        "mixing": mixing_summary(loading_norms(W, sectors)),
        "nonneg": nonneg_fraction(rates, active)[1],
        "b_ratio": (b[active] / b_star[active]).median().item(),
        **{k: parts[k].item() if k in parts else 0.0 for k in PENALTIES},
    }


def train_setting(cfg: Config, directory: Path) -> list[dict]:
    """Train one setting with the measuring monitor; rows (step, member means and sds, wall
    seconds per step), cached in directory/rows.json."""
    cache = directory / "rows.json"
    if cache.exists():
        return json.loads(cache.read_text())
    dataset = get_dataset(directory, cfg)
    start = time.perf_counter()
    _, history = train_from_config(
        cfg, dataset, directory, log=lambda _: None,
        monitor=lambda net: member_row(cfg, dataset, net),
    )  # fmt: skip
    seconds_per_step = (time.perf_counter() - start) / cfg.train.n_epochs
    rows = [
        {"step": step, **_member_stats(history, i), "s_per_step": seconds_per_step}
        for i, step in enumerate(history["monitor_epoch"])
    ]
    cache.write_text(json.dumps(rows))
    return rows


def _member_stats(history: dict, i: int) -> dict[str, float]:
    """Mean and sd over members of every column at monitor call i."""
    out = {}
    for column in COLUMNS:
        values = torch.tensor(history[f"monitor_{column}"][i], dtype=torch.float64)
        out[column] = values.mean().item()
        out[f"{column}_sd"] = values.std().item() if values.numel() > 1 else math.nan
    return out


def run_dir(root: Path, spectrum: str, steps: int, lr: float) -> Path:
    return root / f"{spectrum}_steps{steps}_lr{lr:g}"


def table(rows: list[dict], every: int) -> str:
    """A markdown table of every `every`-th row and the last: member means (sd for the fit)."""
    picked = rows[::every] + ([rows[-1]] if (len(rows) - 1) % every else [])
    head = "| step | " + " | ".join(COLUMNS) + " |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 1)]
    for r in picked:
        cells = [f"{r[c]:.3g}" for c in COLUMNS]
        lines.append(f"| {r['step']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def settle_rows(rows: list[dict]) -> list[tuple[str, float, float, float, int]]:
    """Per column: (column, mean over the second half of the run, its jitter sd / |mean| there,
    the drift, the settled step). The drift is the last quarter's mean minus the third
    quarter's, over the second half's sd: a column on a plateau has |drift| of order 1 or less
    (jitter alone), a straight ramp gives sqrt(3) = 1.73 (its sd is then the ramp's own), and a
    slow trend shows as a large |drift| however small the jitter. The
    settled step is the first monitor step from which the column stays inside the end band,
    mean +- max(3 sd, SETTLE_TOL |mean|) of the second half; it means nothing for a column that
    still drifts."""
    n = len(rows)
    out = []
    for column in COLUMNS:
        values = torch.tensor([r[column] for r in rows], dtype=torch.float64)
        end = values[n // 2 :]
        mean, sd = end.mean().item(), end.std().item()
        third, last = values[n // 2 : 3 * n // 4].mean(), values[3 * n // 4 :].mean()
        drift = ((last - third) / sd).item() if sd > 0 else 0.0
        band = max(3 * sd, SETTLE_TOL * abs(mean))
        outside = [i for i, r in enumerate(rows) if abs(r[column] - mean) > band]
        settled = rows[outside[-1] + 1]["step"] if outside else rows[0]["step"]
        out.append((column, mean, sd / abs(mean) if mean else math.nan, drift, settled))
    return out


def settle_table(rows: list[dict]) -> str:
    lines = [
        "| measure | end mean | jitter sd/mean | drift (sd) | settled by step |",
        "|---|---|---|---|---|",
    ]
    for column, mean, jitter, drift, settled in settle_rows(rows):
        lines.append(f"| {column} | {mean:.4g} | {jitter:.2g} | {drift:+.2f} | {settled} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["run", "table", "settle"])
    parser.add_argument("spectrum", choices=list(SPECTRA_BY_NAME))
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--lr", type=float, default=preset(PRESET).lr)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--every", type=int, default=10, help="table: every n-th monitor row")
    parser.add_argument("--only", help="run: only the setting whose name contains this")
    args = parser.parse_args(argv)
    directory = run_dir(args.root, args.spectrum, args.steps, args.lr)
    for name, cfg in run_settings(args.spectrum, args.steps, args.lr):
        if args.only and args.only not in name:
            continue
        if args.command == "run":
            rows = train_setting(cfg, directory / name)
            print(f"{name}: {1e3 * rows[-1]['s_per_step']:.2f} ms/step", flush=True)
        elif (directory / name / "rows.json").exists():
            rows = json.loads((directory / name / "rows.json").read_text())
            print(f"\n### {name} ({1e3 * rows[-1]['s_per_step']:.2f} ms/step)\n")
            print(table(rows, args.every) if args.command == "table" else settle_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
