"""Does the spatial exact linear mean-field solve converge on the shipped spatial presets, at their
real sizes? One markdown row per setting on stdout.

    uv run python scripts/spatial_meanfield_table.py [--preset NAME ...] [--timeout SECONDS]

The phi = id settings of each spatial preset (default: all presets with a spatial section) are
solved as `fct.meanfield.run_meanfield` would solve them, each on its own data:
`config_linear_problem` (the spectral problem, every training point), the Y = 0 reference and the
data solve, each with the damping back-off of `fct.meanfield.backed_off`. Nothing is written to
disk and no network is trained; the ensemble size B does not enter the theory and is ignored. A
preset without a phi = id setting has every setting solved as if net.phi were "id", marked
"(as id)" in the phi column: a hypothetical, since the solve stage refuses a nonlinear net.

Each setting runs in its own process, killed after --timeout seconds (default 600) and then
reported as "timeout"; a child that fails has its stderr printed and is reported as "error".
Columns: the setting's axis values; P, N, D_out, L; alpha and gamma; the
outcome ("solved", or the `IterationFailure` of the data solve's last failure); the damping it
converged at (or the dampings tried); the reference's damping; the data solve's accepted sweeps in
the last attempt; wall seconds for the setting; and the smallest per-mode margin
min λ_min(I + λ S T S) over the layers at the last accepted data sweep (`saddle_margins`): near 0
the saddle candidate is about to lose normalisability.
"""

import argparse
import json
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field

import torch

import fct.linear_meanfield as lin
from fct.config import Config, resolve_dtype
from fct.data import make_dataset
from fct.exp import expand, get_setting, preset, preset_names, setting_config
from fct.meanfield import backed_off, config_linear_problem, spatial_reference

COLUMNS = (
    "preset",
    "setting",
    "axes",
    "phi",
    "P",
    "N",
    "D_out",
    "L",
    "alpha",
    "gamma",
    "outcome",
    "eta",
    "reference eta",
    "sweeps",
    "seconds",
    "min margin",
)


@dataclass
class Row:
    preset: str
    setting: int
    axes: str
    phi: str
    P: int = 0
    N: int = 0
    D_out: int = 0
    L: int = 0
    alpha: float = float("nan")
    gamma: float = float("nan")
    outcome: str = ""
    # the damping the data solve converged at, or every damping it tried before failing
    etas: list[float] = field(default_factory=list)
    reference_eta: float | None = None  # None: the Y = 0 solve failed at every damping
    sweeps: int = 0
    seconds: float = float("nan")
    min_margin: float = float("nan")

    def cells(self) -> list[str]:
        numbers = (self.P, self.N, self.D_out, self.L)
        return [
            self.preset,
            str(self.setting),
            self.axes,
            self.phi,
            *map(str, numbers),
            f"{self.alpha:.3g}",
            f"{self.gamma:.3g}",
            self.outcome,
            ", ".join(f"{eta:g}" for eta in self.etas),
            "failed" if self.reference_eta is None else f"{self.reference_eta:g}",
            str(self.sweeps),
            f"{self.seconds:.0f}",
            f"{self.min_margin:.3g}",
        ]


def spatial_presets() -> list[str]:
    return [name for name in preset_names() if preset(name).spatial is not None]


def axes_label(name: str, index: int) -> str:
    """The setting's axis values, by the last part of each axis path."""
    axes = get_setting(preset(name), index).axes
    return ", ".join(f"{path.split('.')[-1]}={value}" for path, value in axes.items())


def solved_settings(name: str) -> list[int]:
    """The settings of a preset the table solves: its phi = id settings, or every setting (as
    id) when it has none (the others would repeat a phi = id setting's problem)."""
    exp = preset(name)
    configs = [setting_config(exp, s) for s in expand(exp)]
    linear = [i for i, cfg in enumerate(configs) if cfg.net.phi == "id"]
    return linear or list(range(len(configs)))


def linear_config(name: str, index: int) -> tuple[Config, str]:
    """The setting's config as one network on the CPU, and its phi column: phi = id itself, or
    a nonlinear phi replaced by id ("(as id)")."""
    exp = preset(name)
    cfg = setting_config(exp, get_setting(exp, index))
    phi = cfg.net.phi if cfg.net.phi == "id" else f"{cfg.net.phi} (as id)"
    net = cfg.net.model_copy(update={"B": 1, "phi": "id"})
    return cfg.model_copy(update={"net": net, "device": "cpu"}), phi


def quiet(_message: str) -> None:
    """The solves' log, unused: the row records what the table shows."""


def solve_setting(name: str, index: int) -> Row:
    """The row of one setting (in this process)."""
    cfg, phi = linear_config(name, index)
    row = Row(name, index, axes_label(name, index), phi)
    t0 = time.time()
    data = make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
    prob, settings = config_linear_problem(cfg, data)
    row.P, row.N, row.D_out, row.L = prob.Y.shape[0], cfg.net.N, prob.Y.shape[1], prob.L
    row.alpha, row.gamma = prob.alpha, prob.gamma
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        warnings.simplefilter("ignore", lin.ReferenceSolveFailedWarning)
        reference, row.reference_eta = spatial_reference(prob, settings, quiet)
        last: list[lin.Sweep] = []

        def attempt(damped: lin.IterationSettings) -> lin.Point:
            last.clear()
            return lin.solve_linear(prob, damped, lambda _k, sweep: last.append(sweep), reference)

        try:
            _, eta = backed_off(settings, attempt, quiet)
            row.outcome, row.etas = "solved", [eta]
        except lin.LinearIterationError as err:
            row.outcome, row.etas = err.reason.name, list(err.dampings)
    row.sweeps = len(last)
    if last:
        row.min_margin = float(lin.saddle_margins(prob, last[-1].point).min())
    row.seconds = time.time() - t0
    return row


def run_isolated(name: str, index: int, timeout: float) -> Row:
    """`solve_setting` in a child process, so that a setting over `timeout` seconds is killed
    and reported as "timeout" instead of holding up the table. A child that fails is reported
    as "error", its stderr printed to this process's stderr."""
    cmd = [sys.executable, __file__, "--one", name, str(index)]
    t0 = time.time()
    try:
        # the return code is read below, so that a failure shows the child's stderr
        done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return blank_row(name, index, "timeout", time.time() - t0)
    if done.returncode != 0:
        print(f"{name} setting {index} failed:\n{done.stderr}", file=sys.stderr, flush=True)
        return blank_row(name, index, "error", time.time() - t0)
    return Row(**json.loads(done.stdout.strip().splitlines()[-1]))


def blank_row(name: str, index: int, outcome: str, seconds: float) -> Row:
    """The row of a setting whose child gave no result."""
    cfg, phi = linear_config(name, index)
    row = Row(name, index, axes_label(name, index), phi, N=cfg.net.N, L=cfg.net.L)
    row.outcome, row.seconds = outcome, seconds
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--preset", nargs="*", default=None, help="presets (default: spatial)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per setting")
    parser.add_argument("--one", nargs=2, metavar=("PRESET", "INDEX"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.one is not None:  # the child process of `run_isolated`
        print(json.dumps(asdict(solve_setting(args.one[0], int(args.one[1])))))
        return
    names = args.preset or spatial_presets()
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for name in names:
        for index in solved_settings(name):
            row = run_isolated(name, index, args.timeout)
            print("| " + " | ".join(row.cells()) + " |", flush=True)


if __name__ == "__main__":
    main()
