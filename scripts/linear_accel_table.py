"""Sweeps and CPU seconds of the exact linear solve with and without Anderson acceleration, on every
setting of the shipped presets that is solved exactly (net.phi "id"), as a markdown table on
stdout.

    uv run python scripts/linear_accel_table.py [--preset NAME ...]

Each setting's config comes from `fct.exp.setting_config` and its data from `fct.data.make_dataset`
in the run's dtype (the data the networks train on; the solve casts to float64), and is solved by
`fct.linear_meanfield.solve_linear` as `run_meanfield` would, Y = 0 reference solve included,
once with linear_accel "none" (the damped Picard iteration alone) and once with "anderson" (the
default). A setting whose solve stage refuses it (n_points above P) is listed with the reason.
Sweeps are "reference + data"; seconds are wall time of both solves on the CPU; "dist" is the
largest relative Frobenius distance between the two solves' kernels over the layers. No
training, nothing written to disk.
"""

import argparse
import dataclasses
import time
import warnings

import torch

import fct.linear_meanfield as lin
from fct.config import Config, resolve_dtype
from fct.data import make_dataset
from fct.exp import expand, preset, preset_names, setting_config
from fct.meanfield import config_linear_problem

COLUMNS = ("preset", "setting", "P", "L", "gamma", "none sweeps", "anderson sweeps (extrapolated)",
           "none s", "anderson s", "dist")  # fmt: skip


@dataclasses.dataclass
class Run:
    reference: int = 0
    data: int = 0
    extrapolated: int = 0
    seconds: float = 0.0
    Phi: torch.Tensor | None = None
    failure: str = ""

    def sweeps(self) -> str:
        return self.failure or f"{self.reference} + {self.data}"


def solve_counted(prob: lin.LinearProblem, settings: lin.IterationSettings) -> Run:
    """The solve of `solve_linear`, counting the reference and the data sweeps."""
    run, t0 = Run(), time.time()
    counted = {"reference": 0}

    def count_reference(message: str) -> None:
        if "converged in" in message:
            counted["reference"] = int(message.split("converged in ")[1].split()[0])

    def count_data(_k: int, sweep: lin.Sweep) -> None:
        run.data += 1
        run.extrapolated += sweep.accelerated

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
        try:
            reference = lin.reference_saddle(prob, settings, count_reference)
            run.Phi = lin.solve_linear(prob, settings, count_data, reference).Phi
        except lin.LinearIterationError as err:
            run.failure = f"failed: {str(err)[22:90]}"
    run.reference, run.seconds = counted["reference"], time.time() - t0
    return run


def setting_row(name: str, relpath: str, cfg: Config) -> dict:
    row = {"preset": name, "setting": relpath, "P": cfg.data.P, "L": cfg.net.L}
    dataset = make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
    try:
        prob, settings = config_linear_problem(cfg, dataset)
    except ValueError as err:
        return row | {"gamma": "", "none sweeps": f"refused: {err}"}
    runs = {a: solve_counted(prob, dataclasses.replace(settings, accel=a)) for a in ("none", "anderson")}  # fmt: skip
    none, anderson = runs["none"], runs["anderson"]
    dist = ""
    if none.Phi is not None and anderson.Phi is not None:
        d = torch.linalg.matrix_norm(anderson.Phi - none.Phi) / torch.linalg.matrix_norm(none.Phi)
        dist = f"{d.max().item():.1e}"
    return row | {
        "gamma": f"{prob.gamma:.3g}",
        "none sweeps": none.sweeps(),
        "anderson sweeps (extrapolated)": f"{anderson.sweeps()} ({anderson.extrapolated})",
        "none s": f"{none.seconds:.2f}",
        "anderson s": f"{anderson.seconds:.2f}",
        "dist": dist,
    }


def markdown(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in COLUMNS) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", nargs="*", default=None, help="default: every preset")
    args = parser.parse_args()
    rows = []
    for name in args.preset or preset_names():
        exp = preset(name)
        for setting in expand(exp):
            cfg = setting_config(exp, setting)
            if not cfg.meanfield.is_exact_linear(cfg.net.phi):
                continue
            rows.append(setting_row(name, str(setting.relpath), cfg))
            print(f"{name} {setting.relpath}: {rows[-1]}", flush=True)
    print(markdown(rows))


if __name__ == "__main__":
    main()
