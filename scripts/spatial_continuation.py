"""Where does the spatial exact linear mean-field saddle point stop existing along β, and along
λ_max, for one setting of a spatial preset? Writes the path and the endpoint as CSV.

    uv run python scripts/spatial_continuation.py PRESET SETTING [--beta-stop B]
        [--lambda-max-stop LAM [--lambda-max-beta B]] [--rtol R] [--max-sweeps N] [--out DIR]

The setting's config is taken as one network (B = 1) on the CPU with phi = id (the problem of
`fct.meanfield.config_linear_problem`, every training point). In β: the start is the setting's
β, halved until the cold solve (from the prior, at the dampings of
`fct.meanfield.spatial_dampings`) converges; `fct.continuation.continue_saddle` then follows the
saddle point up to --beta-stop (default 100 times the setting's β), and if it stops short,
`locate_boundary` brackets the endpoint to --rtol and `classify_endpoint` names it. With
--lambda-max-stop the same is done in spatial.lambda_max at the fixed β --lambda-max-beta
(default: the setting's), from the setting's λ_max halved until solvable.

Files, per parameter, in --out (default tmp/spatial_continuation, created):
  <preset>_<setting>_<param>_path.csv      every solve, in order: stage ("path" or "bisection"),
                                           the parameter, converged, sweeps, the smallest
                                           per-mode margin, dΦ/dp, the amplification, the
                                           failure, tr C and tr Φ per layer;
  <preset>_<setting>_<param>_boundary.csv  one row: the start, whether the path reached its stop,
                                           the bracket (lo, hi, estimate, relative width,
                                           resolved), the classification and its evidence.
A summary is printed to stdout, and one line per solve to stderr as it runs. Nothing else is
written, no network is trained.
"""

import argparse
import csv
import dataclasses
import sys
import time
import warnings
from pathlib import Path

import torch

import fct.continuation as ct
import fct.linear_meanfield as lin
from fct.config import Config, resolve_dtype
from fct.data import make_dataset
from fct.exp import get_setting, preset, setting_config
from fct.meanfield import config_linear_problem, resolve_beta, spatial_dampings
from fct.tasks import Dataset

MAX_HALVINGS = 40


@dataclasses.dataclass(frozen=True)
class Outcome:
    """One parameter's continuation: the start found, the path, and (if it stopped short) the
    bracket and its classification."""

    name: str
    start: float
    path: ct.Path
    boundary: ct.Boundary | None
    verdict: ct.Classification | None


def setting_as_linear(name: str, index: int) -> Config:
    """The setting's config as one phi = id network on the CPU."""
    exp = preset(name)
    cfg = setting_config(exp, get_setting(exp, index))
    if cfg.spatial is None:
        raise ValueError(f"{name} setting {index} has no spatial prior")
    net = cfg.net.model_copy(update={"B": 1, "phi": "id"})
    return cfg.model_copy(update={"net": net, "device": "cpu"})


def solvable_start(make: ct.ProblemMaker, value: float, settings: lin.IterationSettings) -> float:
    """`value`, halved until the cold solve converges at one of the back-off's dampings.
    ValueError after MAX_HALVINGS."""
    for _ in range(MAX_HALVINGS):
        if ct.solve_at(make, value, settings, dampings=spatial_dampings(settings)).converged:
            return value
        value /= 2
    raise ValueError(f"no solvable start after {MAX_HALVINGS} halvings (down to {value:g})")


def continue_parameter(
    cfg: Config,
    dataset: Dataset,
    name: str,
    start: float,
    stop: float,
    rtol: float,
    max_sweeps: int | None = None,
) -> Outcome:
    """Continue the saddle point in `name` from a solvable start at or below `start` to `stop`,
    and bracket and classify the endpoint if the path stops short. The iteration settings are
    the config's, with the sweep cap `max_sweeps` if given."""
    make = ct.config_problem_maker(cfg, dataset, name)
    _, settings = config_linear_problem(cfg, dataset)
    if max_sweeps is not None:
        settings = dataclasses.replace(settings, max_sweeps=max_sweeps)
    # the first three of the back-off's dampings: each failed damping costs up to max_sweeps
    # sweeps, and a warm-started step that fails at η/4 is cheaper to retry with a smaller step
    dampings = spatial_dampings(settings)[:3]
    first = solvable_start(make, start, settings)
    path = ct.continue_saddle(
        make, ct.ParamPath(first, stop), settings, dampings=dampings, on_step=progress
    )
    if path.reached_stop:
        return Outcome(name, first, path, None, None)
    boundary = ct.locate_boundary(
        make, path, settings, rtol=rtol, dampings=dampings, on_step=progress
    )
    return Outcome(name, first, path, boundary, ct.classify_endpoint(path, boundary))


# ----------------------------------------------------------------------------- output
def progress(step: ct.PathStep) -> None:
    """One line per solve on stderr."""
    if step.accepted:
        what = (
            f"margin {step.min_margin:.4g}, tr Phi {sum(step.trace_Phi):.5g}, {step.sweeps} sweeps"
        )
    else:
        what = step.refused or step.failure
    print(f"  {step.param:.10g}: {what}", file=sys.stderr, flush=True)


def path_rows(outcome: Outcome) -> list[dict]:
    bisection = outcome.boundary.steps if outcome.boundary is not None else ()
    return [{"stage": "path"} | s.row() for s in outcome.path.steps] + [
        {"stage": "bisection"} | s.row() for s in bisection
    ]


def boundary_row(outcome: Outcome) -> dict:
    row = {"param": outcome.name, "start": outcome.start, "reached_stop": outcome.path.reached_stop}
    if outcome.boundary is None:
        return row | {"stop": outcome.path.path.stop}
    b = outcome.boundary
    row |= {"lo": b.lo.param, "hi": b.hi.param, "estimate": b.estimate, "width": b.width}
    row |= {"resolved": b.resolved, "kind": outcome.verdict.kind}
    return row | outcome.verdict.evidence


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary(outcome: Outcome) -> str:
    if outcome.boundary is None:
        return (
            f"{outcome.name}: from {outcome.start:g} the saddle point was followed to the stop "
            f"{outcome.path.path.stop:g} ({len(outcome.path.steps)} solves)"
        )
    b, v = outcome.boundary, outcome.verdict
    e = v.evidence
    return (
        f"{outcome.name}: from {outcome.start:g}, the branch ends at {b.estimate:.10g} "
        f"(bracket [{b.lo.param:.10g}, {b.hi.param:.10g}], relative width {b.width:.2g}): "
        f"{v.kind} ({e['why']}; margin {e['margin_end']:.3g} at the end, exponents: margin "
        f"{e['margin_exponent']:.2f}, tr Phi {e['trace_exponent']:.2f}, dPhi/dp "
        f"{e['dPhi_exponent']:.2f}, over {e['decades']:.2g} decades)"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("preset")
    parser.add_argument("setting", type=int)
    parser.add_argument("--beta-stop", type=float, default=None, help="default: 100 x beta")
    parser.add_argument("--lambda-max-stop", type=float, default=None)
    parser.add_argument("--lambda-max-beta", type=float, default=None, help="default: beta")
    parser.add_argument("--rtol", type=float, default=1e-6)
    # a warm-started solve that converges takes tens to hundreds of sweeps; a cap well below the
    # config's keeps the solves beyond the endpoint, which fail, from dominating the run time
    parser.add_argument("--max-sweeps", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("tmp/spatial_continuation"))
    args = parser.parse_args(argv)

    cfg = setting_as_linear(args.preset, args.setting)
    dataset = make_dataset(cfg.data, torch.device("cpu"), resolve_dtype(cfg.dtype))
    beta = resolve_beta(cfg)
    runs = [("beta", cfg, beta, 100 * beta if args.beta_stop is None else args.beta_stop)]
    if args.lambda_max_stop is not None:
        if cfg.spatial.lambda_max is None:
            parser.error("--lambda-max-stop needs a setting with spatial.lambda_max set")
        fixed = ct.with_parameter(
            cfg, "beta", beta if args.lambda_max_beta is None else args.lambda_max_beta
        )
        runs.append(("lambda_max", fixed, cfg.spatial.lambda_max, args.lambda_max_stop))
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.preset}_{args.setting}"
    for name, base, start, stop in runs:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lin.PriorToWorkingPrecisionWarning)
            outcome = continue_parameter(
                base, dataset, name, start, stop, args.rtol, args.max_sweeps
            )
        write_csv(args.out / f"{stem}_{name}_path.csv", path_rows(outcome))
        write_csv(args.out / f"{stem}_{name}_boundary.csv", [boundary_row(outcome)])
        print(f"{summary(outcome)} [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    sys.exit(main())
