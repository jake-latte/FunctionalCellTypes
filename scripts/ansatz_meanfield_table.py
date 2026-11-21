"""The distance between the ansatz-restricted and the general mean-field solve on every setting of a
linear-variants preset, as a markdown table on stdout.

    uv run python scripts/ansatz_meanfield_table.py [--preset linear_variants_finite]
        [--dtype float32|float64]

Each setting's config comes from `fct.exp.setting_config` (the presets use linked axes, so N and
the task are read from it, never from an axis key) and its data from `fct.data.make_dataset` on
that config, in the run's dtype by default: the data the networks train on, cast to float64 by
the solve. --dtype float64 generates the data in float64, which is another draw of the same task
(the generator's draws depend on the dtype), with X Xᵀ and Y Yᵀ of an orthonormal teacher
commuting to float64 round-off instead of float32's. No training: the solve needs only the
data. Nothing is written to disk.
"""

import argparse
import time

import torch

from fct import ansatz_meanfield as am
from fct.config import Config, resolve_dtype
from fct.data import make_dataset
from fct.exp import expand, preset, setting_config
from fct.meanfield import config_linear_problem

COLUMNS = (
    "task", "N", "gamma", "commutator", "sweeps g / xx / yy",
    "dist xx", "dist yy", "of learned xx", "of learned yy",
    "predictor xx", "predictor yy", "mse g", "mse xx", "mse yy", "seconds",
)  # fmt: skip


def task_label(cfg: Config) -> str:
    """(i), (ii) or (iii) of the linear-variants program, from the data config."""
    d = cfg.data
    if d.teacher == "gaussian":
        return "(ii) gaussian"
    isotropic = len(set(d.latent_max)) == 1
    return "(i) orthonormal, isotropic" if isotropic else "(iii) orthonormal, anisotropic"


def commutator(prob) -> float:
    """||[XXᵀ, YYᵀ]|| / (||XXᵀ|| ||YYᵀ||) of the solved points (Frobenius)."""
    YY = prob.Y @ prob.Y.T
    C = prob.Phi0 @ YY - YY @ prob.Phi0
    return (C.norm() / (prob.Phi0.norm() * YY.norm())).item()


def setting_row(cfg: Config, dtype: torch.dtype) -> dict:
    """The table row of one setting: the general and both ansatz solves, and their distances."""
    t0 = time.time()
    dataset = make_dataset(cfg.data, torch.device("cpu"), dtype)
    prob, settings = config_linear_problem(cfg, dataset)
    c = am.compare_bases(prob, settings)
    if c.prior is None:
        raise RuntimeError(
            f"{task_label(cfg)}, N = {cfg.net.N}: the Y = 0 reference solve failed, so the "
            f"distance relative to the learned part is undefined ({c.reference_failure})"
        )
    xx, yy = c.distance["xx"], c.distance["yy"]
    sweeps = f"{c.general_sweeps} / {c.ansatz['xx'].n_sweeps} / {c.ansatz['yy'].n_sweeps}"
    return {
        "task": task_label(cfg),
        "N": cfg.net.N,
        "gamma": f"{prob.gamma:.4g}",
        "commutator": f"{commutator(prob):.2g}",
        "sweeps g / xx / yy": sweeps,
        "dist xx": f"{xx.kernel.max():.3g}",
        "dist yy": f"{yy.kernel.max():.3g}",
        "of learned xx": f"{xx.of_learned.max():.3g}",
        "of learned yy": f"{yy.of_learned.max():.3g}",
        "predictor xx": f"{xx.predictor:.3g}",
        "predictor yy": f"{yy.predictor:.3g}",
        "mse g": f"{xx.mse_general:.5g}",
        "mse xx": f"{xx.mse_ansatz:.5g}",
        "mse yy": f"{yy.mse_ansatz:.5g}",
        "seconds": f"{time.time() - t0:.1f}",
    }


def markdown(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(r[k]) for k in COLUMNS) + " |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", default="linear_variants_finite")
    parser.add_argument("--dtype", choices=["float32", "float64"], default=None)
    args = parser.parse_args()
    exp = preset(args.preset)
    rows = []
    for setting in expand(exp):
        cfg = setting_config(exp, setting)
        dtype = resolve_dtype(args.dtype or cfg.dtype)
        rows.append(setting_row(cfg, dtype))
        print(f"{setting.relpath}: done in {rows[-1]['seconds']} s", flush=True)
    print(markdown(rows))


if __name__ == "__main__":
    main()
