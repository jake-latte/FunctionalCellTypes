"""Hand-built results shared by the report tests: final MIR values that are unique per
(setting, layer, kind) and exact in binary, so tables can be compared with ==."""

from pathlib import Path

from fct.exp import ExpConfig, Setting, expand, preset
from fct.report import SettingResult

QUIET = {"log": lambda s: None}  # keyword arguments for run_setting: no progress output


def modularity_setting(task: str, L: int, phi: str, rate_lambda: float) -> Setting:
    """The setting of the modularity experiment with these values."""
    wanted = (task, L, phi, rate_lambda)
    return next(
        s
        for s in expand(preset("tiny"))
        if (s.task, s.axes["net.L"], s.axes["net.phi"], s.axes["train.rate_lambda"]) == wanted
    )


def known(setting: Setting, layer: int, kind: str) -> float:
    """Final MIR of `layer` (0-based) of `setting`: unique per (setting, layer, kind) and exact
    in binary, so the table can be compared with ==."""
    index = expand(preset("tiny")).index(setting)
    offset = {"raw": 0.5, "corrected": 0.25, "chance": 0.125}[kind]
    return offset + index / 128 + layer / 1024


def synthetic_history(setting: Setting) -> dict:
    """A history whose FIRST monitor call has different values, so only the last is final."""

    def column(kind: str) -> list[list[float]]:
        first = [-1.0] * setting.axes["net.L"]
        last = [known(setting, layer, kind) for layer in range(setting.axes["net.L"])]
        return [first, last]

    return {
        "monitor_epoch": [0, 6],
        "monitor_mir": column("raw"),
        "monitor_mir_corrected": column("corrected"),
        "monitor_mir_chance": column("chance"),
        "monitor_n_dead": [[0] * setting.axes["net.L"], [1] * setting.axes["net.L"]],
        "monitor_n_dead_corrected": [[0] * setting.axes["net.L"], [2] * setting.axes["net.L"]],
    }


def synthetic_results(missing=()) -> list[SettingResult]:
    out = []
    for s in expand(preset("tiny")):
        if s in missing:
            out.append(SettingResult(s, "missing", Path("nowhere")))
        else:
            out.append(SettingResult(s, "done", Path("here"), history=synthetic_history(s)))
    return out


TWO_LAMBDAS = [1e-6, 1.0]


def tiny_phase_exp() -> ExpConfig:
    """The axes of the lambda_exp preset with 2 points per lambda (1e-6 and 1), at the sizes of
    the `tiny` preset."""
    tree = preset("tiny").model_dump()
    tree["description"] = None
    tree["axes"] = {
        **preset("lambda_exp").axes,
        "train.rate_lambda": TWO_LAMBDAS,
        "train.weight_lambda": TWO_LAMBDAS,
    }
    return ExpConfig.model_validate(tree)


N_MEMBERS = 2
PT_AXES = {  # the axes of the modularity phase-transition experiment, two points each
    "net.phi": ["id", "tanh"],
    "spatial.hidden.kernel.length_scale": [0.0, 0.1],
    "train.weight_lambda": [1e-6, 1.0],
    "train.rate_lambda": [0.0, 1e-6],
}


def tiny_ensemble_exp() -> ExpConfig:
    """The axes of `modularity_phase_transition` (phi, hidden length scale, weight_lambda and
    rate_lambda; no depth axis, L = 1) at the sizes of the `tiny` preset: an ensemble of
    `N_MEMBERS` networks per setting, a 1-d grid spatial prior, SGLD. Settings are in index
    order, phi slowest and rate_lambda fastest."""
    tree = preset("phase_transition").model_dump()
    grid = {"embedding": {"kind": "grid", "shape": None, "seed": 0}}
    flat = {**grid, "kernel": {"length_scale": 0.0, "amplitude": 1.0}}
    tree.update(
        N=6,
        P=16,
        n_epochs=4,
        log_int=2,
        save_int=2,
        monitor_int=2,
        monitor_bins=4,
        monitor_shuffles=2,
        device="cpu",
        lr=0.01 / 6,
        description=None,
        B=N_MEMBERS,
        weight_lambda=1.0,
        linear_teacher={**preset("tiny").linear_teacher.model_dump(), "n_features": 8},
        spatial={
            "d": 1,
            "box": 1.0,
            "input": flat,
            "hidden": {**grid, "kernel": {"length_scale": 0.1, "amplitude": 1.0}},
            "output": flat,
            "min_rel_eig": 0.01,
            "lambda_max": None,
        },
        axes=PT_AXES,
    )
    return ExpConfig.model_validate(tree)
