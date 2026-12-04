"""Build and execute `phase_transition.ipynb`, the phase-transition notebook, the results viewer
of an experiment over (weight_lambda, rate_lambda) and any other axes: `lambda_exp` (depth and
activation) or `modularity_phase_transition` (activation and the hidden length scale, an ensemble
per setting).

The notebook reads the axes from the experiment. Pick a setting by its facet values (the axes that
are not the two lambdas), lambda_r, lambda_w and, for an ensemble, a member, and see its loss
curves, example outputs, MIR over training and the tuning curves of its neurons; then the MIR of
the whole facet as one heat-map per hidden layer and as a scatter against lambda_r / lambda_w. An
ensemble's cell is the mean over its members with the standard error. All logic is in
`fct.exp_view` and `fct.report`; each cell only calls it. Run

    python notebooks/build_phase_transition.py ROOT          # execute: tmp/phase_transition.ipynb
    python notebooks/build_phase_transition.py --no-execute  # source only, to notebooks/

ROOT is the experiment directory (the one holding exp.json); `$FCT_EXP_ROOT` works too. Only the
source notebook is committed; an executed one records the ROOT path and its figures are large, so it
goes to the git-ignored tmp/ unless --out says otherwise.
"""

import argparse
import os
from pathlib import Path

from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from fct.explanations import MIR_EXPLANATION
from fct.report import ROOT_ENV
from notebooks.build_modularity import execute_notebook, write_notebook
from notebooks.formatting import format_code_cells

SOURCE_OUT = Path(__file__).with_name("phase_transition.ipynb")
EXECUTED_OUT = Path(__file__).parents[1] / "tmp" / "phase_transition.ipynb"

INTRO = """# Phase transition in modularity: one setting, then the whole experiment

Set the experiment ROOT in the first code cell and the ensemble MEMBER in the second, then choose a
setting in the selector cell. The heat-maps are over (lambda_w, lambda_r); every other axis of the
experiment is a facet, listed below the load. Requested values are snapped to the nearest axis
value (lambdas on a log scale; a lambda of 0 only if it is an axis value) and the value used is
printed; a facet axis left out of `FACETS` takes its first value. A setting still running is shown
from its latest checkpoint and labelled "provisional"; a setting with no checkpoint gets a message
and no plots. In an ensemble experiment every setting is B networks: the single-setting section
shows member `MEMBER` (with the spread of the final MIR over all members), while the last two
figures show the mean over members with the standard error. `MIR_KIND` picks the
shuffle-bias-corrected MIR (default) or the raw one for the tuning order and both global figures."""

PARAMETERS = """ROOT = None  # the experiment ROOT (holds exp.json); None reads $FCT_EXP_ROOT"""

MEMBER = """# Member of each ensemble shown in the single-setting section and the tuning. The results
# are loaded for it: change it and rerun this cell and the load cell below.
MEMBER = 0  # 0 for single networks"""

SETUP = """import matplotlib as mpl

from fct.exp_view import (
    axes_text,
    choose_setting,
    facet_of,
    load_exp_results,
    matrix_items,
    member_items,
    ratio_items,
    snap_text,
    tuning_items,
)
from fct.report import exp_root_from_env, overview_text, setting_items, show

mpl.rcParams["figure.dpi"] = 100
ROOT = ROOT or exp_root_from_env()
RESULTS = load_exp_results(ROOT, MEMBER)
show([overview_text(RESULTS), axes_text(RESULTS)])"""

SELECTOR = """# Facet axis -> value, e.g. {"net.phi": "tanh", "net.L": 1}; a number is snapped to the
# nearest axis value, a name must be exact, an axis left out takes its first value.
FACETS = {}
LAMBDA_R = 1e-3  # rate regulariser, snapped to the nearest axis value
LAMBDA_W = 1e-3  # weight regulariser, snapped to the nearest axis value
MIR_KIND = "corrected"  # "corrected" (shuffle-bias-corrected) or "raw"; used below

CHOICE = choose_setting(RESULTS, FACETS, LAMBDA_R, LAMBDA_W)
show([snap_text(CHOICE)])"""

SETTING_PLOTS = """show(member_items(CHOICE.result, MIR_KIND) + setting_items(CHOICE.result))"""

TUNING = """N_PLOT_NEURONS = 6
PLOT_LAYER = 1  # hidden layer, counted from 1
NEURON_ORDER = "mir_descending"  # "random", "mir_ascending" or "mir_descending"
NEURON_SEED = 0  # only for "random"

show(
    tuning_items(
        ROOT, CHOICE, PLOT_LAYER - 1, N_PLOT_NEURONS, NEURON_ORDER, NEURON_SEED, MIR_KIND
    )
)"""

MATRIX = """# Facet of the global figures: a dict like FACETS naming every facet axis; by default
# the facet of the chosen setting.
GLOBAL_FACET = facet_of(CHOICE)

show(matrix_items(RESULTS, GLOBAL_FACET, MIR_KIND))"""

RATIO = """show(ratio_items(RESULTS, GLOBAL_FACET, MIR_KIND))"""


def build_notebook() -> NotebookNode:
    """The notebook without outputs."""
    nb = new_notebook(
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        }
    )
    cells = [
        new_markdown_cell(INTRO),
        new_code_cell(PARAMETERS, metadata={"tags": ["parameters"]}),
        new_code_cell(MEMBER),
        new_code_cell(SETUP),
        new_markdown_cell(MIR_EXPLANATION),
        new_markdown_cell("## Choose a setting"),
        new_code_cell(SELECTOR),
        new_markdown_cell(
            "## The chosen setting (one member of an ensemble): "
            "loss, example outputs, MIR over training"
        ),
        new_code_cell(SETTING_PLOTS),
        new_markdown_cell("## Tuning of the neurons of one layer (of the same member)"),
        new_code_cell(TUNING),
        new_markdown_cell(
            "## MIR over the (lambda_r, lambda_w) axes, one matrix per layer "
            "(ensemble mean and standard error)"
        ),
        new_code_cell(MATRIX),
        new_markdown_cell(
            "## MIR against lambda_r / lambda_w, one dot per network (per member for an ensemble)"
        ),
        new_code_cell(RATIO),
    ]
    # Fixed ids, so rebuilding the notebook does not churn the diff.
    for i, cell in enumerate(cells, start=1):
        cell.id = f"cell-{i:03d}"
    nb.cells = cells
    return format_code_cells(nb)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", nargs="?", type=Path, help=f"experiment ROOT (default ${ROOT_ENV})")
    parser.add_argument(
        "--out", type=Path, help="default: the source notebook, or tmp/ if executed"
    )
    parser.add_argument("--no-execute", action="store_true", help="write the source only")
    args = parser.parse_args(argv)
    nb = build_notebook()
    if not args.no_execute:
        root = args.root or os.environ.get(ROOT_ENV)
        if not root:
            parser.error(f"give an experiment ROOT or set ${ROOT_ENV}")
        nb = execute_notebook(nb, Path(root))
    out = args.out or (SOURCE_OUT if args.no_execute else EXECUTED_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"wrote {write_notebook(nb, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
