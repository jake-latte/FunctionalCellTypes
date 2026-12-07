"""Build and execute `toy.ipynb`, the notebook of a toy experiment (the `toy` preset: toy.tex's
one-hidden-layer model, three latent spectra x three activation settings, an ensemble of SGLD
chains per setting; or the `toy_adam` preset, the same objective minimised by Adam).

Pick a setting by FACETS (spectrum "iso" / "two-lambda" / "two-d", phi "id" / "relu" / "tanh") and
an ensemble MEMBER, and see: an overview of every setting; the loss curves; the MIR over the chain
samples (where there are two sectors); the tuning of example neurons and the ensemble's
tuning, free of the neurons' order; the data covariance; the first layer and the member-averaged Gram; the sector
weights against toy.tex; the mixing; the rates and biases; the seeds' arrangements; the drift
along the chain; the effective temperature; and the end-to-end map. A partial setting (a run cut
by the walltime, or still running) is read from its latest checkpoint and every title says so. All logic is in
`fct.toy_view`, `fct.toy_stats` and `fct.toy_report`; each cell only calls it. Run

    python notebooks/build_toy.py [ROOT] [--facets '{"spectrum": "two-d", "phi": "relu"}']
    python notebooks/build_toy.py --no-execute  # source only, to notebooks/

ROOT is the experiment directory (the one holding exp.json); without it, `$FCT_EXP_ROOT`, else
toy-exp/ in the project root (`fct.toy_view.default_root`), as in the notebook. Only the
source notebook is committed; an executed one records the ROOT path and its figures are large, so
it goes to the git-ignored tmp/ unless --out says otherwise.
"""

import argparse
import copy
import json
from pathlib import Path

from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from fct.report import ROOT_ENV
from fct.toy_view import default_root
from notebooks.build_modularity import execute_notebook, write_notebook
from notebooks.formatting import format_code_cells, format_source

SOURCE_OUT = Path(__file__).with_name("toy.ipynb")
EXECUTED_OUT = Path(__file__).parents[1] / "tmp" / "toy.ipynb"
DEFAULT_FACETS = {"spectrum": "two-lambda", "phi": "id"}
FACETS_LINE = "FACETS = "

INTRO = """# The toy model (latex/article/appendix/toy.tex) in the pipeline: one setting of a toy experiment

A one-hidden-layer net with biases, h = W z + b, f = V phi(h) / N + c / sqrt(N), trained with
online learning to output y = M z, under a rate penalty, a negativity penalty (id, tanh) and
priors: by SGLD, which samples the law exp(-beta L) (the `toy` preset), or by Adam, which finds
the minimum of the same L (`toy_adam`). An Adam run has no chain samples and no temperature, so
the MIR, the chain and the effective temperature sections say so instead. The latents are uniform in a ball per symmetry sector (dimension d_a, radius a_a) and
rotated by a seeded S, so the sectors are not coordinate blocks. toy.tex predicts:

- the Gram Q~ = (W S)^T (W S) is block diagonal in the sector basis (off-block mass 0) and
  isotropic within each block, with sector weights q_a = 1 / sqrt(lambda_a + a_a^2);
- each neuron loads one sector (mixing 0), with non-negative rates and bias b_i = sum_a a_a |u~_a,i|;
- within a degenerate sector the solution is unique only up to a rotation, so seeds may break the
  symmetry differently.

Set ROOT in the first code cell, the setting in FACETS and the ensemble member in MEMBER, then run
all. Every number in the text is computed from the run. These are first looks, not a results
note."""

PARAMETERS = (
    "ROOT = None  # the toy experiment ROOT (holds exp.json); None: $FCT_EXP_ROOT, else toy-exp/"
)

FACETS = f"""# The setting: {{"spectrum": "iso" | "two-lambda" | "two-d", "phi": "id" | "relu" | "tanh"}}.
# A key may also be a whole axis ("net.phi+train.neg_lambda": ["tanh", 1e5]) or one field of
# a linked axis ("train.neg_lambda": 1e5, which snaps to the nearest value); a name must
# match exactly; an axis left out takes its first value.
{FACETS_LINE}{DEFAULT_FACETS!r}"""

MEMBER = """MEMBER = 0  # the ensemble member of the per-member figures (0 .. B - 1)"""

SETUP = """import matplotlib as mpl

from fct.report import show
from fct.toy_report import (
    chain_items,
    check_member,
    covariance_items,
    loss_items,
    mir_items,
    mixing_items,
    output_items,
    overview_items,
    rate_items,
    sector_weight_items,
    seed_items,
    temperature_items,
    tuning_average_items,
    tuning_items,
    weight_items,
)
from fct.toy_view import (
    choice_text,
    choose_toy_setting,
    load_overview,
    load_text,
    load_toy_exp,
    load_toy_setting,
)

mpl.rcParams["figure.dpi"] = 100
ROOT, EXP, SETTINGS = load_toy_exp(ROOT)
CHOICE = choose_toy_setting(SETTINGS, FACETS)
show([choice_text(CHOICE)])"""

OVERVIEW = """show(overview_items(load_overview(ROOT)))"""

LOAD = """DATA = load_toy_setting(ROOT, EXP, CHOICE.setting)
check_member(DATA, MEMBER)
show([load_text(DATA)])"""

# (heading and explanation, code) of each section after the load, in order.
SECTIONS = [
    (
        "## Loss curves\n\nEvery logged part of the loss, each member and the member mean.",
        "show(loss_items(DATA))",
    ),
    (
        (
            "## MIR over the chain samples\n\nThe modularity index of the hidden layer for the sector "
            "groups, computed after the run from the posterior samples (the run had no monitor)."
        ),
        "show(mir_items(DATA))",
    ),
    (
        "## Tuning of example neurons (one member)",
        (
            "N_PER_SECTOR = 2  # the most loaded neurons shown per sector\n\n"
            "show(tuning_items(DATA, MEMBER, N_PER_SECTOR))"
        ),
    ),
    (
        (
            "## Tuning of the ensemble\n\nWhat can be averaged across members when their neurons are "
            "not aligned."
        ),
        "show(tuning_average_items(DATA))",
    ),
    ("## The data covariance", "show(covariance_items(DATA))"),
    (
        "## The first layer: one member, every member, and the Gram over members",
        "show(weight_items(DATA, MEMBER))",
    ),
    (
        "## Sector weights against toy.tex, off-block mass and block anisotropy",
        "show(sector_weight_items(DATA))",
    ),
    ("## Cross-sector mixing per neuron", "show(mixing_items(DATA))"),
    ("## Rates: positivity and the hidden bias", "show(rate_items(DATA))"),
    ("## Seeds: shared orientation and arrangements", "show(seed_items(DATA))"),
    (
        (
            "## Along the chain: does the run plateau?\n\nThe chain samples are the check of whether "
            "the slow measures (the mixing above all) stopped drifting."
        ),
        "show(chain_items(DATA))",
    ),
    ("## Effective temperature", "show(temperature_items(DATA))"),
    ("## The output against M", "show(output_items(DATA))"),
]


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
        new_code_cell(FACETS),
        new_code_cell(MEMBER),
        new_code_cell(SETUP),
        new_markdown_cell("## Every setting"),
        new_code_cell(OVERVIEW),
        new_markdown_cell("## The chosen setting"),
        new_code_cell(LOAD),
    ]
    for heading, code in SECTIONS:
        cells += [new_markdown_cell(heading), new_code_cell(code)]
    # Fixed ids, so rebuilding the notebook does not churn the diff.
    for i, cell in enumerate(cells, start=1):
        cell.id = f"cell-{i:03d}"
    nb.cells = cells
    return format_code_cells(nb)


def with_facets(nb: NotebookNode, facets: dict) -> NotebookNode:
    """A deep copy of `nb` whose FACETS cell selects `facets`; `nb` is left unchanged."""
    out = copy.deepcopy(nb)
    (cell,) = [c for c in out.cells if c.cell_type == "code" and FACETS_LINE in c.source]
    lines = [
        f"{FACETS_LINE}{facets!r}" if line.startswith(FACETS_LINE) else line
        for line in cell.source.splitlines()
    ]
    cell.source = format_source("\n".join(lines))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        help=f"experiment ROOT (default ${ROOT_ENV}, else toy-exp/ in the project root)",
    )
    parser.add_argument("--facets", type=json.loads, help="FACETS as JSON (default: the cell's)")
    parser.add_argument(
        "--out", type=Path, help="default: the source notebook, or tmp/ if executed"
    )
    parser.add_argument("--no-execute", action="store_true", help="write the source only")
    args = parser.parse_args(argv)
    nb = build_notebook()
    if args.facets is not None:
        if args.no_execute:
            parser.error("--facets selects a setting to execute; the source keeps the default")
        nb = with_facets(nb, args.facets)
    if not args.no_execute:
        nb = execute_notebook(nb, args.root or default_root())
    out = args.out or (SOURCE_OUT if args.no_execute else EXECUTED_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"wrote {write_notebook(nb, out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
