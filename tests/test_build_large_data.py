"""The large_data notebook: its source (every code cell a few library calls, every figure
introduced by text, the committed .ipynb the builder's output) and end-to-end headless executions
on tiny `large_data` runs: three widths (every figure, the slopes), two widths of three samples
(everything undefined or short, the slopes skipped), a partly trained experiment and one with
nothing trained."""

import ast
import re
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient.exceptions import CellExecutionError

from fct import large_data_view as lv
from notebooks.build_large_data import build_notebook
from notebooks.build_spatial import execute_notebook
from tests.test_build_spatial import _code, _n_figures_in, _text_outputs

PARAMETERS = {"N_PERMUTATIONS": 49, "N_OUTPUT_DIMS": 2}
# per trained setting: spectra, loss, sample errors, predictions, autocorrelation, ESS, QQ,
# cross-chain correlation, initialisation forgetting; and once the Phi scaling
FIGURES_PER_SETTING, PHI_FIGURES = 9, 1
ROOT_ENV_NAME = "ROOT"


def _markdown(nb) -> str:
    return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")


# ---------------------------------------------------------------- the source notebook


def test_source_notebook_validates_has_no_outputs_and_no_path():
    nb = build_notebook()
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.outputs and c.execution_count is None for c in code)
    assert "/ceph" not in _code(nb) and "/nfs" not in _code(nb)
    (parameters,) = [c for c in nb.cells if "parameters" in c.metadata.get("tags", [])]
    for name in ("ROOT", "DEVICE", "PRED_SAMPLE", "N_OUTPUT_DIMS", "SEED", "N_PERMUTATIONS"):
        assert f"\n{name} = " in "\n" + parameters.source, name


def test_the_committed_notebook_is_what_the_builder_produces():
    path = Path(__file__).parents[1] / "notebooks" / "large_data.ipynb"
    committed = nbformat.read(path, 4)
    assert [(c.cell_type, c.source) for c in committed.cells] == [
        (c.cell_type, c.source) for c in build_notebook().cells
    ]
    assert all(not c.get("outputs") for c in committed.cells if c.cell_type == "code")


ALLOWED_ROOTS = {"lv", "lp", "plt", "mpl"}  # library, plotting layer, pyplot, rcParams
ALLOWED_NAMES = {"display", "Markdown", "len", "exp_root_from_env"}


def _call_root(func: ast.expr) -> str | None:
    """The leftmost name of a call's target: `lp` for lp.plot_qq, `fig` for fig.suptitle."""
    while isinstance(func, ast.Attribute):
        func = func.value
    return func.id if isinstance(func, ast.Name) else None


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def _violations(source: str) -> list[str]:
    """What in a cell is more than library calls: any call that is not to the view (`lv`), the
    plotting layer (`lp`), pyplot or IPython's display (so no `.mean()`, `sum` or numpy), and any
    arithmetic other than joining text. Comprehensions and loops are allowed."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            root = _call_root(func)
            ok = root in ALLOWED_ROOTS or (isinstance(func, ast.Name) and func.id in ALLOWED_NAMES)
            if not ok:
                found.append(f"call {ast.unparse(func)}")
        elif isinstance(node, ast.BinOp) and not (
            isinstance(node.op, ast.Add) and (_is_text(node.left) or _is_text(node.right))
        ):
            found.append(f"arithmetic {ast.unparse(node)}")
    return found


def test_a_statistic_in_a_cell_is_caught_by_the_call_check():
    for statistic in ("x = obs.mean()", "x = sum(a) / len(a)", "x = np.mean(a)", "x = a * 2"):
        assert _violations(statistic), statistic
    assert not _violations("fig = lp.plot_qq(lv.energy_pvalues(o))\nplt.show()")
    assert not _violations('display(Markdown(f"**{t}**\\n\\n" + lp.mixing_table(rows)))')
    assert not _violations("ids = [s.index for s in DONE]\nn = len(DONE)")


def test_every_code_cell_is_a_few_library_calls():
    """No function or class is defined in a cell, nothing is imported but the library, the
    plotting layer and IPython, and no cell touches numpy or torch: the statistics are the
    library's."""
    for cell in build_notebook().cells:
        if cell.cell_type != "code" or "parameters" in cell.metadata.get("tags", []):
            continue
        tree = ast.parse(cell.source)
        kinds = {type(n) for n in ast.walk(tree)}
        assert ast.FunctionDef not in kinds and ast.ClassDef not in kinds, cell.source
        assert not _violations(cell.source), (_violations(cell.source), cell.source)
        # Statements, not lines: the formatter wraps a long call over several lines.
        body = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.stmt) and not isinstance(n, ast.Import | ast.ImportFrom)
        ]
        assert len(body) <= 9, cell.source
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module]
            else:
                continue
            assert all(m.split(".")[0] in {"matplotlib", "IPython", "fct"} for m in modules), (
                cell.source
            )


def test_every_cell_that_loads_or_computes_calls_the_view():
    for cell in build_notebook().cells:
        if cell.cell_type == "code" and "(EXP_ROOT" in cell.source:
            assert "lv." in cell.source, cell.source


def test_every_figure_is_introduced_by_text_with_an_equation_or_a_definition():
    nb = build_notebook()
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and "plt.show()" in cell.source:
            previous = nb.cells[i - 1]
            assert previous.cell_type == "markdown", cell.source
    text = _markdown(nb)
    for needle in (
        r"\tau_{\mathrm{int}}",  # autocorrelation and ESS
        r"\hat R",  # R-hat
        r"E = \frac{2}{nm}",  # the energy distance
        r"r_{bc}",  # cross-chain correlation
        r"r_s = \mathrm{corr}_b",  # initialisation forgetting
    ):
        assert needle in text, needle


def test_the_text_says_what_the_small_widths_can_and_cannot_support():
    text = " ".join(_markdown(build_notebook()).split())
    assert "about 6 relaxation times" in text
    assert "short-chain warnings" in text
    assert "energy test is **undefined**" in text
    assert "rests on the cross-chain correlation and the initialisation check" in text
    assert "not a cross-chain measure free of them" in text  # R-hat uses half-chains
    assert "no closed form is available" in text  # no theory is claimed for the posterior Phi
    assert "-1/2" in text and "+1/2" in text


# ---------------------------------------------------------------- execution


def _execute(root: Path, **parameters):
    return execute_notebook(
        build_notebook(), root, {**PARAMETERS, **parameters}, root_name=ROOT_ENV_NAME
    )


@pytest.fixture(scope="module")
def three(large_data_three_widths_root, tmp_path_factory):
    copy = tmp_path_factory.mktemp("nb_three") / "ld"
    shutil.copytree(large_data_three_widths_root, copy)
    return _execute(copy)


def test_executes_on_three_trained_widths_and_draws_every_figure(three):
    text = _text_outputs(three)
    assert "ERROR" not in text
    assert _n_figures_in(three) == 3 * FIGURES_PER_SETTING + PHI_FIGURES
    assert "| 0 | 8 | 16 | 8 | 2 | 2 |" in text and "| 2 | 16 | 32 | 16 | 2 | 2 |" in text
    assert "Student t quantile 12.71 (1 degrees of freedom)" in text
    assert text.count("R-hat is below 1.01 for") == 3


def test_the_executed_notebook_shows_the_slopes_of_every_positive_statistic(three):
    text = _text_outputs(three)
    for name in ("diag_mean", "diag_std", "offdiag_std", "fro_over_P", "lambda_max_over_P"):
        assert re.search(rf"\| {name} \| [+-]\d", text), name


def test_two_widths_of_three_samples_show_what_is_undefined_and_skip_the_slopes(
    large_data_tiny_root, tmp_path
):
    root = tmp_path / "ld"
    shutil.copytree(large_data_tiny_root, root)
    nb = _execute(root)
    text = _text_outputs(nb)
    assert "ERROR" not in text
    assert _n_figures_in(nb) == 2 * FIGURES_PER_SETTING  # no Phi figure
    assert "Only 2 setting(s) are done" in text
    assert "undefined" in text and "S >= 4" in text  # R-hat names why
    assert "0 of 0 observables with a defined R-hat (10 undefined)" in text


def test_an_untrained_setting_is_listed_and_skipped(large_data_three_widths_root, tmp_path):
    root = tmp_path / "ld"
    shutil.copytree(large_data_three_widths_root, root)
    (lv.large_data_settings(root)[2].directory / "train" / "final.pt").unlink()
    nb = _execute(root)
    text = _text_outputs(nb)
    assert "ERROR" not in text
    assert _n_figures_in(nb) == 2 * FIGURES_PER_SETTING
    assert "| 2 | 16 | 32 | 16 | 2 | 2 |" in text and "missing" in text
    assert "Only 2 setting(s) are done" in text


def test_an_experiment_with_nothing_trained_stops_with_the_statuses(tmp_path):
    from fct.exp import preset, save_exp

    root = tmp_path / "ld"
    save_exp(preset("large_data_tiny"), root)
    with pytest.raises(CellExecutionError, match="no setting is done"):
        _execute(root)


def test_the_text_matches_what_the_code_computes():
    text = " ".join(_markdown(build_notebook()).split())
    # tau_int uses Stan's single-chain rho, shifted by 1 / (S - 1)
    assert r"\rho_t = \frac{\gamma_t}{\gamma_0} - \frac{1}{S - 1}" in text
    # the normal scores rank the split draws
    assert r"n = 2B\lfloor S/2 \rfloor" in text
    # the loss carries the factor N / 2
    assert r"L = \frac{N}{2} \mathrm{MSE}" in text
    assert r"E\,\Phi^{\mu\nu} = x^\mu \cdot x^\nu / (D \lambda_w)" in text
    # the QQ plot says it has no band, and why
    assert "no confidence band" in text


def test_the_text_does_not_assert_whether_the_samples_learn_and_names_both_baselines():
    text = " ".join(_markdown(build_notebook()).split())
    assert "zero-mean teacher" not in text and "solve the task" not in text
    assert "if the samples have learned the task their error lies well below both baselines" in text
    assert "the teacher is not zero-mean" in text
    assert "Dashed" in text and "Dotted" in text


def test_the_text_says_where_the_short_chain_warnings_stop():
    text = " ".join(_markdown(build_notebook()).split())
    assert "warns whenever $\\tau > 2.5$ samples" in text
    assert "a run that shows them at $N = 256$ is consistent with this" in text
