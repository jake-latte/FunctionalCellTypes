"""Build and execute `linear_variants.ipynb`: the six analyses of the linear-teacher variants for
each task of one regime (`linear_variants_finite` or `linear_variants_extensive` preset).

Give an experiment ROOT (made with `python -m fct exp init ROOT --preset linear_variants_finite`
or `..._extensive`). Every cell that loads or computes calls `fct.linear_variants_view`, and
every figure and table is drawn by `fct.linear_variants_plots` (or `fct.large_data_plots` for the
panels the two notebooks share). For each task, (i) to (iii), the notebook shows: 1. whether the
task is solved, 2. the tuning of the hidden units to the latents, 3. the kernels Φ, XXᵀ, YYᵀ with
their spectra and eigenvectors, 4. the commutator [XXᵀ, YYᵀ], 5. the general mean field against
the samples, 6. the ansatz-restricted mean field against the general one. Run

    python notebooks/build_linear_variants.py ROOT --out notebooks/linear_variants_finite.ipynb
    python notebooks/build_linear_variants.py --no-execute      # source only: notebooks/linear_variants.ipynb

The first run over a ROOT reduces every sample once and caches the result in
SETTING/analysis/linear_variants.pt (`fct.linear_variants_view.setting_reduction`); nothing else
is written there. `$FCT_EXP_ROOT` works in the notebook too.
"""

from pathlib import Path

from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from fct.linear_variants_view import TASKS
from notebooks import build_spatial as sp
from notebooks.formatting import format_code_cells

SOURCE_OUT = Path(__file__).with_name("linear_variants.ipynb")
EXECUTED_OUT = Path(__file__).parents[1] / "tmp" / "linear_variants.ipynb"

INTRO = r"""# Linear-teacher variants: is the task solved, how are the units tuned, and does the mean field hold?

`ROOT` is one regime of the linear-variants program: **finite** (`linear_variants_finite`: P = 256
examples, D = 16, N from 128 to 1024) or **extensive** (`linear_variants_extensive`: P = 2N,
D = N, so γ = D/N = 1). Every setting is a linear network (one hidden layer, φ = id, readout
gain $c = \sqrt{D}$) trained by SGLD at β = 15 as an ensemble of B independent chains, each
writing posterior samples. The teacher is linear, $x = W_X z$, $y = W_Y z$, with K = 3 latents
centred exactly on the training set:

- **(i)** orthonormal $W_X$, $W_Y$ (scaled by $\sqrt{D/K}$), isotropic latents on [-1, 1];
- **(ii)** Gaussian $W_X$, $W_Y$ with entries N(0, 1/K), the same latents;
- **(iii)** orthonormal maps, anisotropic latents (half-widths 1, 0.7, 0.4).

For each task the notebook has six sections.

**1. Is the task solved?** Every sample's train and held-out mse against the teacher's
noise-free targets, and that of the **posterior mean** (each chain's samples averaged, the chain
means averaged; the leftover between-chain variance is subtracted and the SE is the
leave-one-chain-out jackknife, sampler noise only). The task counts as **solved** when the
posterior mean's held-out mse is below that of predicting each output's training mean. The
latents are centred, so the training mean of y is exactly 0 and that baseline is the error of
predicting 0, the prior's mean output. The loss curves and example outputs follow.

**2. Tuning of the hidden units to the latents.** A linear unit's rate on teacher inputs is
exactly $z \cdot r_i$: its **latent direction** $r_i \in \mathbb{R}^K$ is its whole tuning. Its
**axis alignment** $\max_k |r_{ik}| / |r_i|$ is 1 for a unit tuned to one latent and
$1/\sqrt{K}$ for one tuned equally to all. The plug-in **MI** of each unit with each latent
(nats, 10 rank bins, on the held-out points) gives the MIR (raw, shuffle-corrected, chance), and
the **rate overlap** and **MI overlap** matrices ($C_{ij} = \frac1n \sum_f \bar r_{if} \bar
r_{jf}$ over tuning-curve bins, and $\frac1K\sum_k I_{ik} I_{jk}$), with their **block contrast**:
the mean |C| of pairs preferring the same latent over that of pairs preferring different ones.
Every number is shown at the last sample and at each chain's **initial state**, a draw from the
prior. The prior, not the shuffled labels, is the reference: random linear mixtures of three
latents already score a corrected MIR of about 0.6, because a unit's MI is dominated by its
largest component (`tests/test_linear_variants_view.py`). The shuffle chance level is near 0.

**3. The kernels.** $XX^T$, $YY^T$, the posterior-mean $\Phi = \frac1N \phi\phi^T$ of the
samples and the general mean-field Φ (solved on all P training points; the panels draw
`N_KERNEL_POINTS` of them); their spectra; and
the **latent loadings** of their top eigenvectors, the cosines of $u_j$ with each normalised
latent column $z_k$. All of them are rank K on a linear teacher. For centred isotropic latents
the top K eigenvalues are nearly degenerate. Inside such a span the eigenvectors are an
arbitrary rotation, different for each chain. So the eigenvectors are compared per labelled
mode *and* pooled over the spans of eigenvalues closer than `RTOL` (relative gap). The pooled
alignment $\|U_a^T U_b\|_F^2 / |g|$ is 1 for the same span whatever the basis inside it.
Where every gap is below `RTOL` all K modes form one span, the whole of range Z, and the pooled
alignment is 1 by construction: it says nothing there.

**4. The commutator** $C = [XX^T, YY^T]$. Its eigenvalues are $\pm i\omega$; the singular values
of X and Y and the magnitudes ω are drawn, with $\|C\|_F / (\|XX^T\|_F \|YY^T\|_F)$. With an
exactly orthonormal teacher $XX^T \propto ZZ^T \propto YY^T$, so C vanishes in (i) and (iii) to
the rounding of the data's dtype (float32 here, about 1e-8). Only (ii) has a nonzero commutator.

**5. The general mean field against the samples.** The exact saddle point of the linear
network's action (`fct.meanfield.config_linear_problem`, all P training points, readout gain and
determinant term) against the samples' posterior-mean Φ, all on the training points:
$\|\bar\Phi - \Phi_{mf}\| / \|\Phi_{mf}\|$ raw, the **noise** of the chain mean
($\sqrt{\mathrm{tr\,Cov}\,\bar\Phi}/\|\Phi_{mf}\|$), the **debiased** distance d (the raw squared
distance minus that variance). Its test is on the squared scale, z = d² / SE(d²) (jackknife over
chains), and its interval is the square root of d² ± 2 SE(d²), clamped at 0: a ± on d itself (the
delta method) would double z and is undefined at d = 0. Under the null, with B = 8 chains, z
exceeds 2 less often than a normal variable would (`fct.linear_variants_view.NULL_TAIL_Z2`).
Then the debiased distance on the scale of what the data moved
($\|\Phi_{mf} - \Phi_{prior}\|$, the saddle point without data), tr Φ / P against the mean
field's (z in SE over chains), the pooled trace $\mathrm{tr}(P_g\Phi)/P$ of each span g of
$\Phi_{mf}$, and the distance of the posterior-mean outputs from the kernel predictor
$\Phi_{mf}(\alpha I + \Phi_{mf})^{-1} Y$. Every solve must converge; one that does not stops the
notebook with the solver's error. Its sweeps are in the table.

**6. The ansatz-restricted mean field against the general one.** The saddle point with every
kernel diagonal in a fixed basis (`fct.ansatz_meanfield`): the eigenbasis of $XX^T$ (the PI's
choice) or of $YY^T$. Where C = 0 the two must equal the general solve to rounding; in (ii) they
differ.

Set `ROOT` below, or `$FCT_EXP_ROOT`."""

PARAMETERS = """ROOT = None  # the experiment ROOT (holds exp.json); None reads $FCT_EXP_ROOT
DEVICE = "cpu"  # where the samples are reduced (float64 either way)
RTOL = 0.1  # eigenvalues closer than this (relative gap) form one span, compared pooled
N_BINS = 10  # rank bins of the MI and the tuning curves
N_SHUFFLES = 5  # label shuffles of the MI bias correction and chance level
N_HELD_OUT = 2048  # held-out points of the errors and the tuning
N_KERNEL_POINTS = 96  # training points drawn in the kernel panels
N_SCATTER = 256  # points per panel of the predicted-against-true scatter
N_OUTPUT_DIMS = 3  # output dimensions of that scatter
N_EXAMPLE_UNITS = 5  # units whose tuning curves are drawn
SEED = 0  # the random choices of points and units to draw"""

IMPORTS = """import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from fct import large_data_plots as lp
from fct import linear_variants_plots as vp
from fct import linear_variants_view as vv
from fct.report import exp_root_from_env

mpl.rcParams.update({"figure.dpi": 72, "font.size": 10})
EXP_ROOT = ROOT or exp_root_from_env()


def row_of_axes(n, width=4.2, height=3.2):
    return plt.subplots(1, n, figsize=(width * n, height), layout="constrained", squeeze=False)[1][0]"""

SETTINGS_TEXT = """## The settings

Every setting of the experiment with its task, teacher, latent half-widths, sizes, γ = D/N, the
number of chains B and of samples per chain, and the state of its training. A setting that is
not done is skipped below."""

SETTINGS = """SETTINGS = vv.variant_settings(EXP_ROOT)
REGIME = SETTINGS[0].regime
# the axis alignment of directions isotropic in latent space, the reference of section 2
ISOTROPIC = vv.isotropic_alignment(SETTINGS[0].cfg.data.n_latents, seed=SEED)
display(Markdown(f"**Regime: {REGIME}.**\\n\\n" + vp.settings_table(SETTINGS)))"""

ANALYSE_TEXT = """## The analyses

Every done setting is analysed once here: its samples are reduced (cached in its `analysis/`
directory), its errors, tuning and mean field computed. The table gives each mean-field solve's
sweeps and the size of the kernels outside the data frame (zero up to rounding)."""

ANALYSE = """BY_TASK = vv.done_by_task(EXP_ROOT)
ANALYSES = {
    task: [vv.analyse(s, RTOL, N_BINS, N_SHUFFLES, N_HELD_OUT, DEVICE) for s in settings]
    for task, settings in BY_TASK.items()
}
rows = [
    f"| {a.setting.task} | {a.setting.N} | {a.meanfield.gamma:.3g} | {a.meanfield.alpha:.3g} | "
    f"{a.meanfield.general_sweeps} | {a.meanfield.ansatz_sweeps['xx']} / {a.meanfield.ansatz_sweeps['yy']} | "
    f"{max(a.meanfield.outside.values()):.1e} | {a.reduction.frame.residual:.1e} |"
    for analyses in ANALYSES.values() for a in analyses
]
display(Markdown(
    "| task | N | γ | α | general sweeps | ansatz sweeps xx / yy | kernels outside the frame | X outside the frame |\\n"
    "|---|---|---|---|---|---|---|---|\\n" + "\\n".join(rows)
))"""

SUMMARY_TEXT = """## Summary of every setting

The headline numbers of every task and width (`fct.linear_variants_view.summary_row`). The same
rows, at full precision, are the cell's JSON output, which `scripts/linear_variants_summary.py`
turns into the results CSV."""

SUMMARY = """def fmt(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)

summary = [vv.summary_row(a) for analyses in ANALYSES.values() for a in analyses]
keys = list(summary[0])
display(Markdown(
    "| " + " | ".join(keys) + " |\\n|" + "---|" * len(keys) + "\\n"
    + "\\n".join("| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in summary)
))
display({vv.SUMMARY_MIME: vv.summary_json(summary)}, raw=True)"""


def task_cells(task: str) -> list[NotebookNode]:
    """The six sections of one task, each a markdown heading and the code that draws it. The
    widest done setting (`SHOW`) carries the panels drawn for one setting only."""
    name = {"(i)": "orthonormal maps, isotropic latents", "(ii)": "Gaussian maps, isotropic latents",
            "(iii)": "orthonormal maps, anisotropic latents"}[task]  # fmt: skip
    setup = f"""TASK = {task!r}
A = ANALYSES.get(TASK, [])
if not A:
    display(Markdown(f"No setting of task {{TASK}} is done."))
else:
    SHOW = A[-1]
    SHOW_DATA = vv.setting_data(SHOW.setting, N_HELD_OUT)
    display(Markdown(f"Widths: {{[a.setting.N for a in A]}}; single-setting panels at N = {{SHOW.setting.N}}."))"""
    s1 = """if A:
    display(Markdown(vp.error_table(A)))
    for a, ax in zip(A, row_of_axes(len(A), 4.6, 3.6)):
        vp.plot_sample_errors(a, ax)
    plt.show()
    for a, ax in zip(A, row_of_axes(len(A), 3.6, 2.8)):
        lp.plot_loss_curves(vv.loss_curves(a.setting), ax)
        ax.set_title(f"N = {a.setting.N}", fontsize=9)
    plt.show()
    dims = lp.spread_dims(SHOW_DATA.test.y.shape[1], N_OUTPUT_DIMS)
    for pred, what in ((vv.example_predictions(SHOW.reduction, SHOW_DATA), "one sample per chain"),
                       (vv.posterior_mean_predictions(SHOW.reduction, SHOW_DATA), "posterior mean of each chain")):
        fig = lp.plot_predictions(vp.subsample(pred, N_SCATTER, SEED), dims)
        lp.title_figure(fig, f"{vp.setting_title(SHOW.setting)}: {what}")
        plt.show()"""
    s2 = """if A:
    display(Markdown(vp.tuning_table(A, ISOTROPIC)))
    for a, ax in zip(A, row_of_axes(len(A), 3.4, 2.8)):
        vp.plot_alignment(a, ax)
    plt.show()
    rates = vv.rates_on(SHOW.reduction.frame, SHOW.reduction.F_last[0], SHOW_DATA.test.x)
    Z = vv.latents(SHOW_DATA.test)
    units = np.random.default_rng(SEED).choice(rates.shape[1], N_EXAMPLE_UNITS, replace=False)
    fig = vp.plot_tuning_examples(rates, Z, units, N_BINS)
    lp.title_figure(fig, f"{vp.setting_title(SHOW.setting)}: tuning curves, chain 0, last sample")
    plt.show()
    axes = row_of_axes(4, 3.4, 3.2)
    vp.plot_mi_profile(SHOW.tuning[0], axes[0]); axes[0].set_title("MI, samples (chain 0)", fontsize=9)
    vp.plot_mi_profile(SHOW.tuning_prior[0], axes[1]); axes[1].set_title("MI, prior (chain 0)", fontsize=9)
    vp.plot_overlaps(*vv.overlaps(rates, Z, N_BINS), axes[2:])
    lp.title_figure(axes[0].figure, f"{vp.setting_title(SHOW.setting)}: MI and overlaps, chain 0, last sample")
    plt.show()"""
    s3 = """if A:
    red, mf = SHOW.reduction, SHOW.meanfield
    kernels = vv.setting_kernels(red, SHOW_DATA, vv.lift(red.frame, mf.general))
    fig = vp.plot_kernels(kernels, vp.point_order(vv.latents(SHOW_DATA.train), N_KERNEL_POINTS, SEED))
    lp.title_figure(fig, f"{vp.setting_title(SHOW.setting)}: kernels on {N_KERNEL_POINTS} training points, sorted by z0")
    plt.show()
    spectra = vp.kernel_spectra(kernels, 6)
    vp.plot_kernel_spectra(spectra)
    plt.show()
    display(Markdown(
        "| kernel | top eigenvalues |\\n|---|---|\\n"
        + "\\n".join(f"| {k} | {', '.join(f'{v:.4g}' for v in w)} |" for k, w in spectra.items())
    ))
    Ztrain = vv.latents(SHOW_DATA.train)
    loadings, gaps = {}, {}
    for name, mat in zip(vp.KERNEL_NAMES, (kernels.XX, kernels.YY, kernels.Phi, kernels.Phi_mf)):
        w, U = vv.top_eigh(mat, red.frame.rank)
        loadings[name], gaps[name] = vv.latent_loadings(U, Ztrain)[0], vv.relative_gaps(w.tolist())
    vp.plot_loadings(loadings, gaps)
    plt.show()
    display(Markdown(vp.modes_table(A)))"""
    s4 = """if A:
    display(Markdown(vp.commutator_table(A)))
    shown = A[-1:] if REGIME == "finite" else A  # the finite data do not change with N
    for a in shown:
        fig = lp.plot_data_spectra(a.spectra)
        lp.title_figure(fig, vp.setting_title(a.setting))
        plt.show()"""
    s5 = """if A:
    display(Markdown(vp.agreement_table(A)))
    vp.plot_agreement(A)
    plt.show()"""
    s6 = """if A:
    display(Markdown(vp.ansatz_table(A)))
    vp.plot_ansatz(A)
    plt.show()"""
    cells = [new_markdown_cell(f"# Task {task}: {name}"), new_code_cell(setup)]
    titles = (
        "1. Is the task solved?",
        "2. Tuning of the hidden units to the latents",
        "3. The kernels Φ, XXᵀ and YYᵀ: spectra and eigenvectors",
        "4. The commutator [XXᵀ, YYᵀ]",
        "5. The general mean field against the samples",
        "6. The ansatz-restricted mean field against the general one",
    )
    for title, code in zip(titles, (s1, s2, s3, s4, s5, s6)):
        cells += [new_markdown_cell(f"## {task} {title}"), new_code_cell(code)]
    return cells


def build_notebook() -> NotebookNode:
    """The notebook without outputs: parameters, the settings, the analyses, the six sections of
    each task, and the summary table."""
    nb = new_notebook(
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        }
    )
    cells = [
        new_markdown_cell(INTRO),
        new_code_cell(PARAMETERS, metadata={"tags": ["parameters"]}),
        new_code_cell(IMPORTS),
        new_markdown_cell(SETTINGS_TEXT),
        new_code_cell(SETTINGS),
        new_markdown_cell(ANALYSE_TEXT),
        new_code_cell(ANALYSE),
    ]
    for task in TASKS:
        cells += task_cells(task)
    cells += [new_markdown_cell(SUMMARY_TEXT), new_code_cell(SUMMARY)]
    # Fixed ids, so rebuilding the notebook does not churn the diff.
    for i, cell in enumerate(cells, start=1):
        cell.id = f"cell-{i:03d}"
    nb.cells = cells
    return format_code_cells(nb)


def main(argv: list[str] | None = None) -> int:
    return sp.build_main(
        build_notebook,
        SOURCE_OUT,
        EXECUTED_OUT,
        __doc__.split("\n\n")[0],
        "'DEVICE=\"cuda\"'",
        argv,
        root_name="ROOT",
        root_help="the experiment ROOT (the directory holding exp.json)",
    )


if __name__ == "__main__":
    raise SystemExit(main())
