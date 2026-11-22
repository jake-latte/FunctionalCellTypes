"""Build and execute `large_data.ipynb`: the figures of the large-data experiment (`large_data`
preset): a linear teacher, one hidden layer, SGLD with B independent chains per setting and the
width N as the axis at fixed nu = P / N and alpha = P / D.

Give an experiment ROOT (made with `python -m fct exp init ROOT --preset large_data`). Every cell
that loads or computes calls `fct.large_data_view`; every figure and table is drawn by
`fct.large_data_plots`. For each trained setting the notebook draws the data spectra, the loss
curves, the evidence that the samples solve the task, and the mixing measures; across the settings
it draws the Phi summaries against N. A setting that is not trained is listed and skipped. Run

    python notebooks/build_large_data.py ROOT --set 'DEVICE="cuda"'   # execute, write tmp/large_data.ipynb
    python notebooks/build_large_data.py --no-execute                  # source only: notebooks/large_data.ipynb

ROOT is the experiment directory (the one holding exp.json); `$FCT_EXP_ROOT` works in the notebook
too. Only the source notebook is committed; an executed one records the ROOT path and its figures
are large, so it goes to the git-ignored tmp/ unless --out says otherwise.
"""

from pathlib import Path

from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from notebooks import build_spatial as sp
from notebooks.build_modularity import format_code_cells

SOURCE_OUT = Path(__file__).with_name("large_data.ipynb")
EXECUTED_OUT = Path(__file__).parents[1] / "tmp" / "large_data.ipynb"

INTRO = r"""# The large-data limit of a linear teacher

`ROOT` is an experiment made with `python -m fct exp init ROOT --preset large_data`: one hidden
layer with the identity activation (a linear network, whose theory is exact) trained by SGLD at
inverse temperature $\beta$ on a linear teacher of $K = 3$ latents, with the width $N$ as the
axis. Each setting derives its own number of examples $P$ and input dimension $D$ from $N$, so the
ratios $\nu = P / N$ and $\alpha = P / D$ are the same at every width; each setting is an ensemble
of $B$ independent SGLD chains, and each chain writes a posterior sample at the epochs of the
preset's schedule.

For each trained setting the notebook draws

- **(a)** the singular values of the data $X$ and $Y$ and the spectrum of their commutator;
- **(b)** the loss curves of every chain, with the window the samples are drawn in;
- **(c)** how well the samples fit the teacher: their train and held-out error against the
  teacher's noise-free target, read against predictors that ignore the inputs, and predicted
  against true $y$;
- **(d)** the mixing of the chains: five measures, defined below, on invariant observables;

and across the settings

- **(e)** the order parameter $\Phi$ against $N$ at fixed $\nu$ and $\alpha$, with the log-log
  slopes the large-data limit predicts to be 0.

A setting whose training is not done is listed in the settings table and skipped; the notebook
stops if none is done.

**Notation.** $P$ examples $x^\mu \in \mathbb{R}^D$, targets $y^\mu = $ the teacher's noise-free
output, $N$ hidden units, $h^\mu_i = \sum_d U_{id} x^\mu_d / \sqrt{D}$, hidden activity
$\phi^\mu_i = \phi(h^\mu_i)$ (here $\phi = \mathrm{id}$), and the order parameter
$\Phi^{\mu\nu} = \frac{1}{N} \sum_i \phi^\mu_i \phi^\nu_i$, a $P \times P$ matrix.

The output is $z^\mu_d = c \sum_i V_{id} \phi^\mu_i / N$ with the readout gain $c$ of
`net.readout`: $c = \sqrt{D}$ for the preset's `sqrt_D_over_N`, which keeps both the fit and
$\Phi$ of order one in the large-data limit (`latex/notes/large_data_saddle_point.tex`, Section 6);
$\Phi$ is defined from the hidden layer alone, so its definition does not change; its
posterior value does.

**Warnings are never hidden.** An undefined measure is printed with the reason from `fct.mixing`,
and a short-chain warning marks the observable in red in the figures and is listed under the
tables. Read them: the within-chain measures warn wherever the chains are short for their own
autocorrelation, which in the preset is the small widths, and the multi-chain ESS (which works on
half-chains) warns at larger widths than the per-chain tau (see the mixing section).

Set `ROOT` below, or `$FCT_EXP_ROOT`."""

PARAMETERS = """ROOT = None  # the experiment ROOT (holds exp.json); None reads $FCT_EXP_ROOT
DEVICE = "cpu"  # where the observables and Phi are computed: "cpu" or "cuda" (float64 either way)
PRED_SAMPLE = -1  # the sample whose predictions are drawn: an index among the S samples per chain (-1: the last)
N_OUTPUT_DIMS = 4  # output dimensions of the predicted-against-true panels, evenly spaced
ACF_MAX_LAG = None  # lags drawn in the autocorrelation panels, in samples; None: half the samples
SEED = 0  # seeds the permutations of the energy test
N_PERMUTATIONS = 999  # permutations of each energy test
MAX_PAIRS = None  # chain pairs tested; None: every one of the B (B - 1) / 2"""

IMPORTS = """import matplotlib as mpl
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from fct import large_data_plots as lp
from fct import large_data_view as lv
from fct.report import exp_root_from_env

mpl.rcParams.update({"figure.dpi": 100, "font.size": 11})
EXP_ROOT = ROOT or exp_root_from_env()"""

SETTINGS_TEXT = """## The experiment's settings

Every setting with its sizes, the realised ratios $P/N$ and $P/D$ (they differ from the nominal
$\\nu$ and $\\alpha$ by rounding), the number of chains $B$, the samples per chain, the span of the
samples (first to last epoch) in relaxation times of the slowest prior mode (its e-folding time
$1/r = \\beta / (N\\, \\mathrm{lr}\\, \\lambda_w)$ epochs), and the state of its training. The window
in relaxation times is what limits the within-chain mixing measures below: about 6 at $N = 64$ in
the preset."""

SETTINGS = """SETTINGS = lv.large_data_settings(EXP_ROOT)
DONE = lv.done_settings(EXP_ROOT)  # stops here if no setting is trained
display(Markdown(lp.settings_table(SETTINGS)))"""

SPECTRA_TEXT = r"""## (a) The data spectra

The teacher is linear with $K = 3$ latents, so $X = Z W_X^T$ and $Y = Z W_Y^T$ have rank $K$: three
singular values stand out and the rest sit at round-off (zeros do not show on a log axis; their
number is in the legend). The commutator $C = [XX^T, YY^T] = XX^T YY^T - YY^T XX^T$ is real and
antisymmetric, so its eigenvalues are $\pm i\omega$; the panel shows the magnitudes $\omega$ on
the span of the two column spaces, and in the corner $\|C\|_F / (\|XX^T\|_F \|YY^T\|_F)$, which
is 0 exactly when $XX^T$ and $YY^T$ share an eigenbasis."""

SPECTRA = """for s in DONE:
    fig = lp.plot_data_spectra(lv.setting_spectra(EXP_ROOT, s.index))
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

LOSS_TEXT = r"""## (b) The loss curves

The loss of every chain over training, $L = \frac{N}{2} \mathrm{MSE} + \frac{\lambda_w}{2\beta} |W|^2$,
the data term plus the weight prior: the mean over the $B$ chains, a band from the lowest to the
highest chain, on a log axis. The grey span is the window in which the samples are drawn. Inside it
the chains should have stopped drifting; a trend there means the burn-in was too short.

**Reading the level.** With $2N^2$ weights at the prior's scale ($|W|^2 \approx 2N^2/\lambda_w$) the
penalty is about $N^2 / \beta$, 410 at $N = 64$ for $\beta = 10$, while the data term is at most
$\frac{N}{2}\,\overline{y^2}$ (the zero predictor of section (c)). A loss near $N^2/\beta$ is
therefore almost entirely prior: the level of the curve says how much weight the data term has, not
how well the chains fit."""

LOSS = """for s in DONE:
    fig = lp.plot_loss_curves(lv.loss_curves(EXP_ROOT, s.index))
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

TASK_TEXT = r"""## (c) How well do the samples fit the teacher?

The teacher has no label noise, so the training targets are the noise-free outputs. The held-out
inputs are new samples of the same teacher (the same $W_X$, $W_Y$, fresh latents). For every
sample of every chain,

$$\mathrm{MSE} = \frac{1}{P D_{\text{out}}} \sum_{\mu, k} \big( f_k(x^\mu) - y^\mu_k \big)^2$$

is drawn against the sample epoch, for the training inputs and for the held-out ones: a thin line
per chain and the mean over chains thick. The samples are draws from the posterior at inverse
temperature $\beta$, not minimisers, so the error settles at a positive level set by the prior and
$\beta$ rather than at 0; a held-out error well above the training error would mean the samples
overfit.

Two predictors that ignore the inputs give the scale to read it against. **Dashed:** predict 0 for
every output, the mean of $y^2$, which is what the prior's mean output scores (the weight prior
is symmetric). **Dotted:** predict each output's mean over the training set; the teacher is not
zero-mean (its latents are uniform on $[0, a_k]$, so $E[y_k] = W_Y[k] \cdot E[z] \neq 0$), so this
is lower, and its held-out score is the best constant the data alone could give. **What to look
for:** if the samples have learned the task their error lies well below both baselines; at the
baselines they have not. With the preset's strong shrinkage a single sample's held-out MSE sits
above the training-mean baseline by the posterior's own output noise, about
$(\gamma / \beta)\,\mathrm{Tr}\,A$ with $\gamma = D / N$ and $A$ the shrinkage of
the saddle-point note, as the theory predicts, while the posterior mean sits at the baseline: a
sample worse than a constant is not, by itself, a failure to learn."""

SAMPLE_ERRORS = """for s in DONE:
    obs = lv.sample_observables(EXP_ROOT, s.index, device=DEVICE)
    fig = lp.plot_sample_errors(obs, lv.baseline_mse(EXP_ROOT, s.index))
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

PREDICTIONS_TEXT = r"""The same, sample by sample: the prediction $f_k(x^\mu)$ of every chain (one colour per chain)
against the true $y^\mu_k$ for `N_OUTPUT_DIMS` output dimensions $k$ evenly spaced over the
outputs, at the sample `PRED_SAMPLE`. Points on the identity line are exact; predictions that
are flat against $y$ carry no information about it. The top row is the training inputs, the
bottom row the held-out ones."""

PREDICTIONS = """for s in DONE:
    pred = lv.sample_predictions(EXP_ROOT, s.index, PRED_SAMPLE, device=DEVICE)
    dims = lp.spread_dims(pred.y_test.shape[1], N_OUTPUT_DIMS)
    fig = lp.plot_predictions(pred, dims)
    lp.title_figure(fig, lp.setting_title(s) + f", sample at epoch {pred.epoch}")
    plt.show()"""

MIXING_TEXT = r"""## (d) Mixing

Raw weights are not identifiable: permuting the hidden units or flipping their signs leaves the
posterior unchanged, so chains cannot be compared weight by weight. Mixing is judged on
**invariant observables** of each sample: the train loss and MSE, the held-out MSE, $\mathrm{tr}\,\Phi / P$,
the top three eigenvalues of $\Phi$, and the projections $u_k^T \Phi u_k$ of $\Phi$ on the top three
left singular vectors $u_k$ of $X$. A vector observable is split into components `name[j]`. Below,
$\theta_{bs}$ is one scalar observable of chain $b = 1..B$ at sample $s = 1..S$.

**1. Autocorrelation and effective sample size.** With $\bar\theta_b$ the chain mean,

$$\gamma_{t} = \frac{1}{S} \sum_{s=1}^{S-t} (\theta_{bs} - \bar\theta_b)(\theta_{b,s+t} - \bar\theta_b), \qquad
\rho_t = \frac{\gamma_t}{\gamma_0} - \frac{1}{S - 1}, \qquad
\tau_{\mathrm{int}} = 1 + 2 \sum_{t \ge 1} \rho_t,$$

the sum truncated by Geyer's initial positive and initial monotone sequences as in Stan, and floored
at $\tau_{\mathrm{int}} \ge 1/\log_{10} S$. The shift $1/(S-1)$ is Stan's single-chain form (the bias of
the variance estimate); the autocorrelation panels below draw the plain $\gamma_t / \gamma_0$ and say in
their label that $\tau_{\mathrm{int}}$ is the Stan estimator. The effective sample size of a chain is
$\mathrm{ESS}_b = S / \tau_{\mathrm{int}}$ (in samples: two samples $\tau_{\mathrm{int}}$ apart count as
independent). The multi-chain ESS (Vehtari et al. 2021) splits every chain in half, replaces the draws
by their normal scores, and uses the combined autocorrelation of the $M = 2B$ half-chains of
$S' = \lfloor S/2 \rfloor$ draws, $\mathrm{ESS} = M S' / \tau$, so chains that disagree have a small
ESS. The estimators are biased for short chains: when $S / \tau_{\mathrm{int}}$ is below 20, or the
floor decided the value, $\tau_{\mathrm{int}}$ is underestimated and the ESS **overestimated**, and a
`ShortChainWarning` is raised and shown here.

**2. Rank-normalised split-$\hat R$** (Vehtari et al. 2021). The $2B$ half-chains of $S'$ draws have
within-chain variance $W = \frac{1}{M} \sum_m s_m^2$ and between-chain variance
$V_B = \frac{S'}{M - 1} \sum_m (\bar\theta_m - \bar\theta)^2$, and

$$\hat R = \sqrt{ \frac{ \frac{S'-1}{S'} W + V_B / S' }{ W } },$$

computed on the normal scores $z = \Phi^{-1}\big((r - 3/8)/(n + 1/4)\big)$ of the draws ($r$ the
rank among all $n = 2B\lfloor S/2 \rfloor$ split draws; for odd $S$ the middle sample is dropped) for the location (bulk), and on those of $|\theta - \mathrm{median}|$ for
the scale (folded); the reported $\hat R$ is the larger. The criterion is $\hat R < 1.01$ for
every observable. Splitting makes a drift within a chain count against mixing. $\hat R$ works on
half-chains of $S'$ draws, so it suffers from the same short chains as the within-chain measures: it
is not a cross-chain measure free of them.

**3. Between-chain distribution test.** For two chains the energy distance of their samples
$a_i$, $b_j$ (all observables at once, each standardised over the pooled points) is

$$E = \frac{2}{nm} \sum_{i,j} |a_i - b_j| - \frac{1}{n^2} \sum_{i,i'} |a_i - a_{i'}| - \frac{1}{m^2} \sum_{j,j'} |b_j - b_{j'}|,$$

which is zero in expectation only for equal distributions. Its permutation $p$-value is
$p = (1 + \#\{E^{\mathrm{perm}} \ge E\}) / (1 + n_{\mathrm{perm}})$ over random splits of the pooled points.
Under equal distributions the $p$-values are uniform, which the QQ plot shows. The test needs
exchangeable points and the samples of a chain are autocorrelated (unthinned, it rejects equal
distributions in nearly all pairs), so every $\lceil 2 \tau_{\mathrm{int}} \rceil$-th sample is
used, and the test is **undefined** when fewer than 6 points per chain remain. The $p$-values of
pairs that share a chain are not independent, so the QQ plot has no confidence band (the pairwise
dependence would make any simple band wrong): judge only gross departures from the diagonal.

**4. Cross-chain decorrelation.** For two chains at equal sample index,

$$r_{bc} = \frac{\sum_s (\theta_{bs} - \bar\theta_b)(\theta_{cs} - \bar\theta_c)}
{\sqrt{\sum_s (\theta_{bs} - \bar\theta_b)^2 \sum_s (\theta_{cs} - \bar\theta_c)^2}},$$

with the mean $\bar r$ over the $B(B-1)/2$ pairs and $\mathrm{SE} = \mathrm{std}(r_{bc}) / \sqrt{n_{\text{pairs}}}$.
Independent chains give $\bar r \approx 0$ within its SE; a shared component (common noise, an
initial state not yet forgotten) gives $\bar r > 0$. The SE is valid under independence only.

**5. Initialisation forgetting.** At each sample index $s$ the correlation over chains of
$\theta_{bs}$ with the observable at the chain's own initial state,

$$r_s = \mathrm{corr}_b(\theta_{bs}, \theta_{b0}), \qquad \mathrm{SE} = (1 - r_s^2) / \sqrt{B - 1},$$

is 1 for a chain that never moves and 0 once the chains have forgotten where they started. The $r_s$
share chains, so read the trend, not the individual wiggles. The samples start after the burn-in
(6.4 relaxation times after the initial state at $N = 64$), so no decay from 1 is visible; the figure
only checks that the correlation is consistent with 0, within $\pm 2/\sqrt{B-1}$.

**Short chains, and where the warnings stop.** The slowest prior mode has the e-folding time
$1/r = \beta / (N\, \mathrm{lr}\, \lambda_w)$ epochs, and the integrated autocorrelation time of an
observable is about $2/r$ if it is linear in a weight coordinate and about $1/r$ if it is quadratic
(kernels, $|W|^2$). The samples are 100 epochs apart and span about 6 relaxation times at $N = 64$
(see the settings table), so each chain holds only a few autocorrelation times. The per-chain
$\tau_{\mathrm{int}}$ warns when $S/\tau_{\mathrm{int}} < 20$, that is when $\tau_{\mathrm{int}}$ is under
about 5 samples (500 epochs): by that arithmetic from about $N = 256$ for quadratic observables and
$N = 512$ for linear ones (the preset's note: $N = 512$). The multi-chain ESS works on the
half-chains of $S' \approx 50$ draws and warns whenever $\tau > 2.5$ samples (250 epochs), so it warns
up to about $N = 512$ for quadratic and $N = 1024$ for linear observables. Expect short-chain warnings
at the small widths; a run that shows them at $N = 256$ is consistent with this.

Where the chains are short, the within-chain measures (per-chain $\tau_{\mathrm{int}}$ and ESS, the
multi-chain ESS) are probably too optimistic, $\hat R$ is affected through its half-chains, and the
energy test is **undefined** at the smallest width (after thinning by $2 \tau_{\mathrm{int}}$ fewer than 6
points per chain remain). Mixing at small $N$ then rests on the cross-chain correlation and the
initialisation check, both weak at $B = 8$, and on the warnings themselves."""

MIXING_COMPUTE = """MIXING = {
    s.index: lv.setting_mixing(EXP_ROOT, s.index, SEED, N_PERMUTATIONS, MAX_PAIRS, DEVICE)
    for s in DONE
}"""

ACF_TEXT = r"""### Autocorrelation and effective sample size

One panel per observable: the autocorrelation $\rho_t$ of every chain (blue) and their mean
(black) against the lag in samples, with $\tau_{\mathrm{int}}$ (the mean over chains) in the corner. A
red title marks a short-chain warning; an undefined panel gives the reason."""

ACF = """for s in DONE:
    fig = lp.plot_autocorrelation(MIXING[s.index].rows, ACF_MAX_LAG)
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

ESS_TEXT = r"""The effective sample size per chain of every observable: each chain's $S / \tau_{\mathrm{int}}$ (dots)
and the split multi-chain ESS divided by $B$ (diamond; the multi-chain ESS is a total over the $B S$
draws) against the $S$ draws per chain (dashed). A grey cross marks a multi-chain ESS that is undefined
while the per-chain one is. **Red** observables carry a
short-chain warning, so their ESS is probably too large."""

ESS = """for s in DONE:
    m = MIXING[s.index]
    fig = lp.plot_ess(m.rows, m.obs.S, m.obs.B)
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

RHAT_TEXT = r"""### $\hat R$ per observable

The rank-normalised split-$\hat R$ of every observable (bulk, folded, and the larger of the two), with
whether it is below 1.01, the multi-chain ESS, the mean $\tau_{\mathrm{int}}$ and the number of
short-chain warnings. Below each table: every undefined measure with its reason and every
short-chain warning."""

RHAT = """for s in DONE:
    display(Markdown(f"**{lp.setting_title(s)}**\\n\\n" + lp.mixing_table(MIXING[s.index].rows)))"""

QQ_TEXT = r"""### Between-chain distribution test

The QQ plot of the energy-test $p$-values of the chain pairs against uniform quantiles; equal
distributions fall on the diagonal, and chains from different distributions give $p$-values piled
near 0. A panel that says *undefined* gives the reason (too few points per chain after thinning)."""

QQ = """for s in DONE:
    fig = lp.plot_qq(MIXING[s.index].energy)
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

CROSS_TEXT = r"""### Cross-chain correlation

For every observable: the correlation $r_{bc}$ of every pair of chains at equal sample index (grey
dots) and the mean $\bar r$ with a band of $2\,\mathrm{SE}$. Independent chains centre on 0."""

CROSS = """for s in DONE:
    fig = lp.plot_cross_chain(MIXING[s.index].rows)
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

INITIAL_TEXT = r"""### Initialisation forgetting

The correlation $r_s$ over chains of each observable with its value at the chain's initial state,
against the sample epoch, with a band of one SE per observable and the grey reference band
$\pm 2/\sqrt{B-1}$ about 0. Only the post-burn-in samples are drawn, so this checks that the
correlation is consistent with 0, not that it decays."""

INITIAL = """for s in DONE:
    m = MIXING[s.index]
    fig = lp.plot_initial_forgetting(m.rows, m.obs.epochs, m.obs.B)
    lp.title_figure(fig, lp.setting_title(s))
    plt.show()"""

PHI_TEXT = r"""## (e) The order parameter against $N$

At fixed $\nu = P/N$ and $\alpha = P/D$ the large-data limit has $\Phi^{\mu\nu}$ of order 1, so its
summaries should not depend on $N$. Each panel is one statistic of $\Phi$ (the mean and spread of
its diagonal and off-diagonal entries, $\|\Phi\|_F / P$, $\lambda_{\max}(\Phi) / P$), averaged over
the chains and the samples at each width, with error bars of one standard error **over the $B$
chains** (the samples of a chain are autocorrelated, so they are not pooled as independent
draws). Both axes are logarithmic except for the signed off-diagonal mean. Three reference lines
pass through the centre of the data: **slope 0** (order 1) and, for contrast, **+1/2** and
**-1/2**. The title gives the fitted log-log slope with its 95% Student-$t$ interval, slope
$\pm\, t\, \mathrm{SE}$ with $t$ for $n - 2$ degrees of freedom ($n$ the number of widths: 3.18 for
five widths, 12.7 for three, where no slope is excluded).

**What to expect.** In the linear network under its own prior (weights iid $N(0, 1/\lambda_w)$) the
expectation is exact, $E\,\Phi^{\mu\nu} = x^\mu \cdot x^\nu / (D \lambda_w)$, which for the preset's teacher
(fixed $K$, Gaussian $W_X$) is order 1 at every $N$: slope 0. The tests recover this on prior
draws at the preset's five widths (`tests/test_large_data_phi_prior.py`). That check also shows
the size of the noise to expect: every width has its own random dataset, so a statistic at
fixed $N$ varies by about 10% between widths even without any $N$-dependence, which is why
the slope's interval comes from the scatter about the line. For the **posterior** (trained on the data)
no closed form is available in this repository (`fct.linear_theory` covers the ring-structured prior
and an orthonormal teacher, not this Gaussian teacher), so the only expectation compared with is
the brief's: order 1, slope 0. $\lambda_{\max}(\Phi)/P$ is order 1 only when $\Phi$ has an order-1
mean (rank-one) part, which the positive latents give; a slope of $+1/2$ or $-1/2$ would mean
the entries grow or shrink as $N^{\pm 1/2}$.

Fitting needs at least 3 widths of trained settings."""

PHI = """if len(DONE) < 3:
    display(Markdown(f"Only {len(DONE)} setting(s) are done; the log-log slopes need at least 3 widths."))
else:
    SCALING = lv.phi_scaling(EXP_ROOT, device=DEVICE, indices=[s.index for s in DONE])
    lp.plot_phi_scaling(SCALING)
    plt.show()
    display(Markdown(lp.slope_table(SCALING)))"""


def build_notebook() -> NotebookNode:
    """The notebook without outputs: parameters, the settings, then per-setting figures (a) to
    (d), each introduced by a markdown cell, and the Phi scaling (e) across the settings."""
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
        new_markdown_cell(SPECTRA_TEXT),
        new_code_cell(SPECTRA),
        new_markdown_cell(LOSS_TEXT),
        new_code_cell(LOSS),
        new_markdown_cell(TASK_TEXT),
        new_code_cell(SAMPLE_ERRORS),
        new_markdown_cell(PREDICTIONS_TEXT),
        new_code_cell(PREDICTIONS),
        new_markdown_cell(MIXING_TEXT),
        new_code_cell(MIXING_COMPUTE),
        new_markdown_cell(ACF_TEXT),
        new_code_cell(ACF),
        new_markdown_cell(ESS_TEXT),
        new_code_cell(ESS),
        new_markdown_cell(RHAT_TEXT),
        new_code_cell(RHAT),
        new_markdown_cell(QQ_TEXT),
        new_code_cell(QQ),
        new_markdown_cell(CROSS_TEXT),
        new_code_cell(CROSS),
        new_markdown_cell(INITIAL_TEXT),
        new_code_cell(INITIAL),
        new_markdown_cell(PHI_TEXT),
        new_code_cell(PHI),
    ]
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
